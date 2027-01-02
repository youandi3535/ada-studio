"""이상한 값에 대해 묻는 것 — 찾기는 넓게, 바꾸기는 물어본 뒤에.

묻지 않고 바꾸는 것은 무한대뿐이다. 물리적으로 있을 수 없는 값은 빈 값으로 두되 되돌릴 수 있게 알리고,
나머지는 답이 정해지기 전까지 원래 값을 그대로 둔다. 예측할 열이면 정답이 달라지므로 언제나 답을 받는다.
여기서 하는 검사는 모두 값을 정리하기 **전** 표에서 한다. 정리한 뒤에 보면 답한 질문이 사라져 다시 묻게 된다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis import value_checks as checks
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import clean_values
from pipelines.tabular_ml.diagnosis.basic_facts import find_unit_column, split_by_unit
from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.column_measurements import find_only_place
from pipelines.tabular_ml.diagnosis.column_names import get_display_name as shown_name, ignore_meaning_of
from pipelines.tabular_ml.diagnosis.date_checks import (
    find_number_dates,
    find_odd_dates,
    find_reversed_dates,
    may_be_number_dates,
)
from pipelines.tabular_ml.diagnosis.diagnosis_report import UNKNOWN, DiagnosisReport, join_names
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text
from pipelines.tabular_ml.diagnosis.value_part_oddities import SORT_OF
from pipelines.tabular_ml.diagnosis.value_shape_checks import find_one_value_pile
from pipelines.tabular_ml.diagnosis.working_table import WorkingTable

BLANK = ("missing", "그 값만 빈 값으로 둡니다")
DAY_IN = {"분": "1,440분", "시간": "24시간", "초": "86,400초"}
REAL = ("real", "실제 값입니다 — 그대로 둡니다")
WRITTEN = ("written", "크기는 맞고 적은 방식만 다릅니다 — 값은 그대로 두고 다음 단계에 알립니다")


def ask_number_dates(r: DiagnosisReport, t: WorkingTable, pii: Iterable[str]) -> None:
    """1700000000 · 45000 처럼 숫자로 적은 날짜를 날짜로 읽는다."""
    found, sure = {}, set()
    for c in t.columns:
        if c["kind"] == "number" and c["role"] in ("input", "id") and c["name"] not in pii:
            counted = t.count_values(c["name"])
            unit = find_number_dates(counted, c["name"])
            if unit:
                sure.add(c["name"])
            unit = unit or may_be_number_dates(counted)
            if unit:
                found[c["name"]] = unit
    for name, unit in found.items():
        how = "1900년부터 센 날수(엑셀 날짜)" if unit == "excel" else "1970년부터 센 시간(유닉스 시각)"
        answer = r.ask_question(
            f"datenumber:{name}", f"'{name}' 을(를) 날짜로 읽을까요?", f"값이 {how}로 보입니다.",
            [("date", "네, 날짜입니다"), ("number", "아니요, 숫자입니다 (금액·번호 등)"),
             *([] if name in sure else [(UNKNOWN, "모름")])],
            blocking=name not in sure, unknown_ok="숫자로 보고 진행합니다.", default="date" if name in sure else None,
        )  # fmt: skip
        if answer == "date":
            t.plan["date_order"][name] = unit
            r.add_finding(1, "number_date", "info", f"'{name}' 을(를) {how}로 보고 날짜로 읽었습니다.", columns=[name])
    changed = [c for c in found if c in t.plan["date_order"]]
    t.read_columns(only=changed)


def ask_values(
    r: DiagnosisReport,
    t: WorkingTable,
    aim: str | None,
    wanted: str | None,
    pii: Iterable[str],
    doubts: Iterable[dict[str, Any]],
) -> list[str]:
    """이상한 값을 묻고 답의 효과를 plan 에 적는다. 값이 바뀌는 열을 돌려준다.

    aim: 예측할 열(짐작일 수 있다). wanted: 정해진 예측할 열(사람이나 AI 가).
    """
    t.hidden = set(pii)
    t.plan.update(missing_codes={}, unit_scale={}, valid_range={}, target_unknown={})
    t.plan["odd_dates"] = {"future": [], "reversed": []}
    if aim and aim == wanted and t.table[aim].isna().any():  # 원래 빈칸은 '아니오'나 0 일 수 있다
        t.plan["target_unknown"] = {"column": aim, "codes": [], "range": None}
    told = t.plan.get("reversals") or {}
    for name in told.get("columns") or []:  # 잘못 적은 음수라고 했으면, 아래에서 이 열을 더 보든 말든 빈 값으로 둔다
        if told["answer"] == "wrong" and name in t.table:
            _limit_to_range(t, name, {"low": 0.0, "high": np.inf})
    words = ((t.info.get("columns") or {}).get(aim) or {}).get("maybe_missing") if aim else None
    for word, times in (words or {}).items():  # 정답에 적힌 '모름' 은 한 종류가 아니라 모르는 값일 수 있다
        answer = _ask_code(
            r, aim, word, [("missing", "모르는 값입니다 — 그 행은 학습에서 뺍니다"),
                           ("real", "뜻이 있는 종류입니다 — 그대로 맞힙니다")],
            keep_unknown=True, what="모르는 값", reason=f"'{word}' 이(가) {times:,}건", for_target=True,
        )  # fmt: skip
        if answer == "missing":
            _treat_as_blank(t, aim, [word])
    open_columns = [c for c in t.columns if c["name"] not in pii]
    amounts = _list_unit_dependent(t, open_columns)
    mixed: dict[str, dict[str, Any]] = {}
    rest: dict[str, checks.Counted] = {}
    for c in open_columns:
        name = c["name"]
        if c["role"] == "date":
            _ask_dates(r, t, name, aim)
            t.examined.add(name)
        if c["role"] != "input" or c["kind"] != "number":
            continue
        if name in amounts:  # 단위마다 크기가 다르다 — 한 잣대로 튀는 값이나 섞인 단위를 찾을 수 없다
            continue
        counted = t.count_values(name)
        t.examined.add(name)
        rest[name] = counted.drop_codes(_ask_codes(r, t, name, counted, aim))
        _note_cap(r, name, rest[name], aim)
        unit = _find_again(r, f"scale:{name}", name, partial(checks.find_unit_mix, rest[name], name))
        if unit:
            mixed[name] = unit
    others = [c["name"] for c in open_columns if c["role"] == "input" and c["name"] not in mixed]
    for name, unit in mixed.items():
        # 다른 열도 똑같이 두 무리로 갈리면 원래 다른 두 종류일 때가 많다 — 그래도 마지막 확인에는 보인다
        other_kinds = _is_two_kinds(t.work, name, unit["cut"], others)
        _ask_unit(r, t, name, unit, aim, likely=not other_kinds)
        if not other_kinds or name in t.plan["unit_scale"]:
            if name in t.plan["unit_scale"]:
                tidy = clean_values(t.table[[name]], t.info, t.plan)[name]
                rest[name] = checks.count_values(tidy).drop_codes(t.plan["target_unknown"].get("codes") or [])
            else:  # 다른 단위로 적은 값을 '있을 수 없는 값'으로 또 묻지 않는다
                del rest[name]
    by_meaning = {
        q["column"]: (float(q["low"]), float(q["high"]))
        for q in doubts
        if q.get("doubt") == "range" and None not in (q.get("low"), q.get("high"))
    }
    limits = {name: _ask_range(r, t, name, counted, aim, by_meaning.get(name)) for name, counted in rest.items()}
    for first, then, count in find_reversed_dates(t.work, [c["name"] for c in open_columns if c["role"] == "date"]):
        _ask_reversed(r, t, first, then, count, aim)
    for q in doubts:
        _ask_agent_values(r, t, q, aim, pii, limits.get(q.get("column")))
    infinite = [c["name"] for c in t.columns if any(i["code"] == "infinite" for i in c["issues"])]
    if infinite:
        r.add_finding(
            5, "infinite", "caution", f"무한대 값을 빈 값으로 바꿨습니다: {join_names(infinite)}", columns=infinite
        )
    plan, odd = t.plan, t.plan["odd_dates"]
    dates = [*odd["future"], *(c for pair in odd["reversed"] for c in pair)]
    return list(dict.fromkeys([*plan["missing_codes"], *plan["unit_scale"], *plan["valid_range"], *infinite, *dates]))


def _list_unit_dependent(t: WorkingTable, columns: list[dict[str, Any]]) -> set[str]:
    """단위를 적은 열에 따라 크기가 다른 숫자 열. 계획에 적어 다음 단계도 알게 한다."""
    by = find_unit_column(t.work, columns)
    numbers = [c["name"] for c in columns if c["role"] == "input" and c["kind"] == "number"]
    found = split_by_unit(t.work, by, numbers) if by else []
    if found:
        values = [str(v) for v in t.work[by].value_counts().index[:5]]
        t.plan["unit_by"] = [{"by": by, "columns": found, "values": values}]
    return set(found)


# ---------------------------------------------------------------------------
# 무응답 표시
# ---------------------------------------------------------------------------
def _ask_codes(r: DiagnosisReport, t: WorkingTable, name: str, counted: checks.Counted, aim: str | None) -> list[float]:
    """무응답 표시를 값마다 따로 묻는다(88 은 '없음', 99 는 '거부'처럼 뜻이 다를 수 있다). 의심한 값을 돌려준다."""
    codes = checks.find_missing_codes(counted, name)
    if any(0 < v < 88 for v in codes) and _is_fixed_by_place(t, name):  # 동네마다 정해진 신호등 9개는 표시가 아니다
        codes = [v for v in codes if not 0 < v < 88]
    # 이미 답한 값은 뜻을 안 뒤에 의심이 풀려도 계속 묻고 반영한다 — 질문이 사라지면 답까지 조용히 버려진다
    mine = f"code:{name}="
    said = [_read_number(k.removeprefix(mine)) for k in {**r.again, **r.answers} if k.startswith(mine)]
    pile = find_pile(counted)
    if pile and pile["value"] in codes:  # 이미 무응답 표시로 묻는다
        pile = None
    filled = [pile["value"]] if pile else []
    if pile:
        _ask_filled(r, t, name, pile, aim)
    seen = [*codes, *filled]
    codes = [*codes, *(v for v in said if v is not None and v != 0 and v not in seen and v in counted.values)]
    zero = checks.find_zero_as_missing(counted.drop_codes([v for v in codes if v < 0]), name)
    zero = zero or ("maybe" if 0.0 in said and 0.0 in counted.values else None)
    suspects = [*codes, *([0.0] if zero and 0.0 not in codes else [])]
    if not suspects:
        return filled
    rest = counted.drop_codes(suspects)
    for v in suspects:
        times = int(counted.times[counted.values == v][0])
        is_zero = v == 0
        # 가장 큰 쪽 끝의 99999 는 '그 이상'을 한 값으로 적은 것일 수도 있다
        maybe_cap = v >= 9999 and v == counted.values[-1] and len(rest.values) >= 50 and rest.values[-1] >= 0.1 * v
        options = [("missing", "무응답·재지 않음·해당 없음 표시입니다"),
                   ("real", "실제 값입니다")]  # fmt: skip
        if maybe_cap:
            options.append(("cap", f"'{_format_value(v)} 이상'이라는 뜻입니다 — 그대로 둡니다"))
        sure = zero == "sure" or not is_zero
        amount = f"{_format_value(v)} 이(가) {times:,}건({times / counted.total:.1%})"
        place, _ = _describe_only_place(t, name, lambda s, v=v: s == v)
        answer = _ask_code(
            r, name, _format_value(v), options,
            keep_unknown=maybe_cap or not sure or times > 0.05 * counted.total,
            what="재지 않음" if is_zero else "무응답",
            reason=f"{amount} · 나머지는 {rest.values[0]:g}~{rest.values[-1]:g}"
            + (f".{place[:-1]}" if place else ""),
            for_target=name == aim,
            calc="missing",  # 계산이 홀로 떨어졌다고 짚은 값(0 · 99.9 · -200)을 AI 혼자 '실제 값'으로 닫지 않는다
        )  # fmt: skip
        if answer == "missing":
            _treat_as_blank(t, name, [v])
    return [*suspects, *filled]


def _is_fixed_by_place(t: WorkingTable, name: str) -> bool:
    """동네마다 정해진 신호등 수처럼, 다른 열 하나를 알면 늘 같은 값이 적히는 열. 한 곳만 값이 커도 이상하지 않다."""
    s = t.work[name]
    for c in map(str, t.work.columns):
        kinds = t.work[c].nunique()
        if c == name or c in t.hidden or not 8 <= kinds <= len(s) / 10:
            continue
        if not is_number(t.work[c]) and t.work.groupby(c, observed=True)[name].nunique().max() == 1:
            return True
    return False


def find_pile(counted: checks.Counted) -> dict[str, Any] | None:
    return find_one_value_pile(counted.values, counted.times)


_WHO_FILLED = "빈칸을 채운 값인지 실제로 잰 값인지는 자료를 만든 사람이 압니다."
_MOST_PILES = 5  # 확실하지 않은 기본값은 이만큼만 멈춰 묻는다


def _note_pile(r: DiagnosisReport, name: str) -> None:
    """멈춰 묻지 않은 열을 한 줄에 모아 알린다."""
    before = next((f for f in r.findings if f["code"] == "one_value_pile"), None)
    columns = [*(before["columns"] if before else []), name]
    r.findings = [f for f in r.findings if f is not before]
    r.add_finding(
        5, "one_value_pile", "caution",
        f"한 값에 몰린 열이 더 있습니다({len(columns):,}개): {join_names(columns)}. 실제 값으로 보고 둡니다.",
        "설정값이 아니라 고치지 않은 기본값이면, 그 열의 질문에서 '기본값'을 골라 주세요.", columns,
    )  # fmt: skip


def _ask_filled(r: DiagnosisReport, t: WorkingTable, name: str, pile: dict[str, Any], aim: str | None) -> None:
    """빈칸을 평균으로 채웠거나 기본값이 그대로 남은 듯한 값을 묻는다 — 적은 사람만 안다."""
    v = _format_value(pile["value"])
    reason = f"{v} 이(가) {pile['times']:,}건({pile['share']:.1%})으로 유난히 많고, {pile['why']}"
    why = f"{reason}. 빈칸을 채웠거나 고치지 않은 기본값이면 실제로 잰 값처럼 쓸 때 관계가 흐려지고, "
    why += "실제 값이라면 지우면 안 됩니다."
    if name == aim:
        why += " 예측할 열이라, 채운 값이면 그 행은 학습에서 뺍니다."
    # 여러 열이 다 이러면 설정값처럼 원래 몰리는 표다 — 같은 것을 수십 번 묻지 않고, 남은 열은 한데 모아 알린다
    asked = sum(q["group"] == "code" and q["for_person"] == _WHO_FILLED for q in r.questions)
    must = pile["sure"] or name == aim or asked < _MOST_PILES or r.is_answered(f"code:{name}={v}")
    title = f"'{name}' 의 {v} 은(는) 실제로 잰 값인가요, 채워 넣은 값(기본값)인가요?"
    answer = r.ask_question(
        f"code:{name}={v}", title, why,
        [("missing", "채워 넣었거나 고치지 않은 기본값입니다 — 빈 값으로 봅니다"), ("real", "실제로 잰 값입니다"),
         ("keep", "모름 — 그대로 두고 진행합니다")],  # 무응답 질문의 '모름'(빈 값으로 봄)과 뜻이 달라 이름도 다르다
        blocking=must, default=None if must else "keep", group="code", column=f"{shown_name(name)} = {v}",
        reason=reason, by_target=name == aim, changes=("missing",), calc="missing" if pile["sure"] else None,
        for_person=_WHO_FILLED,
    )  # fmt: skip
    if not must:
        _note_pile(r, name)
    if answer == "keep":
        r.assumptions.append(f"{title} → 모름. 실제 값으로 보고 그대로 둡니다.")
    if answer == "missing":
        _treat_as_blank(t, name, [pile["value"]])


def _read_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _find_again(r: DiagnosisReport, qid: str, name: str, find: Callable[[], Any]) -> Any:
    """찾은 것. 이미 답한 질문인데 뜻을 안 뒤로 찾지 못하면, 물었을 때처럼 이름만으로 다시 찾는다.

    질문이 사라지면 사람의 답까지 조용히 버려진다.
    """
    found = find()
    if found or not r.is_answered(qid):
        return found
    with ignore_meaning_of(name):
        return find()


def _ask_code(
    r: DiagnosisReport,
    name: str,
    shown: str,
    options: list[tuple[str, str]],
    *,
    keep_unknown: bool,
    what: str,
    reason: str,
    for_target: bool,
    calc: str | None = None,
) -> str | None:
    """표시 하나를 묻는다. missing | real | cap | None(아직 답하지 않음)."""
    label = shown_name(name)
    why = f"{reason}. {what} 표시를 값으로 쓰면 평균과 관계가 틀어집니다. 실제 값이라면 지우면 안 됩니다."
    if for_target:
        why += f" 예측할 열이라, {what}이면 그 행은 학습에서 뺍니다."
    if_unknown = "실제 값으로 보고 그대로 둡니다." if keep_unknown else "빈 값으로 보고 진행합니다."
    answer = r.ask_question(
        f"code:{name}={shown}", f"'{name}' 의 {shown} 은(는) 실제 값인가요, '{what}' 표시인가요?", why,
        [*options, (UNKNOWN, f"모름 — {if_unknown[:-1]}")], blocking=True, unknown_ok=if_unknown,
        group="code", column=f"{label} = {shown}", reason=reason, by_target=for_target,
        changes=("missing",) if keep_unknown else ("missing", UNKNOWN),
        calc=calc,
        backed=is_marker_like(shown),  # 계산이 짚은 값이 흔한 무응답 표시 모양일 때만 AI 가 정한다
    )  # fmt: skip
    return ("real" if keep_unknown else "missing") if answer == UNKNOWN else answer


def is_marker_like(shown: str) -> bool:
    """무응답 표시로 흔히 쓰는 모양인가 — 9·99·999·97·98·-1·-9·-99·888, 1900-01-01·9999-12-31·1970-01-01.

    계산이 결측 표시로 본 값이라도 이 모양이 아니면(8·0·250 등) AI 혼자 지우지 않고 사람에게 묻는다.
    """
    day = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", shown)
    if day:
        year = int(day[1])
        return year <= 1900 or year >= 2900 or shown == "1970-01-01"
    try:
        v = float(shown)
    except ValueError:
        return False
    if v != int(v) or v == 0:
        return False
    digits = str(abs(int(v)))
    if v < 0:
        return abs(v) <= 9 or len(set(digits)) == 1
    nines = set(digits) == {"9"} or (len(digits) >= 2 and set(digits[:-1]) == {"9"} and digits[-1] in "78")
    return nines or (len(digits) >= 3 and len(set(digits)) == 1 and digits[0] in "78")


def _ask_dates(r: DiagnosisReport, t: WorkingTable, name: str, aim: str | None) -> None:
    """빈 값 대신 적은 날짜와 앞날, 날짜로 읽을 수 없는 값."""
    unread = t.table.loc[t.table[name].notna() & t.work[name].isna(), name]
    if len(unread):
        r.add_finding(
            5, "unread_date", "caution",
            f"'{name}' 에서 날짜로 읽을 수 없는 값 {len(unread):,}건을 빈 값으로 보았습니다.", columns=[name],
        )  # fmt: skip
        _treat_as_blank(t, name, [str(v) for v in unread.unique()])
    odd = find_odd_dates(t.work[name], name, pd.Timestamp(t.plan["today"]))
    if not odd["future"] and r.is_answered(f"future:{name}"):  # 답한 뒤에 뜻(예정일)을 알게 되었다
        with ignore_meaning_of(name):
            odd = find_odd_dates(t.work[name], name, pd.Timestamp(t.plan["today"]))
    for day, times in odd["codes"].items():
        answer = _ask_code(
            r, name, day, [("missing", "무응답·재지 않음·해당 없음 표시입니다"), ("real", "실제 값입니다")],
            keep_unknown=False, what="무응답", reason=f"{day} 이(가) {times:,}건 · 나머지 날짜와 멉니다",
            for_target=name == aim,
        )  # fmt: skip
        if answer == "missing":
            _treat_as_blank(t, name, [day])
    if odd["future"]:
        r.add_finding(
            5, "future_date", "caution", f"'{name}' 에 아직 오지 않은 날짜가 {odd['future']:,}건 있습니다.",
            "날짜를 잘못 적은 행인지 확인해 주세요.", [name],
        )  # fmt: skip
        if name == aim:
            return
        answer = r.ask_question(
            f"future:{name}", f"'{name}' 에 적힌 앞날의 날짜는 맞는 값인가요?",
            f"진단한 날({t.plan['today']})보다 뒤의 날짜가 {odd['future']:,}건 있습니다.",
            [("real", "맞습니다 — 예정일처럼 앞날을 적는 열입니다"),
             ("not_yet", "앞날을 미리 만들어 둔 줄입니다 — 아직 결과가 없어 배우거나 평가할 때 빼야 합니다"),
             ("missing", "잘못 적은 날짜입니다 — 빈 값으로 둡니다"), (UNKNOWN, "모름")],
            blocking=True, unknown_ok="날짜를 그대로 두고 진행합니다.", changes=("missing",),
        )  # fmt: skip
        if answer == "missing":
            t.plan["odd_dates"]["future"].append(name)
        elif answer == "not_yet":
            r.add_finding(
                5, "not_yet_rows", "caution",
                f"'{name}' 이(가) 진단한 날보다 뒤인 {odd['future']:,}줄은 미리 만들어 둔 줄이라 아직 결과가 없습니다.",
                "배우거나 평가할 때 그 줄을 빼야 합니다.", [name],
            )  # fmt: skip


def _ask_reversed(r: DiagnosisReport, t: WorkingTable, first: str, then: str, count: int, aim: str | None) -> None:
    """시작보다 빠른 끝 — 잘못 적은 것인지, 원래 그럴 수 있는지."""
    r.add_finding(
        5, "dates_reversed", "caution", f"'{then}' 이(가) '{first}' 보다 빠른 행이 {count:,}개 있습니다.",
        "날짜를 잘못 적은 행인지 확인해 주세요.", [first, then],
    )  # fmt: skip
    if aim in (first, then):
        return
    answer = r.ask_question(
        f"reversed:{first}|{then}", f"'{then}' 이(가) '{first}' 보다 빠를 수도 있나요?",
        f"'{first}' 이(가) 먼저여야 할 것으로 보이는데, {count:,}개 행이 거꾸로입니다.",
        [("real", "네, 그럴 수 있습니다 — 그대로 둡니다"),
         ("missing", "아니요, 잘못 적은 것입니다 — 그 행의 두 날짜를 빈 값으로 둡니다"),
         (UNKNOWN, "모름")],
        blocking=True, unknown_ok="날짜를 그대로 두고 진행합니다.", changes=("missing",),
    )  # fmt: skip
    if answer == "missing":
        t.plan["odd_dates"]["reversed"].append([first, then])


# ---------------------------------------------------------------------------
# 있을 수 없는 값, 잘라 적은 최댓값
# ---------------------------------------------------------------------------
def _ask_range(
    r: DiagnosisReport,
    t: WorkingTable,
    name: str,
    counted: checks.Counted,
    aim: str | None,
    by_meaning: tuple[float, float] | None = None,
) -> list[float] | None:
    """있을 수 없어 보이는 값을 종류마다 묻고, 물었으면 괜찮은 범위 [가장 작은 값, 가장 큰 값]을 돌려준다.

    수량에 -5 도 있고 1,000,000 도 있으면 까닭이 다르므로 따로 묻는다. 앞에서 물은 값은 빼고 다음 것을 찾는다.
    """
    asked: list[list[float]] = []
    counted = _drop_reversals(t, name, counted)
    kept = {"low": False, "high": False}  # 앞에서 '실제 값'이라고 한(또는 아직 답하지 않은) 값이 그쪽에 있는지
    finders = (  # 질문 번호는 종류마다 고정한다. 앞 종류가 나중에 생겨도 답이 다른 질문으로 옮겨 가지 않는다
        (f"range:{name}", lambda c: checks.find_impossible(c, name)),
        (f"range:{name}=scale", lambda c: checks.find_off_scale(c, name)),
        (f"range:{name}=far", checks.find_far_off),
        (f"range:{name}=meaning", lambda c: _find_outside_meaning(r, c, name, by_meaning)),
    )
    for number, find in finders:
        bad = find(counted)
        if not bad and r.is_answered(number):  # 뜻을 안 뒤에 의심이 풀렸다 — 물었을 때처럼 이름만으로 다시 찾는다
            with ignore_meaning_of(name):
                # 그때 따로 물었던 값(무응답 표시로 의심한 것)에 이 답을 넓혀 쓰지 않는다
                apart = checks.find_missing_codes(counted, name)
                counted = counted.drop_codes(apart)
                bad = find(counted)
            if apart and bad:
                sides = [counted.values.min(), counted.values.max()]
                kept = {"low": kept["low"] or min(apart) < sides[0], "high": kept["high"] or max(apart) > sides[1]}
        if not bad:
            continue
        under, over = counted.values[counted.values < bad["low"]], counted.values[counted.values > bad["high"]]
        asked.append([bad["low"], bad["high"]])
        # 실제로 벗어난 값이 있는 쪽만 묻고 적용한다
        bad = {**bad, "low": bad["low"] if len(under) else -np.inf, "high": bad["high"] if len(over) else np.inf}
        if not _ask_one_range(r, t, name, bad, aim, number, again=len(asked) > 1):
            kept = {"low": kept["low"] or len(under) > 0, "high": kept["high"] or len(over) > 0}
        elif len(under) and kept["low"] or len(over) and kept["high"]:
            _treat_as_blank(
                t, name, _restore_written_values(t, name, [*under, *over])
            )  # 범위로 자르면 그대로 두기로 한 값까지 지워진다
        else:
            _limit_to_range(t, name, bad)
        counted = counted.drop_codes([*under, *over])
    return [max(low for low, _ in asked), min(high for _, high in asked)] if asked else None


def _drop_reversals(t: WorkingTable, name: str, counted: checks.Counted) -> checks.Counted:
    """취소·반품인지 이미 물은 음수는 다시 묻지 않는다."""
    told = t.plan.get("reversals") or {}
    below = counted.values[counted.values < 0]
    if name not in (told.get("columns") or []) or not len(below):
        return counted
    return counted.drop_codes(below)


def _restore_written_values(t: WorkingTable, name: str, values: list[float]) -> list[float]:
    """단위를 맞춘 열이면 맞추기 전에 적혀 있던 값으로 되돌린다. 무응답 표시는 단위를 맞추기 전에 지우기 때문이다."""
    if name in t.plan["unit_scale"]:
        unit_only = {**t.plan, "missing_codes": {}, "valid_range": {}, "target_unknown": {}}
        seen = clean_values(t.work[[name]], t.info, unit_only)[name]
        values = t.work.loc[seen.isin(values), name].unique()
    return [float(v) for v in values]


def _limit_to_range(t: WorkingTable, name: str, bad: dict[str, Any]) -> None:
    """이 범위를 벗어난 값을 빈 값으로 보기로 한다."""
    unknown = t.plan["target_unknown"]
    for_target = unknown.get("column") == name
    before = (unknown["range"] if for_target else t.plan["valid_range"].get(name)) or [None, None]
    low = max((v for v in (before[0], bad["low"]) if v is not None and np.isfinite(v)), default=None)
    high = min((v for v in (before[1], bad["high"]) if v is not None and np.isfinite(v)), default=None)
    if for_target:
        unknown["range"] = [low, high]
    else:
        t.plan["valid_range"][name] = [low, high]


def _find_outside_meaning(
    r: DiagnosisReport, counted: checks.Counted, name: str, by_meaning: tuple[float, float] | None
) -> dict[str, Any] | None:
    if not by_meaning:
        return None
    low, high = (v if abs(v) < 1e300 else np.sign(v) * np.inf for v in by_meaning)
    bad = checks.find_out_of_range(counted, low, high)
    if bad and bad["share"] > checks.MISREAD:
        r.add_finding(
            5, "meaning_mismatch", "caution",
            f"'{name}' 의 값이 AI 가 짐작한 뜻과 맞지 않습니다(값의 {bad['share']:.0%}가 AI 가 말한 범위 밖).",
            "AI 가 열의 뜻이나 단위를 잘못 짐작했을 수 있어 그 범위는 쓰지 않았습니다.", [name],
        )  # fmt: skip
        return None
    return bad


def _describe_only_place(t: WorkingTable, name: str, odd: Callable[[pd.Series], pd.Series]) -> tuple[str, bool]:
    """이상한 값이 한 기계·지점에만 있으면 그 사실과, 함께 정해진 것이 다른 숫자 열인지.

    잘못 적은 값이라면 다른 열의 숫자까지 늘 같은 값이 되지는 않는다(문 연 시간 0 인 날은 판 것도 0).
    """
    s = t.work[name]
    if not is_number(s):
        return "", False
    here = odd(s).fillna(False).astype(bool)
    others = [c for c in map(str, t.work.columns) if c != name and c not in t.hidden]
    x = find_only_place(t.work, here, others)
    if not x:
        return "", False
    text = f" {'모두' if x['share'] == 1 else '거의 모두'} '{x['column']}' 이(가) {x['at']} 인 줄입니다."
    return text, is_number(t.work[x["column"]]) and format_as_text(x["at"]) == "0"


def _describe_how_written(s: pd.Series, bad: dict[str, Any]) -> str:
    """동떨어진 값이 버릴 값이 아니라 다르게 적은 값이라는 단서 — 부호만 다르거나, 햇수 칸에 해를 적었거나."""
    v = s.dropna().astype(float)
    odd = (v < bad["low"]) | (v > bad["high"])
    there, rest = v[odd], v[~odd]
    if len(rest) < 20 or not len(there):
        return ""
    if (there < 0).all() and rest.min() >= 0 and there.abs().between(rest.min(), rest.max()).mean() >= 0.95:
        return " 부호를 떼면 나머지 값과 같은 범위에 듭니다. 크기는 맞고 부호만 다르게 적은 값일 수 있습니다."
    if rest.max() < 200 and there.between(1900, 2100).all() and (there % 1 == 0).all() and there.nunique() >= 3:
        return " 모두 해(연도)로 읽히는 숫자입니다. 햇수나 나이 대신 그 해를 적은 값일 수 있습니다."
    return ""


def _ask_one_range(
    r: DiagnosisReport, t: WorkingTable, name: str, bad: dict[str, Any], aim: str | None, number: str, *, again: bool
) -> bool:
    """한 종류를 묻고, 빈 값으로 두기로 했는지 돌려준다."""
    far_off, more = bad["what"] == checks.FAR_OFF, "더 " if again else ""
    ends = [f"{bad['low']:g}보다 작은 값" if np.isfinite(bad["low"]) else "",
            f"{bad['high']:g}보다 큰 값" if np.isfinite(bad["high"]) else ""]  # fmt: skip
    if max(bad["seen"]) < 0 and (day := checks.explain_over_midnight(t.work[name] if is_number(t.work[name]) else ())):
        # 하루를 더하면 살아나는 값이다. '잘못 적힌 값'이냐고 물으면 '네' 한 번으로 모두 빈칸이 된다
        r.add_finding(
            5, "over_midnight", "caution",
            f"'{name}' 의 음수 {bad['count']:,}건은 자정을 넘긴 두 시각을 그냥 뺀 값으로 보입니다. "
            f"하루({DAY_IN[day[0]]})를 더하면 모두 {day[1]:g} ~ {day[2]:g} 이 되어 나머지와 어울립니다. "
            "지우지 않고 그대로 넘깁니다.", "", [name],
        )  # fmt: skip
        return False
    limit, seen = "이나 ".join(e for e in ends if e), ", ".join(f"{v:g}" for v in bad["seen"])
    if far_off and number not in r.answers and max(bad["seen"]) < 5 * bad["high"] and _is_fixed_by_place(t, name):
        text = f"'{name}' 의 큰 값({seen})은 다른 열 하나를 알면 늘 같은 값이라, 잘못 적힌 것으로 보지 않았습니다."
        r.add_finding(5, "impossible", "info", text, columns=[name])
        return False
    if far_off:
        text = f"'{name}' 에 나머지와 지나치게 동떨어진 값이 {bad['count']:,}건 있습니다."
    elif bad["what"].startswith("음수"):
        text = f"'{name}' 에 음수가 {bad['count']:,}건 있습니다."
    else:
        text = f"'{name}' 에 {bad['what']}(으)로 볼 수 없는 값이 {bad['count']:,}건 있습니다."
        if bad["what"] == checks.BY_MEANING:
            text = f"'{name}' 에 열의 뜻과 맞지 않아 보이는 값이 {bad['count']:,}건 있습니다."
    place, together = _describe_only_place(t, name, lambda s: (s < bad["low"]) | (s > bad["high"]))
    text += place
    written = "" if together or not is_number(t.work[name]) else _describe_how_written(t.work[name], bad)
    text += written
    bad = {**bad, "sure": bad["sure"] and not together}
    # 멀쩡한 값을 AI 의 짐작만으로 지우지 않는다 — 그대로 두고 화면에 보여, 사람이 바꿀 수 있게 한다
    doubtful = bad["what"] == checks.BY_MEANING and bad["spread"] and bad["share"] > checks.DOUBTFUL
    must = not bad.get("natural") and not doubtful
    told = r.answers.get(number)
    if doubtful and told is None:  # 묻지 않고 맞는 값으로 둔다. 판정에서 문제라고 하면 서로 어긋난다
        text += " 벗어난 값이 많아 AI 가 말한 범위가 틀린 것으로 보고 그대로 두었습니다."
        r.add_finding(5, "impossible", "info", text, columns=[name])
    elif told == "written":
        r.add_finding(
            5, "impossible", "caution", f"{text} 적은 방식만 다른 값이라 전처리에서 맞춰야 합니다.", columns=[name]
        )
    elif told == "real":  # 확인받은 값을 문제라고 다시 적지 않는다
        r.add_finding(5, "impossible", "info", f"{text} 실제 값이 맞다고 보았습니다.", columns=[name])
    else:
        said = " 잘못 적힌 값으로 보았습니다." if told == "missing" else ""
        r.add_finding(5, "impossible", "caution", text + said, columns=[name])
    # 아무도 답하지 않는 질문(must 가 아님)은 값을 바꾸지 않는다. 꼭 정할 질문에서 '모름'이면 확실할 때만 빈 값
    default = "written" if must and written else "missing" if must and bad["sure"] else "real"
    why = f"{limit}이 {bad['count']:,}건({bad['share']:.1%}) 있습니다(예: {seen}).{place}"
    why += written
    if far_off and not together and not written:
        why += " 자릿수를 잘못 적은 값이면 빈 값으로 두는 것이 낫습니다."
    elif bad["what"] == checks.BY_MEANING:
        why += " AI 는 이 열의 뜻을 보고 있을 수 없는 값이라고 보았습니다."
        if doubtful or bad["share"] > 0.3:
            why += " 다만 벗어난 값이 많아, AI 가 뜻이나 단위를 잘못 짐작했을 수도 있습니다."
    elif not bad["sure"] and not together:
        negative = bad["what"].startswith("음수") or bad["seen"][0] < 0
        why += f" {'환불·취소·정산처럼 ' if negative else ''}실제 값일 수도 있습니다."
    if together:
        why += " 잘못 적은 값이라면 다른 열까지 함께 0 이 되지는 않습니다. 정말 그런 때(쉰 날 등)일 수 있습니다."
    if name == aim:
        why += f" 예측할 열이라, 빈 값으로 두면 그 {bad['count']:,}행은 학습에서 뺍니다."
    then = dict([BLANK, REAL, WRITTEN])[default]
    answer = r.ask_question(
        number, f"'{name}' 에 있을 수 없어 보이는 값이 {more}있습니다. 어떻게 할까요?", why,
        [*([WRITTEN] if written else []), BLANK, REAL, (UNKNOWN, f"모름 — {then}")],
        blocking=must, default=None if must else default, unknown_ok=then + ".",
        assumed=f"'{name}' 의 있을 수 없어 보이는 값: {then}.", by_target=name == aim,
        group="range", column=shown_name(name), reason=why,
        changes=("missing", UNKNOWN) if default == "missing" else ("missing",), backed=bool(bad["sure"]),
        calc="written" if written else "missing" if must and bad["sure"] else None,
    )  # fmt: skip
    return (default if answer == UNKNOWN else answer) == "missing"


def _note_cap(r: DiagnosisReport, name: str, counted: checks.Counted, aim: str | None) -> None:
    top = checks.find_cap(counted)
    if top:
        r.add_finding(
            5, "capped", "caution" if name == aim else "info",
            f"'{name}' 의 가장 큰 값 {counted.values[-1]:g} 에 {top:,}건이 몰려 있습니다. "
            "그보다 큰 값을 잘라 적은 것일 수 있습니다.",
            "잘라 적은 값이면 큰 값의 예측은 믿기 어렵습니다." if name == aim else "", [name],
        )  # fmt: skip


# ---------------------------------------------------------------------------
# 표시 없이 섞인 단위
# ---------------------------------------------------------------------------
def _is_two_kinds(work: pd.DataFrame, name: str, cut: float, others: list[str]) -> bool:
    """다른 열도 똑같이 두 무리로 갈리면 단위가 아니라 원래 다른 두 종류다(품종마다 다른 꽃잎 길이)."""
    values = work[name].astype(float)
    known = values.notna()
    high = (values > cut)[known]
    for c in others[:60]:
        s = work.loc[known, c]
        # 상자크기가 대형인 줄만 열 배 무거운 것은 단위가 아니라 그 종류의 성질이다. 적는 사람·곳이 갈린 것과는 다르다
        if not is_number(s) and not is_date(s) and 2 <= s.nunique() <= 12 and SORT_OF.search(c):
            side = high.groupby(s.astype(str)).agg(["mean", "size"])
            if side["size"].min() >= 10 and ((side["mean"] < 0.01) | (side["mean"] > 0.99)).all():
                return True
        if not is_number(s) or s.nunique() < 5 or s.is_monotonic_increasing or s.is_monotonic_decreasing:
            continue  # 행 순서를 따라가는 열은 다른 종류라는 근거가 못 된다(단위가 다른 파일을 이어 붙인 표)
        a, b = s[high].dropna(), s[~high].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        low, big = (a, b) if a.median() < b.median() else (b, a)
        if low.quantile(0.98) < big.quantile(0.02):
            return True
    return False


def _ask_unit(
    r: DiagnosisReport, t: WorkingTable, name: str, unit: dict[str, Any], aim: str | None, *, likely: bool
) -> None:
    """likely: 다른 종류가 섞인 것이 아니라 단위가 섞인 것으로 보인다."""
    few_is_large = unit["large"] < unit["small"]
    few = min(unit["large"], unit["small"])
    slipped = unit["how"] == "10배"  # 잰 단위를 짐작할 수 없는 이름(pH) — 소수점 자리가 밀린 것일 수도 있다
    what = "소수점 자리가 밀렸거나 단위가 다른 값이" if slipped else "단위가 다른 값이"
    r.add_finding(
        5,
        "unit_mix",
        "strong" if likely else "info",
        f"'{name}' 에 {what} 섞인 것으로 보입니다({unit['how']}).",
        columns=[name],
    )
    options = [
        ("convert", f"네, 섞였습니다 — {few:,}건을 나머지 단위에 맞춥니다"),
        ("real", "아니요, 모두 같은 단위의 실제 값입니다"),
    ]
    if name != aim:
        options.append(("exclude", "이 열을 빼고 분석합니다"))
    answer = r.ask_question(
        f"scale:{name}", f"'{name}' 에 {what} 섞여 있나요?" if slipped else f"'{name}' 에 두 가지 단위가 섞여 있나요?",
        f"값이 {unit['cut']:,.4g} 을(를) 사이에 두고 {unit['small']:,}건과 {unit['large']:,}건으로 갈라지고, 두 무리가 "
        f"{unit['how']} 차이로 겹칩니다.",
        [*options, (UNKNOWN, "모름")], blocking=likely, unknown_ok="값을 그대로 두고 진행합니다.",
        default=None if likely else "real", by_target=name == aim, changes=("convert",),
        assumed=f"'{name}' 의 두 무리는 단위가 아니라 원래 다른 종류로 보았습니다.",
    )  # fmt: skip
    if answer == "exclude":
        t.plan["exclude"].append(name)
    elif answer == "convert":
        times, plus = unit["times"], unit["plus"]
        change = (1 / times, -plus / times) if few_is_large else (times, plus)
        t.plan["unit_scale"][name] = {
            "side": "above" if few_is_large else "below", "at": unit["cut"], "times": change[0], "plus": change[1],
        }  # fmt: skip


# ---------------------------------------------------------------------------
# AI 가 찾은 값
# ---------------------------------------------------------------------------
def _ask_agent_values(
    r: DiagnosisReport,
    t: WorkingTable,
    q: dict[str, Any],
    aim: str | None,
    pii: Iterable[str],
    limits: list[float] | None,
) -> None:
    """AI 가 어떤 값이 이상한지까지 짚었으면, 열을 버리지 않고 그 값만 빈 값으로 둘 수 있게 묻는다."""
    name = q.get("column")
    if q.get("doubt") != "wrong" or name not in t.by_name or name in pii:
        return
    seen = clean_values(t.work[[name]], t.info, t.plan)[name] if name in t.plan["unit_scale"] else t.work[name]
    values = match_values_in_column(seen, q.get("values"))  # AI 는 단위까지 맞춘 표를 보았다
    said, shown = values, ", ".join(_format_value(v)[:30] for v in values[:5])
    if name in t.plan["unit_scale"]:
        values = [float(v) for v in t.work.loc[seen.isin(values), name].unique()]
    if not values or all(any(x["id"] == f"code:{name}={_format_value(v)}" for x in r.questions) for v in values):
        return
    if limits and is_number(seen) and not seen[seen.isin(said)].between(*limits).any():
        return  # 있을 수 없는 값으로 이미 묻고 있다
    options = [BLANK, ("keep", "문제 없습니다 — 그대로 씁니다")]
    if name != aim:
        options.append(("exclude", "이 열을 빼고 분석합니다"))
    answer = r.ask_question(
        f"agent:{name}", f"'{name}' 에 이상해 보이는 값이 있습니다. 어떻게 할까요?",
        f"AI 가 본 값: {shown}. 이유: {q.get('why') or ''}",
        [*options, (UNKNOWN, "모름 — 그 값만 빈 값으로 둡니다")], blocking=True, unknown_ok="그 값만 빈 값으로 둡니다.",
        by_target=name == aim, changes=("missing", UNKNOWN),  # AI 가 짚은 값 — 계산이 받치지 않는다
    )  # fmt: skip
    if answer in ("missing", UNKNOWN):
        _treat_as_blank(t, name, values)
    elif answer == "exclude":
        t.plan["exclude"].append(name)


def _format_value(v: Any) -> str:
    return f"{v:.15g}" if isinstance(v, (int, float)) else str(v)


def _treat_as_blank(t: WorkingTable, name: str, values: list[Any]) -> None:
    """이 값들을 빈 값으로 보기로 한다. 정답 열이면 원래 빈칸과 섞이지 않게 따로 적는다."""
    unknown = t.plan["target_unknown"]
    codes = unknown["codes"] if unknown.get("column") == name else t.plan["missing_codes"].setdefault(name, [])
    codes += [v for v in values if v not in codes]


def match_values_in_column(s: pd.Series, values: Any) -> list[Any]:
    """AI 가 적은 값 가운데 실제로 있는 것. 열의 자료형에 맞춰 고친다."""
    out: list[Any] = []
    for v in (values if isinstance(values, list) else [values])[:20]:
        if v is None:
            continue
        if is_date(s):
            day = pd.to_datetime(str(v), errors="coerce")
            item: Any = None if pd.isna(day) else day.strftime("%Y-%m-%d")
            there = item is not None and bool((s.dt.strftime("%Y-%m-%d") == item).any())
        elif is_number(s):
            item = pd.to_numeric(str(v).replace(",", ""), errors="coerce")
            there = bool(pd.notna(item)) and bool((s == item).any())
            item = float(item) if there else None
        else:
            item = str(v)
            there = bool((s.astype(str) == item).any())
        if there and item not in out:
            out.append(item)
    return out
