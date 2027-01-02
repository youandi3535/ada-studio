"""점검 장부 — 1단계가 봐야 할 성질 × 모든 열(그리고 표 전체)에 판정 칸을 하나씩 둔다. AI 를 부르지 않는다.

'아무것도 찾지 못함 = 통과'가 생기지 않게, 칸은 처음부터 {v: unknown, by: not_checked} 로 채워 두고
탐지기·질문·발견·AI 결정이 덮어쓴다. 덮어쓰지 못한 칸은 '확인 못 함'으로 남아 화면과 기록에 드러난다.

칸 하나: {"p": 성질, "col": 열 이름 또는 None(표 전체), "v": ok|issue|unknown|na, "by": 근거, "why": 이유, "q": 질문}
- by: calc(계산 확정) | calc_candidate(계산 후보) | ai | ai_scan(AI 가 목록으로 훑어봄) | person | assumed(가정)
      | person_bulk(사람이 한 열씩 보지 않고 '모두 맞습니다'로 한 번에 넘김)
      | not_checked(확인 못 함) | too_many(질문이 많아 못 봄)
- 'ok' 는 계산이 실제로 그 칸을 보았거나, AI·사람이 판정했을 때만 쓴다. 계산의 ok 에는 무엇을 보았는지(LOOKED)를 적는다.

판정에 쓰는 법(list_caution_reasons): 표·행·타겟·입력을 바꾸는 성질(RAISES) 가운데, 계산이 문제를 찾았고 질문·답으로
닫히지 않은 칸만 '주의'로 올린다. AI 만 본 칸·확인 못 한 칸은 판정을 올리지 않고 "AI 만 본 칸 N개"로 드러낸다
(깨끗한 표가 경보로 덮이지 않게 — 근거는 장부에 그대로 남는다).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis import date_value_checks, value_shape_checks
from pipelines.tabular_ml.diagnosis.calculation_cache import cache_by_content
from pipelines.tabular_ml.diagnosis.column_names import get_readable_name
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING
from pipelines.tabular_ml.diagnosis.plain_names import name_tells

# 성질: (id, 범위, 단계, 판정을 올릴 수 있나, 무엇을 보나)
PROPERTIES: tuple[tuple[str, str, str, bool, str], ...] = (
    ("type", "col", "S3", False, "어떤 값으로 읽혔나(숫자·범주·글·날짜)"),
    ("text_in_number", "col", "S3", False, "숫자 열 속 글자·엑셀 오류·쉼표 소수점"),
    ("hidden_missing", "col", "S10", False, "빈 값을 뜻하는 표시(999·'미입력' 등)"),
    ("unit", "col", "S3", False, "단위·비율 표기가 섞였나"),
    ("unit_shift", "col", "S10", False, "순서를 따라 단위가 바뀐 듯한 수준 변화"),
    ("label_variants", "col", "S5", False, "같은 값을 다르게 적었나"),
    ("code_label_mix", "col", "S5", False, "숫자 코드와 글 이름이 섞였나"),
    ("multi_value", "col", "S5", False, "한 칸에 여러 값"),
    ("pii", "col", "S4", False, "개인정보"),
    ("range", "col", "S10", False, "있을 수 없는 값·튀는 값"),
    ("meaning", "col", "S6", False, "열의 뜻"),
    ("known_at_prediction", "col", "S11", True, "예측하는 때 이미 아는 값인가"),
    ("role", "col", "S12", False, "입력으로 쓰나 · 뺐다면 왜"),
    ("analyzable", "table", "S12", True, "분석할 수 있는 표인가"),
    ("sheet_header", "table", "S2", False, "시트·머리줄"),
    ("total_rows", "table", "S2", True, "합계·소계 행"),
    ("test_rows", "table", "S2", True, "시험 삼아 넣은 행"),
    ("shifted_rows", "table", "S2", True, "칸이 옆으로 밀린 행"),
    ("reversals", "table", "S2", True, "취소·반품을 음수로 적은 행"),
    ("duplicates", "table", "S9", True, "똑같은 행"),
    ("row_unit", "table", "S9", False, "한 행이 무엇 하나인가·같은 대상의 반복"),
    ("time_column", "table", "S9", True, "행의 때를 적은 열"),
    ("test_split", "table", "S8", True, "학습/평가 나눔 표시"),
    ("target", "table", "S8", True, "맞힐 값(타겟)"),
    ("target_blank", "table", "S8", False, "맞힐 값이 빈 행"),
    ("censoring", "table", "S8", True, "지켜보는 기간이 덜 지난 행"),
    ("other", "table", "S6", False, "그 밖에 찾은 점"),
)
PROPS = {p[0]: p for p in PROPERTIES}
COLUMN_PROPS = tuple(p[0] for p in PROPERTIES if p[1] == "col")
TABLE_PROPS = tuple(p[0] for p in PROPERTIES if p[1] == "table")
RAISES = frozenset(p[0] for p in PROPERTIES if p[3])
FOLDED_OVER, UNFOLDED = 15, 12  # 화면은 보기가 이보다 많으면 앞의 12개만 펼쳐 보인다(frontend/app.py askOptions)
# 계산이 '문제없음'이라고 적을 때 실제로 본 것 — 여기 적힌 것보다 넓게 괜찮다는 뜻이 아니다
LOOKED = {
    "type": "모든 값을 읽어 형식을 정함", "text_in_number": "숫자 열에 섞인 글자·표기를 셈",
    "hidden_missing": "없음을 뜻하는 말·홀로 떨어진 값·한 값 몰림을 봄", "unit": "섞인 단위 표기를 봄",
    "unit_shift": "순서를 따라 수준이 단위만큼 뛰는지 봄", "label_variants": "띄어쓰기·대소문자만 다른 값을 봄",
    "code_label_mix": "숫자 코드와 글 이름이 섞였는지 봄", "multi_value": "구분자로 이어 적은 값을 봄",
    "pii": "이름과 값의 모양을 봄", "range": "나머지와 동떨어진 값을 봄", "analyzable": "행·입력·맞힐 값의 수를 셈",
    "sheet_header": "시트와 머리줄을 읽음", "total_rows": "합계 이름표와 앞 행들의 합을 봄",
    "test_rows": "'테스트'·TEST-01 같은 드문 값을 봄", "shifted_rows": "옆 열의 값이 들어 있는 행을 봄",
    "reversals": "수량·금액의 음수와 부호만 반대인 행을 봄",
    "duplicates": "똑같은 행을 셈",
    "row_unit": "되풀이되는 번호·이름을 봄", "test_split": "나눔을 뜻하는 낱말뿐인 열을 봄",
    "target_blank": "맞힐 값의 빈칸을 셈",
}  # fmt: skip
OPEN_BY = ("ai", "ai_scan", "not_checked", "too_many", "assumed")  # 계산·사람이 아닌 근거

# 찾은 것의 코드 → 성질
FINDING_PROP = {
    "mixed_values": "text_in_number", "mixed_types": "text_in_number", "text_in_number": "text_in_number",
    "number_date": "type", "date_mixed": "type", "unread_date": "type", "mixed_times": "type", "zones": "type",
    "month_only": "type",
    "mixed_units": "unit", "unit_by_column": "unit", "unit_mix": "unit", "pct_mix": "unit",
    "unit_shift": "unit_shift", "label_variants": "label_variants", "code_label_mix": "code_label_mix",
    "test_rows": "test_rows", "shifted_rows": "shifted_rows", "reversals": "reversals",
    "broken_dates": "type", "one_value_pile": "hidden_missing",
    "two_in_one": "multi_value", "multi_value": "multi_value", "pii": "pii",
    "outliers": "range", "impossible": "range", "infinite": "range", "future_date": "range", "not_yet_rows": "range",
    "dates_reversed": "range", "capped": "range", "over_midnight": "range",
    "leak": "known_at_prediction", "leak_check": "known_at_prediction", "leak_by_meaning": "known_at_prediction",
    "formula": "known_at_prediction", "leak_pair": "known_at_prediction", "later_date": "known_at_prediction",
    "total_rows": "total_rows", "hidden_totals": "total_rows", "no_header": "sheet_header",
    "header_maybe": "sheet_header", "copies": "duplicates", "copies_small": "duplicates", "duplicates": "duplicates",
    "entity": "row_unit", "entity_few": "row_unit", "entity_once": "row_unit", "group_split": "row_unit",
    "no_entity_id": "row_unit",
    "hidden_entity": "row_unit", "time_order": "time_column", "test_split": "test_split", "censoring": "censoring",
    "target_missing": "target_blank", "no_inputs": "analyzable", "only_text": "analyzable", "few_rows": "analyzable",
    "summary_report": "analyzable", "pair_matrix": "analyzable", "no_target": "analyzable", "agent": "other",
    # 읽을 때 바꾼 것 — 빈 값으로 읽은 표시, 숫자로 읽은 방식
    "hidden_missing": "hidden_missing", "maybe_missing": "hidden_missing", "open_date": "hidden_missing",
    "decimal_comma": "text_in_number", "decimal_mixed": "text_in_number", "point_thousands": "text_in_number",
    "euro_amount": "text_in_number", "paren_negative": "text_in_number",
    "triangle_sign": "text_in_number", "limits": "range", "nested": "multi_value",
    "thousands": "type", "shortened": "type", "sign_last": "type", "unit": "unit", "percent": "target",
    "leading_zero": "type", "code_like": "type", "long_number": "type", "id_like": "type",
    "time_gaps": "time_column", "time_twice": "time_column", "header_guess": "sheet_header",
    "two_row_header": "sheet_header", "repeated_header": "sheet_header", "unit_row": "sheet_header",
    "maybe_totals": "total_rows", "note_rows": "total_rows", "key_twice": "duplicates",
    "target_bad": "target", "split_answer": "target", "target_per_entity": "target", "other_outcomes": "target",
    "too_good": "known_at_prediction", "later_series": "known_at_prediction",
    "only_ids": "analyzable", "only_time": "analyzable", "not_tables": "analyzable",
    "swapped": "range", "stuck": "range", "numeric_code": "type", "long_table": "analyzable",
    "wide_series": "analyzable",
    "grid": "row_unit", "side_by_side": "sheet_header",
    "unreadable": "analyzable",
}  # fmt: skip
# 이 성질 칸에 적되 '문제'로 보지 않는 기록(읽은 방식만 알림) — 칸은 ok 로 두고 근거에 남긴다
NOTE_ONLY = frozenset({
    "thousands", "shortened", "sign_last", "leading_zero", "code_like", "long_number", "time_gaps", "zones",
    "month_only",
    "high_cardinality", "renamed", "joined", "reshaped", "unit", "percent", "id_like", "blank",
})  # fmt: skip
# 질문 번호 앞부분 → 성질
QUESTION_PROP = {
    "number": "text_in_number", "point": "text_in_number", "decimal": "text_in_number",
    "comma": "text_in_number", "unit": "unit",
    "scale": "unit", "pii": "pii", "code": "hidden_missing", "blank_words": "hidden_missing", "range": "range",
    "future": "range", "reversed": "range", "meaning": "meaning", "nameless": "meaning",
    "leak": "known_at_prediction", "total_rows": "total_rows", "hidden_totals": "total_rows",
    "test_rows": "test_rows", "shifted_rows": "shifted_rows", "reversals": "reversals",
    "summary_table": "analyzable",
    "header_two": "sheet_header",
    "sheet": "sheet_header", "header_guess": "sheet_header", "header_maybe": "sheet_header", "copies": "duplicates",
    "entity": "row_unit", "hidden_entity": "row_unit", "row_time": "time_column", "row_date": "time_column",
    "target": "target",
    "target_blank": "target_blank", "dateorder": "type", "datemixed": "type", "datenumber": "type",
}  # fmt: skip
# 판정을 올리지 않는 발견(기록만) — 장부에 그대로 남고 화면에 보인다. 여기에 없는 주의·강함 발견은 지금처럼 올린다
# 행이 적다·열에 비해 행이 적다: 어떤 결정도 바꾸지 않는 안내. AI 혼자의 '결과 뒤 값' 의견: AI 만의 판단은 판정을
# 올리지 않는다(장부 known_at_prediction 에 by=ai 로 드러난다)
RECORD_ONLY = frozenset({"drift", "rows_small", "wide", "leak_by_meaning"})


def _make_cell(p: str, col: str | None, v: str, by: str, why: str = "", q: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {"p": p, "col": col, "v": v, "by": by}
    if why:
        out["why"] = why[:240]
    if q:
        out["q"] = q
    return out


def _explain_not_applicable(p: str, c: dict[str, Any], inputs: set[str]) -> str | None:
    """이 열에 해당하지 않으면 그 이유. 해당하면 None."""
    kind, role = c.get("kind"), c.get("role")
    if kind == "empty" or role == "constant":
        return "빈 열이거나 한 값뿐인 열"
    if p in ("unit_shift",) and kind != "number":
        return "숫자 열이 아님"
    if p in ("label_variants", "multi_value", "code_label_mix") and kind not in ("category", "text"):
        return "글·범주 열이 아님"
    if p == "unit" and kind == "date":
        return "날짜 열"
    if p == "range" and kind not in ("number", "date"):
        return "숫자·날짜 열이 아님"
    if p == "known_at_prediction" and c["name"] not in inputs:
        return "입력으로 쓰지 않는 열"
    return None


# 대상이 생겨난 날짜 — 어느 표에서든 행의 때가 아니다(출생신고일은 신고한 때라 다르다)
_BORN = re.compile(
    r"(?i)(?:출생|생년|생일|태어|준공|설립|건축|건립)(?!.*(?:신고|등록|접수))|"
    r"birth|\bdob\b|\bbuilt\b|founded|establish"
)
# 대상을 들여놓은 날짜 — 대상의 성질일 수도, 그 일을 적은 표의 때일 수도 있다
_MADE = re.compile(r"(?i)설치|제조|install|manufactur")
# 결과가 나온 뒤에 적는 날짜
_ENDS = re.compile(
    r"(?i)종료|완료|해지|탈퇴|퇴원|퇴사|반납|반품|취소|사망|폐기|고장|마감|종결|회수|처리|변제|상환|도착|출항|배송|"
    r"기한|만료|만기|출하|납품|입금|수령|정산|철거|환불|회신|마지막|최근|"
    r"\bend|finish|complet|close|cancel|churn|discharg|return|refund|death|died|fail|deliver|resolv|depart|expir|deadline|(?:^|_)(?:last|due)"
)


# 이름이나 뜻이 때·순서를 말하는 숫자 열
_WHEN = re.compile(
    r"(?i)회차|차수|일차|주차|시점|시각|순번|순서|경과|연도|년도|연차|분기|교시|"
    r"(?<![a-z])(?:time|timestamp|step|day|week|month|quarter|year|yr|period|round|epoch|cycle|seq|sequence|visit|wave|t)"
    r"(?:s|_?(?:no|num|idx|index))?(?![a-z])"
)
# 때일 수도 아닐 수도 있는 한 글자('월 소득' · '주 코드') — 정하지 않고 묻는다
_MAYBE_WHEN = re.compile(r"(?<![가-힣])(?:년|월|일|주)(?![가-힣])")
_YEAR = re.compile(r"(?i)연도|년도|(?<![가-힣])(?:년|해)(?![가-힣])|(?<![a-z])(?:year|yr)(?![a-z])")
# 해를 적었지만 대상의 성질인 것(연식·출시 연도)
_YEAR_OF_THING = re.compile(
    r"(?i)연식|모델|출시|개봉|발행|졸업|입학|입사|최초|처음|첫|model|release|publi|graduat|first|since"
)


def _find_year_columns(work: pd.DataFrame, columns: list[dict[str, Any]], skip: set[str], text: Any) -> list[str]:
    """행의 때로 볼 만한 연도 열 — 이름이나 뜻이 해를 말하고 값도 해다. 대상이 생겨난 해·연식은 아니다."""
    out = []
    for c in columns:
        name = c["name"]
        if c.get("kind") != "number" or name in skip or name not in work or not _YEAR.search(text(name)):
            continue
        x = pd.to_numeric(work[name], errors="coerce").dropna()
        if len(x) < 0.5 * len(work) or x.nunique() < 2 or not ((x % 1 == 0) & x.between(1800, 2100)).all():
            continue
        if not any(rx.search(text(name)) for rx in (_BORN, _MADE, _YEAR_OF_THING)):
            out.append(name)
    return out


def is_year_column(x: pd.Series) -> bool:
    v = pd.to_numeric(x, errors="coerce").dropna()
    return bool(len(v) and ((v % 1 == 0) & v.between(1800, 2100)).all())


def _is_fixed_per_entity(work: pd.DataFrame, name: str, owners: Iterable[str]) -> bool:
    """되풀이되는 대상마다 이 날짜가 하나로 정해져 있나(설치일·생년월일). 대상이 되풀이되지 않으면 알 수 없다."""
    for owner in owners:
        if owner not in work or owner == name:
            continue
        rows = work[[owner, name]].dropna()
        groups = rows.groupby(owner)[name]
        repeated = groups.size() >= 2
        if repeated.sum() >= 5 and (groups.nunique()[repeated] <= 1).mean() >= 0.95:
            return True
    return False


def conclude_time_column(
    work: pd.DataFrame,
    columns: list[dict[str, Any]],
    plan: dict[str, Any],
    pii: dict[str, str],
    skip: Iterable[str],
    guesses: dict[str, str] | None = None,
    answered: dict[str, str] | None = None,
) -> dict[str, Any]:
    """행의 때를 적은 열 — 날짜·순번 열이 있으면 반드시 결론을 낸다(비워 둔 채 넘어가지 않는다).

    이미 정한 시간 열이 있으면 그대로. 없으면 반쯤 이상 채워진 날짜 열 가운데 행마다 가장 먼저 오는 열(뒤에 오는
    날짜는 결과가 나온 뒤에 적는 값일 때가 많다). 다만 대상마다 하나로 정해진 날짜는 다른 날짜가 있으면 고르지 않는다.
    생겨난 날(생년월일)이거나, 들여놓은 날(설치일)이면서 값도 대상마다 하나면 계산이 정한다. 근거가 하나뿐이면(이름만
    설치일, 또는 주문마다 하나인 주문일) 어느 쪽인지 값으로는 가릴 수 없다 — ``doubt`` 에 후보를 적어 사람에게 묻는다.
    answered: 시간 순서인지 이미 답한 열과 그 답 — 시간이라고 한 열은 그대로 쓰고, 아니라고 했거나 모른다고 한 열은
    빼고 나머지를 본다. 뜻을 고쳐 의심이 풀려도 답이 사라지지 않게 ``answered`` 로 돌려준다.
    뜻(guesses: AI 가 짐작한 뜻)은 이름이 스스로 말해 주지 않는 열에서만 본다.
    날짜가 없으면 이름이나 뜻이 해를 말하는 연도 열, 그다음 값이 되풀이되며 오르는 정수(일차·회차).
    정렬돼 있다는 것만으로는 시간이라고 하지 않는다(지역 번호로 정렬한 표) — 이름이나 뜻이 때를 말할 때만 고르고,
    뜻이 다른 것을 말하면 쓰지 않고, 아무 말도 하지 않으면 사람에게 묻는다(``doubt`` + ``ask``).
    겹치지 않고 1씩 오르는 정수는 번호로 보고 '시간 순서 없음'으로 가정한다.
    """
    skip = set(skip) | set(pii)
    guesses = guesses or {}

    def describe_known_time(name: str) -> str:
        return f"{get_readable_name(name)} {guesses.get(name) or ''}"

    dates = [
        c["name"] for c in columns
        if (c.get("kind") == "date" or c.get("role") == "date") and c["name"] not in skip
        and c["name"] in work and work[c["name"]].notna().mean() >= 0.5
    ]  # fmt: skip
    if plan.get("time_column"):
        why = f"행의 때: '{plan['time_column']}'"
        return {"column": plan["time_column"], "by": "calc", "why": why, "dates": dates}
    if dates:
        return _choose_first_date(dates, work, guesses, plan, columns)
    years = _find_year_columns(work, columns, skip, describe_known_time)
    if years:
        plan["time_column"] = years[0]
        why = f"날짜 열이 없어 연도 열 '{years[0]}' 를 행의 때로 보았습니다."
        doubt = years if len(years) > 1 else []
        return {"column": years[0], "by": "calc_candidate", "why": why, "doubt": doubt, "dates": years}
    runs = []
    for c in columns:
        name = c["name"]
        if c.get("kind") != "number" or name in skip or name not in work:
            continue
        x = pd.to_numeric(work[name], errors="coerce")
        if x.isna().any() or len(x) < 20 or not np.allclose(x, np.round(x)):
            continue
        steps = np.diff(x.to_numpy())
        if (steps >= 0).mean() < 0.99 or x.nunique() < 3:
            continue
        if x.is_unique:  # 1씩 오르며 겹치지 않는 정수는 대개 번호다
            continue
        runs.append(name)
    said_so = {c: a for c, a in (answered or {}).items() if c in runs}
    yes = [c for c, a in said_so.items() if a == "time"]
    rest = [c for c in runs if c not in said_so]
    timed = [c for c in rest if _WHEN.search(describe_known_time(c))] if not yes else []
    if timed:
        plan["time_column"] = timed[0]
        return {"column": timed[0], "by": "calc_candidate",
                "why": f"날짜 열이 없어, 행을 따라 되풀이되며 오르는 정수 '{timed[0]}' 를 "
                       "시간 순서로 보았습니다.", "answered": list(said_so)}  # fmt: skip
    # 이름도 뜻도 무엇인지 말하지 않거나, 때일 수도 있는 말이 섞였다
    silent = (
        yes
        or [
            c
            for c in rest
            if get_readable_name(c) == c and not guesses.get(c) or _MAYBE_WHEN.search(describe_known_time(c))
        ]
        or sorted(said_so, key=lambda c: said_so[c] == "sorted")
    )
    if silent:
        why = f"'{silent[0]}' 는 행을 따라 오르지만, 시간 순서인지 번호순으로 정렬한 것인지 가리지 못했습니다."
        return {"column": None, "by": "assumed", "why": why, "doubt": silent, "sorted": True, "answered": list(said_so)}
    if runs:
        why = (
            f"날짜 열이 없습니다. '{runs[0]}' 는 행을 따라 오르지만 때를 적은 값이 아니라 시간 순서로 보지 않았습니다."
        )
        return {"column": None, "by": "assumed", "why": why}
    has_seq = any(
        c.get("kind") == "number" and c.get("role") in ("id", "input") and c["name"] in work
        and work[c["name"]].is_monotonic_increasing and work[c["name"]].is_unique
        for c in columns
    )  # fmt: skip
    if has_seq:
        return {
            "column": None,
            "by": "assumed",
            "why": "날짜 열이 없고 오르는 정수는 번호로 보여 시간 순서가 없다고 가정했습니다.",
        }
    return {"column": None, "by": "calc", "why": "날짜·순번 열이 없습니다.", "na": True}


def _choose_first_date(
    dates: list[str],
    work: pd.DataFrame,
    guesses: dict[str, str] | None,
    plan: dict[str, Any],
    columns: list[dict[str, Any]],
) -> dict[str, Any]:
    """날짜 열 가운데 행마다 가장 먼저 적히는 열을 행의 때로 고른다. 못 가리면 ``doubt`` 에 후보를 적는다."""
    when = {d: date_value_checks.convert_to_time(work[d]) for d in dates}
    first = {d: 0 for d in dates}
    text = {
        d: get_readable_name(d)
        if name_tells(d, guesses.get(d) or "")
        else f"{get_readable_name(d)} {guesses.get(d) or ''}"
        for d in dates
    }
    owners = [*filter(None, [plan.get("group_column")]), *(plan.get("id_columns") or []),
              *(c["name"] for c in columns if c.get("role") == "id")]  # fmt: skip
    fixed = {d for d in dates if _is_fixed_per_entity(work, d, owners)}
    made = {d for d in dates if _MADE.search(text[d])}
    sure = {d for d in dates if _BORN.search(text[d])} | (made & fixed)
    once = [d for d in dates if d in sure or d in made or d in fixed]
    moving = [d for d in dates if d not in once]
    # 남는 날짜가 모두 결과 뒤의 날짜(고장일)면 그것으로 바꾸지 않는다
    held = once if any(not _ENDS.search(text[d]) for d in moving) else []
    maybe = [d for d in held if d not in sure]
    several = len(dates) > 1
    dates = [d for d in dates if d not in held]
    if len(dates) > 1:
        stack = pd.DataFrame({d: when[d] for d in dates}).dropna(how="all")
        earliest = stack.idxmin(axis=1, skipna=True).dropna() if len(stack) else pd.Series(dtype=object)
        first.update(earliest.value_counts().to_dict())
    pick = max(dates, key=lambda d: (first[d], when[d].notna().mean()))
    plan["time_column"] = pick
    why = f"행의 때를 '{pick}' 로 보았습니다"
    if len(dates) > 1:
        why += " — 날짜 열 가운데 행마다 가장 먼저 적히는 열입니다."
    why += "." if several and len(dates) == 1 else "" if several else "(날짜 열이 하나)."
    if held:
        why += f" 대상마다 한 번 정해지는 날짜({', '.join(held[:3])})는 행의 때로 보지 않았습니다."
    doubt = [pick, *maybe, *(d for d in moving if d != pick)] if maybe else []
    return {"column": pick, "by": "calc_candidate", "why": why, "doubt": doubt, "dates": list(when)}


def _is_one_group(part: pd.DataFrame, work: pd.DataFrame, columns: list[dict[str, Any]]) -> bool:
    """그 줄들이 다른 열의 한 묶음(한 상품의 모든 줄)과 같은지 — 그러면 멈춘 것이 아니라 그 묶음의 값이다."""
    for c in columns:
        name = c["name"]
        if c.get("kind") != "category" or name not in part or part[name].nunique() != 1:
            continue
        if int((work[name] == part[name].iloc[0]).sum()) <= 1.1 * len(part):
            return True
    return False


def run_shape_detectors(
    work: pd.DataFrame,
    columns: list[dict[str, Any]],
    info: dict[str, Any],
    plan: dict[str, Any],
    inputs: list[str],
    target: str | None,
    pii: dict[str, str],
    ids: Iterable[str],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str | None], tuple[bool, str]]]:
    """새 탐지기를 모두 돌린다 → (화면에 적을 발견들, 칸마다 (찾음, 근거)). 예외가 난 탐지기의 칸은 비워 둔다."""
    notes = info.get("columns") or {}
    seen: dict[tuple[str, str | None], tuple[bool, str]] = {}
    found: list[dict[str, Any]] = []
    broken: set[str] = set()  # 표 프로그램이 값을 바꿔 적었는지 보는 열
    order = work[plan["time_column"]] if plan.get("time_column") in work else None

    def run_detector(p: str, col: str | None, fn: Any, *args: Any) -> None:
        try:
            res = cache_by_content(fn)(*args)
        except Exception:  # noqa: BLE001 — 탐지기가 실패하면 그 칸은 '확인 못 함'으로 남는다
            return
        seen[(p, col)] = res if res is not None else (None, "값이 적어 판단하지 못했습니다.")

    _run_column_detectors(columns, work, pii, run_detector, notes, seen, broken, order, found)
    finds = {
        "multi_value": "multi_value", "code_label_mix": "code_label_mix", "label_variants": "label_variants",
        "unit": "pct_mix", "unit_shift": "unit_shift", "text_in_number": "text_in_number", "type": "numeric_code",
    }  # fmt: skip
    broken |= {c["name"] for c in columns if c.get("kind") in ("category", "text")}
    for (p, col), (hit, why) in seen.items():
        if hit:
            code, level = finds[p], "info"
            if p == "type" and col in broken:  # 원래 값이 사라졌을 수 있다 — 되돌리려면 원본 파일이 필요하다
                code, level = "broken_dates", "caution"
            if p == "unit_shift":  # 값의 수준이 몇 배로 바뀐 것은 그냥 지나칠 일이 아니다
                level = "caution"
            found.append({"step": 5, "code": code, "level": level, "text": f"'{col}': {why}", "columns": [col]})

    numbers = [c["name"] for c in columns if c.get("kind") == "number" and c["name"] in work and c["name"] not in pii]
    try:
        for col, res in value_shape_checks.find_swapped_pairs(work, numbers).items():
            seen[("range", col)] = res
            found.append({"step": 10, "code": "swapped", "level": "info", "text": res[1], "columns": [col]})
    except Exception:  # noqa: BLE001 — 실패하면 범위 칸은 다른 근거대로 남는다
        pass
    ignore = [c for c in ids if c in work] + [c for c in pii if c in work]
    run_detector("duplicates", None, value_shape_checks.find_duplicate_rows, work, ignore)
    hit = seen.get(("duplicates", None))
    if hit and hit[0]:
        found.append({"step": 6, "code": "duplicates", "level": "info", "text": hit[1], "columns": []})
    for c in columns:
        if c.get("kind") == "category" and c["name"] in work:
            run_detector("test_split", c["name"], value_shape_checks.split_marker, work[c["name"]])
    for (p, col), (hit, why) in list(seen.items()):
        if p == "test_split" and hit:
            found.append({"step": 8, "code": "test_split", "level": "info",
                          "text": f"'{col}': {why} 입력으로 쓰지 않고, 2단계 이후 나눔에 참고합니다.",
                          "columns": [col]})  # fmt: skip
    if target and target in work:
        try:
            plan["censoring"] = _look_unsettled(work, target, plan)
        except Exception:  # noqa: BLE001 — 실패하면 그 칸은 '확인 못 함'으로 남는다
            plan.pop("censoring", None)
    if plan.get("time_column") in work:
        dates = [c["name"] for c in columns if c.get("kind") == "date" and c["name"] in inputs]
        try:
            later = date_value_checks.find_later_dates(work, plan["time_column"], dates)
        except Exception:  # noqa: BLE001
            later = {}
        for col, why in later.items():
            seen[("known_at_prediction", col)] = (True, why)
            found.append({"step": 7, "code": "later_date", "level": "info", "text": why, "columns": [col]})
    return found, seen


def _run_column_detectors(
    columns: list[dict[str, Any]],
    work: pd.DataFrame,
    pii: dict[str, str],
    run_detector: Callable[..., None],
    notes: Any,
    seen: dict[tuple[str, str | None], tuple[bool, str]],
    broken: set[str],
    order: Any,
    found: list[dict[str, Any]],
) -> None:
    """열마다 그 종류에 맞는 탐지기를 돌려, 찾은 것을 ``seen`` · ``found`` · ``broken`` 에 적는다."""
    for c in columns:
        name = c["name"]
        if name not in work or name in pii:
            continue
        s, kind = work[name], c.get("kind")
        run_detector("text_in_number", name, value_shape_checks.find_text_in_number, notes.get(name) or {}, not pii)
        if kind in ("category", "text"):
            run_detector("multi_value", name, value_shape_checks.find_multi_values, s)
            run_detector("code_label_mix", name, value_shape_checks.find_code_label_mix, s)
            run_detector("label_variants", name, value_shape_checks.find_label_variants, s)
            run_detector("type", name, value_shape_checks.find_broken_values, s)
        if c.get("date_mixed"):
            seen[("type", name)] = True, c["date_mixed"]
            broken.add(name)
        if kind == "number":
            run_detector("unit", name, value_shape_checks.find_percent_mix, s)
            run_detector("unit_shift", name, value_shape_checks.find_unit_shift, s, order)
            if order is not None and not (seen.get(("unit_shift", name)) or [False])[0]:
                run_detector(
                    "unit_shift", name, value_shape_checks.find_unit_shift, s
                )  # 날짜 순서가 아니라 적은 순서로 바뀌었을 수 있다
            run_detector("type", name, value_shape_checks.find_numeric_code, s)
            if not (seen.get(("type", name)) or [False])[0]:
                run_detector("type", name, value_shape_checks.find_lost_zeros, s, name)
            if (at := value_shape_checks.find_stuck_run(s)) and not _is_one_group(
                work.iloc[at["first"] - 1 : at["last"]], work, columns
            ):
                found.append({"step": 10, "code": "stuck", "level": "caution", "columns": [name],
                              "text": f"'{name}' 은(는) {at['first']:,}~{at['last']:,}번째 줄 {at['rows']:,}줄에서 "
                                      f"{at['value']:g} 만 이어집니다. "
                                      + (f"이런 자리가 {at['times']}곳입니다. " if at["times"] > 1 else "")
                                      + "재는 기계가 멈췄을 수 있습니다."})  # fmt: skip
            cut = value_shape_checks.find_cut_numbers(s)
            if cut[0]:
                seen[("type", name)] = cut
                broken.add(name)


def _look_unsettled(work: pd.DataFrame, target: str, plan: dict[str, Any]) -> dict[str, Any]:
    """결과가 아직 정해지지 않은 최근 행이 있나 — 볼 수 없으면 왜 못 보는지. 질문은 ``ask_censoring`` 이 낸다."""
    when, horizon = plan.get("time_column"), date_value_checks.read_horizon_days(target)
    intent = (plan.get("intent") or {}).get("horizon")
    waits = bool(horizon) or intent in ("days", "months", "year")
    if intent == "now" and not horizon:
        return {"state": "na", "why": "지금 상태를 맞히는 일이라 기다려야 정해지는 결과가 아닙니다."}
    if when in work and work[when].dtype.kind in "iuf" and is_year_column(work[when]):
        why = "때를 적은 열이 연도뿐이라, 마지막 해의 결과가 모두 정해졌는지 계산으로 가릴 수 없습니다."
        return {"state": "unknown", "why": why, "waits": waits}
    if when not in work:
        why = "날짜 열이 없어, 자료를 뽑을 때 결과가 모두 정해졌는지 확인하지 못했습니다."
        return {"state": "unknown", "why": why, "waits": waits}
    return {
        "date_column": when,
        "waits": waits,
        **date_value_checks.find_unsettled_rows(work[target], work[when], horizon),
    }


def _note_censoring(put: Any, plan: dict[str, Any], questions: list[dict[str, Any]]) -> None:
    """사람이 답했으면 그 답, 아니면 계산이 본 대로. 답이 없다고 계산이 찾은 문제가 사라지지 않는다."""
    look = plan.get("censoring")
    if not look:  # 계산이 실패했거나 거절되어 보지 못했다
        put("censoring", None, "unknown", "not_checked", "최근 행의 결과가 모두 정해졌는지 보지 못했습니다.")
        return
    asked = next((q for q in questions if q["id"] == "censoring" and q.get("by") == "person"), None)
    if asked and asked["answer"] in ("yes", "no"):
        said_so = "아직 정해지지 않은 행이 있다고" if asked["answer"] == "yes" else "모두 정해졌다고"
        v = "issue" if asked["answer"] == "yes" else "ok"
        put("censoring", None, v, "person", f"결과가 {said_so} 사람이 확인 / {look['why']}", asked["id"])
        return
    v, by = {
        "issue": ("issue", "calc_candidate"),
        "ok": ("ok", "calc"),
        "na": ("na", "calc"),
    }.get(look["state"], ("unknown", "assumed"))  # 가리지 못한 것 — 드러내되 판정은 올리지 않는다
    put("censoring", None, v, by, look["why"])


def build_ledger(
    *,
    columns: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    pii: dict[str, str],
    plan: dict[str, Any],
    inputs: list[str],
    target: str | None,
    seen: dict[tuple[str, str | None], tuple[bool, str]],
    time: dict[str, Any] | None,
    meanings: dict[str, str] | None = None,
    notes: dict[str, dict[str, Any]] | None = None,
    examined: Iterable[str] = (),
    ran: Iterable[str] = (),
) -> dict[str, Any]:
    """모든 칸을 만든다. 칸은 빠짐없이 미리 채우고(확인 못 함) 근거가 있는 것만 덮어쓴다.

    examined: 값 점검(튀는 값·없음 표시)을 실제로 거친 열. ran: 실제로 돌린 표 전체 점검의 성질 이름.
    """
    examined, ran = set(examined), set(ran)
    names = [c["name"] for c in columns]
    by_name = {c["name"]: c for c in columns}
    used = set(inputs)
    cells: dict[tuple[str, str | None], dict[str, Any]] = {}
    for name in names:
        for p in COLUMN_PROPS:
            na = _explain_not_applicable(p, by_name[name], used)
            cells[(p, name)] = (
                _make_cell(p, name, "na", "calc", na) if na else _make_cell(p, name, "unknown", "not_checked")
            )
    for p in TABLE_PROPS:
        cells[(p, None)] = _make_cell(p, None, "unknown", "not_checked")

    def put_cell(p: str, col: str | None, v: str, by: str, why: str = "", q: str = "") -> None:
        key = (p, col if PROPS[p][1] == "col" else None)
        if v == "ok" and by == "calc" and not why:
            why = LOOKED.get(p, "")
        if key in cells and cells[key]["v"] != "na":
            cells[key] = _make_cell(p, key[1], v, by, why, q)

    _fill_calculated_cells(names, by_name, put_cell, pii, examined, notes, meanings, seen)
    other = _fill_found_problems(findings, by_name, cells, put_cell)
    _fill_answers(questions, by_name, put_cell, cells)
    # 3-1) 계획에 적힌 값 처리 — 누가 정했든(계산·AI·사람) 장부에 드러낸다
    _reflect_plan(put_cell, plan, questions, by_name)
    # 3-2) 입력으로 쓰나 · 뺐다면 왜 — 빼는 길이 여러 곳이라, 빠진 열은 모두 이유와 함께 드러낸다
    _note_roles(put_cell, cells, columns, findings, questions, pii, plan, used, target)

    _fill_table_cells(ran, cells, put_cell, target, time, plan, questions, seen, other)
    return {"cells": list(cells.values()), "summary": summarize_ledger(list(cells.values()))}


def _fill_table_cells(
    ran: Iterable[str],
    cells: dict[tuple[str, str | None], dict[str, Any]],
    put_cell: Callable[..., None],
    target: str | None,
    time: dict[str, Any] | None,
    plan: dict[str, Any],
    questions: list[dict[str, Any]],
    seen: dict[tuple[str, str | None], tuple[bool, str]],
    other: Any,
) -> None:
    """표 전체를 두고 본 것(맞힐 값 · 행의 때 · 기타)을 칸에 적는다."""
    # 4) 표 전체
    for p in TABLE_PROPS:
        if p in ran and cells[(p, None)]["by"] == "not_checked":
            put_cell(p, None, "ok", "calc")
    if not target:
        put_cell("target", None, "unknown", "not_checked", "맞힐 값을 정하지 못함")
    elif cells[("target", None)]["by"] == "not_checked":
        put_cell("target", None, "ok", "calc", f"맞힐 값: '{target}'")
    if time:
        if time.get("na"):
            put_cell("time_column", None, "na", "calc", time["why"])
        else:
            open_ = time.get("sorted") and time["by"] != "person"  # 시간 순서인지 아직 모른다
            put_cell("time_column", None, "unknown" if open_ else "ok", time["by"], time["why"])
    if not target:
        put_cell("censoring", None, "na", "calc", "맞힐 값이 없음")
    else:
        _note_censoring(put_cell, plan, questions)
    for (p, col), (hit, why) in seen.items():
        if p == "test_split" and hit:
            put_cell("test_split", None, "issue", "calc", f"'{col}': {why}")
    if other:
        serious = [f for f in other if f.get("level") in ("caution", "strong") and f["code"] not in NOTE_ONLY]
        text = " / ".join(dict.fromkeys(f["text"][:80] for f in (serious or other)))
        put_cell("other", None, "issue" if serious else "ok", "calc", text)
    elif cells[("other", None)]["by"] == "not_checked":
        put_cell("other", None, "ok", "calc", "")


def _fill_answers(
    questions: list[dict[str, Any]],
    by_name: Any,
    put_cell: Callable[..., None],
    cells: dict[tuple[str, str | None], dict[str, Any]],
) -> None:
    """질문마다 누가 어떻게 정했는지 칸에 적는다."""
    # 3) 질문 — 누가 어떻게 정했나
    for q in questions:
        head, _, body = q["id"].partition(":")
        # 화면에 보이는 이름('rumi(되새김 시간) = 0')은 열 이름이 아닐 수 있다 — 질문 번호에서 찾는다
        places = (q.get("column"), body, body.rpartition("=")[0], body.split("=", 1)[0])
        col = next((c for c in places if c in by_name), None)
        if q["id"] == "future_cols":
            picked = q["answer"] if isinstance(q.get("answer"), list) else []
            for c in picked:
                why = "결과가 나온 뒤에 아는 값으로 보아 입력에서 뺌"
                put_cell("known_at_prediction", c, "issue", q.get("by") or "ai", why, q["id"])
            for c in q.get("seen") or []:
                if c not in picked:
                    put_cell(
                        "known_at_prediction", c, "unknown", "not_checked", "언제 정해지는 값인지 정하지 못함", q["id"]
                    )
            for c in list_known_in_advance(
                q
            ):  # 맞힌 정도까지 보여 주고 물었다 — 고르지 않은 열은 사람이 '미리 안다'고 한 것이다
                cell = cells.get(("known_at_prediction", c)) or {}
                if cell.get("v") == "issue" and not cell.get("q"):
                    put_cell(
                        "known_at_prediction",
                        c,
                        "ok",
                        "person",
                        f"사람이 미리 아는 값으로 확인 / {cell['why']}",
                        q["id"],
                    )
            continue
        p = QUESTION_PROP.get(head)
        if not p:
            continue
        if q.get("answer") is None:
            put_cell(p, col, "unknown", "calc_candidate", q["title"], q["id"])
            continue
        by = q.get("by") or "ai"
        if p == "meaning":  # 답을 들은 뜻은 확인된 것이고, 비워 둔 뜻은 아직 모르는 것이다 — 문제가 아니다
            if q["answer"] != "unknown" and head == "meaning":
                if q.get("bulk"):
                    why = f"한 열씩 보지 않고 '모두 맞습니다'로 넘긴 뜻: {q['answer']}"
                    put_cell(p, col, "ok", "person_bulk", why, q["id"])
                else:
                    put_cell(p, col, "ok", by, f"사람이 확인한 뜻: {q['answer']}", q["id"])
            continue
        if head == "row_date":  # 어느 날짜가 행의 때인지 고른 것이다 — 문제가 아니다(결론은 아래 time 이 적는다)
            continue
        if p == "known_at_prediction":
            late = q["answer"] in ("later", "after", "drop")
            if late and (p, col) in cells and cells[(p, col)]["v"] == "na":  # 이 판정으로 입력에서 빠진 열도 드러낸다
                cells[(p, col)] = _make_cell(p, col, "issue", by, q.get("ai_why") or q["title"], q["id"])
            put_cell(p, col, "issue" if late else "ok", by, q.get("ai_why") or q["title"], q["id"])
        elif q["answer"] == "unknown" or (head, q["answer"]) == (
            "code",
            "keep",
        ):  # 정하지 못해 그대로 둔 것이다 — '문제없음'도 '찾아서 처리함'도 아니다
            put_cell(p, col, "unknown", "assumed", f"{q['title']} → 정하지 못해 안전한 쪽으로 두었습니다.", q["id"])
        elif q["answer"] == "real":  # 살펴보고 실제 값으로 정했다
            put_cell(p, col, "ok", by, f"{q['title']} → 실제 값", q["id"])
        elif (head, q["answer"]) in _NO_PROBLEM:
            put_cell(p, col, "ok", by, f"{q['title']} → 문제가 아니라고 정함", q["id"])
        else:
            put_cell(p, col, "issue", by, f"{q['title']} → {q['answer']}", q["id"])


def _fill_found_problems(
    findings: list[dict[str, Any]],
    by_name: Any,
    cells: dict[tuple[str, str | None], dict[str, Any]],
    put_cell: Callable[..., None],
) -> list[dict[str, Any]]:
    """찾은 것을 맞는 칸에 적는다. 맞는 칸이 없는 것은 모아서 돌려준다 — 어떤 발견도 장부에서 빠지지 않는다."""
    # 2) 찾은 것 — 어떤 발견도 장부에서 빠지지 않는다: 맞는 칸이 없으면 표 전체의 '기타' 칸에 모은다
    other: list[dict[str, Any]] = []
    for f in findings:
        p = FINDING_PROP.get(f["code"])
        by = "ai" if f["code"] in ("agent", "leak_by_meaning") else "calc"
        cols = [c for c in (f.get("columns") or []) if c in by_name]
        if not p or (PROPS[p][1] == "col" and not cols):
            other.append(f)
            continue
        for col in cols if PROPS[p][1] == "col" else [None]:
            key = (p, col)
            if key not in cells or cells[key]["v"] == "na":
                if f.get("level") != "info" and f["code"] not in NOTE_ONLY:
                    other.append(f)  # 해당 없음으로 닫힌 칸에 걸린 문제 — 버리지 않는다
                continue
            if cells[key]["v"] == "issue" and cells[key].get("q"):
                continue  # 질문으로 이어진 칸은 질문이 정한다
            if f["code"] in NOTE_ONLY:
                if cells[key]["v"] in ("ok",) or cells[key]["by"] == "not_checked":
                    keep = cells[key].get("why")
                    put_cell(p, col, "ok", "calc", f"{keep} / {f['text']}" if keep else f["text"])
                continue
            if cells[key]["v"] == "issue" and cells[key].get("why") and f["text"] not in cells[key]["why"]:
                put_cell(p, col, "issue", cells[key]["by"], f"{cells[key]['why']} / {f['text']}")
            else:
                put_cell(p, col, "issue", by, f["text"])
    return other


def _fill_calculated_cells(
    names: list[str],
    by_name: Any,
    put_cell: Callable[..., None],
    pii: dict[str, str],
    examined: Iterable[str],
    notes: dict[str, dict[str, Any]] | None,
    meanings: dict[str, str] | None,
    seen: dict[tuple[str, str | None], tuple[bool, str]],
) -> None:
    """계산이 모든 열에서 실제로 본 것을 칸에 적는다."""
    # 1) 계산이 모든 열에 대해 실제로 본 것
    for name in names:
        c = by_name[name]
        problem = c.get("date_problem")
        if problem:
            put_cell("type", name, "issue", "calc", f"날짜 해석 문제: {problem}")
        elif c.get("kind") == "date":  # 숫자·글자 열은 탐지기(find_numeric_code · find_broken_dates)가 본 뒤에 적는다
            put_cell("type", name, "ok", "calc")
        put_cell("pii", name, "issue" if name in pii else "ok", "calc",
            f"개인정보({pii[name]})로 보아 입력에서 빼고 값을 가렸습니다." if name in pii else "")  # fmt: skip
        if c.get("kind") in ("number", "date"):
            if name in examined:
                put_cell("range", name, "ok", "calc")
                put_cell("hidden_missing", name, "ok", "calc")
        elif c.get("kind") in ("category", "text"):
            put_cell("hidden_missing", name, "ok", "calc")
            put_cell("unit", name, "ok", "calc")
        read = (notes or {}).get(name) or c.get("read") or {}
        if name not in pii and (read.get("hidden_missing") or read.get("maybe_missing")):
            shown = ", ".join(list({**(read.get("hidden_missing") or {}), **(read.get("maybe_missing") or {})})[:4])
            put_cell("hidden_missing", name, "issue", "calc_candidate", f"빈 값을 뜻할 수 있는 표시: {shown}")
        if (meanings or {}).get(name):
            put_cell("meaning", name, "ok", "person", "사람이 적어 준 뜻")
    for (p, col), (hit, why) in seen.items():
        by = "calc_candidate" if p in ("unit", "unit_shift", "known_at_prediction", "type", "range") else "calc"
        put_cell(p, col, "unknown" if hit is None else "issue" if hit else "ok", by if hit else "calc", why)


# 의심한 것이 문제가 아니라고 한 답
_NO_PROBLEM = {("test_rows", "keep"), ("shifted_rows", "keep"), ("reversals", "keep"), ("grid", "records"),
               ("total_rows", "keep"), ("hidden_totals", "keep"), ("pii", "keep"),
               ("summary_table", "records")}  # fmt: skip


def list_known_in_advance(q: dict[str, Any]) -> list[str]:
    """'아직 모르는 열이 있나요'에 사람이 답하며 고르지 않은 열 — 예측하기 전에 이미 아는 값이다."""
    if q["id"] != "future_cols" or q.get("by") != "person" or not isinstance(q.get("answer"), list):
        return []
    if q.get("carried"):  # 앞 맞힐 값을 두고 고른 것을 옮겨 왔을 뿐, 새 맞힐 값을 두고는 아직 답하지 않았다
        return []
    columns = [o["value"] for o in q["options"] if o["value"] != NOTHING]
    if q.get("shown"):  # 답할 때 보였던 열만 사람이 본 것이다
        columns = [c for c in columns if c in q["shown"]]
    elif len(q["options"]) > FOLDED_OVER:  # 접힌 열은 사람이 보지 못했을 수 있다
        columns = columns[: max(UNFOLDED, q.get("suspects") or 0)]
    return [c for c in columns if c not in q["answer"]]


def _find_decider(questions: list[dict[str, Any]], col: str, heads: Iterable[str] = ()) -> str:
    """그 열을 두고 답한 질문이 있으면 누가 답했는지(person|ai|default), 없으면 계산."""
    heads = set(heads)
    for q in questions:
        head, _, rest = q["id"].partition(":")
        if q.get("answer") is None or (heads and head not in heads):
            continue
        rest = rest.split("=", 1)[0]
        if q.get("column") == col or rest == col or rest.startswith(col + "|") or rest.endswith("|" + col):
            return q.get("by") or "ai"
    return "calc"


def _reflect_plan(put: Any, plan: dict[str, Any], questions: list[dict[str, Any]], by_name: dict[str, Any]) -> None:
    def mark_cell(p: str, col: str, why: str, heads: Iterable[str]) -> None:
        if col in by_name:
            put(p, col, "issue", _find_decider(questions, col, heads), why)

    for col, vals in (plan.get("missing_codes") or {}).items():
        shown = ", ".join(str(v) for v in list(vals)[:4])
        mark_cell(
            "hidden_missing", col, f"빈 값으로 볼 표시로 정함: {shown}", ("code", "blank_words", "range", "future")
        )
    for col, (lo, hi) in ((c, (list(v) + [None, None])[:2]) for c, v in (plan.get("valid_range") or {}).items()):
        mark_cell("range", col, f"이 범위 밖 값은 빈 값으로 봄: {lo} ~ {hi}", ("range",))
    for col in plan.get("unit_scale") or {}:
        mark_cell("unit", col, "한쪽 값의 단위를 맞추기로 정함", ("unit", "scale"))
    for col in plan.get("as_number") or []:
        mark_cell("text_in_number", col, "글자가 섞였지만 숫자로 읽기로 정함", ("number",))
    odd = plan.get("odd_dates") or {}
    for col in odd.get("future") or []:
        mark_cell("range", col, "앞날 날짜는 빈 값으로 봄", ("future",))
    for pair in odd.get("reversed") or []:
        for col in pair:
            mark_cell("range", col, f"{' → '.join(map(str, pair))} 순서가 뒤바뀐 행은 빈 값으로 봄", ("reversed",))


def _note_roles(put: Any, cells: dict[Any, Any], columns: list[dict[str, Any]], findings: list[dict[str, Any]],
                questions: list[dict[str, Any]], pii: dict[str, str], plan: dict[str, Any], used: set[str],
                target: str | None) -> None:  # fmt: skip
    ids = set(plan.get("id_columns") or [])
    for c in columns:
        name = c["name"]
        if cells[("role", name)]["v"] == "na":
            continue
        if name == target:
            put("role", name, "ok", "calc", "맞힐 값(타겟)")
            continue
        if name in used:
            put("role", name, "ok", "calc")
            continue
        if c.get("kind") == "date" and name not in (plan.get("exclude") or []):
            put(
                "role",
                name,
                "ok",
                "calc",
                "날짜 열 — 때·순서로 씀" + (" (행의 때)" if plan.get("time_column") == name else ""),
            )
            continue
        if name in pii:
            why = f"개인정보({pii[name]})"
        elif name == plan.get("split_column"):
            why = "학습/평가 나눔 표시"
        elif name in ids:
            why = "번호 열"
        else:
            said = [f["text"] for f in findings if name in (f.get("columns") or [])]
            why = said[0] if said else "입력에서 뺌"
        put("role", name, "issue", _find_decider(questions, name), f"입력에서 뺌 — {why}"[:240])


# 열의 뜻을 알아야 '문제없음'이라고 할 수 있는 점검 — 값만 보아서는 걸린 것이 없다는 것까지만 안다
NEEDS_MEANING = frozenset({"range", "hidden_missing", "unit", "pii", "known_at_prediction"})
MEANING_OPEN = "계산으로 걸린 것은 없지만, 열의 뜻이 확인되지 않아 문제없다고 할 수 없습니다."


def record_ai_views(ledger: dict[str, Any], *, meanings: dict[str, dict[str, Any]], scan: dict[str, tuple[str, str]],
           shortened_steps: Iterable[str], skipped_steps: Iterable[str]) -> dict[str, Any]:  # fmt: skip
    """AI 가 본 것을 칸에 적는다(판정은 바꾸지 않는다).

    meanings: 열 → {"meaning", "sure", "open"} (AI 가 읽은 뜻. open: 사람에게 확인받아야 하는 뜻)
    scan: 열 → (after|unsure|before, 이유) — 목록으로 훑어본 것
    shortened_steps / skipped_steps: 질문이 많아 줄였거나 AI 가 아예 보지 못한 단계 — 그 단계의 확인 못 한 칸에 표시.
    """
    cut, skipped = set(shortened_steps), set(skipped_steps)
    out = []
    for cell in ledger["cells"]:
        cell = dict(cell)
        p, col = cell["p"], cell["col"]
        if p == "meaning" and col in meanings and cell["by"] == "not_checked":
            m = meanings[col]
            cell.update(v="ok" if m.get("sure") else "unknown", by="ai",
                        why=("" if m.get("sure") else "짐작한 뜻: ") + str(m.get("meaning") or "")[:120])  # fmt: skip
        if p == "known_at_prediction" and col in scan and cell["by"] == "not_checked":
            word, why = scan[col]
            cell.update(v={"after": "issue", "unsure": "unknown"}.get(word, "ok"), by="ai_scan",
                        why=f"AI 가 목록으로 훑어봄: {why}"[:240])  # fmt: skip
        open_ = (meanings.get(col) or {}).get("open")
        if open_ and p in NEEDS_MEANING and cell["v"] == "ok" and cell["by"] in ("calc", "ai", "ai_scan"):
            # 계산이 걸린 것이 없다고 해서 문제없는 것이 아니다 — 무엇의 값인지 모르면 견줄 기준이 없다
            cell.update(v="unknown", by="not_checked", why=MEANING_OPEN)
        step = PROPS[p][2]
        if cell["by"] == "not_checked" and cell["v"] != "na":
            if step in skipped:
                cell["why"] = "AI 가 이 단계를 보지 못했습니다."
            elif step in cut:
                cell["by"], cell["why"] = "too_many", "질문이 많아 보지 못했습니다."
        out.append(cell)
    # 입력으로 쓴다는 결정은 '예측하는 때 이미 아는 값'이라는 판단에 기댄다 — 그보다 확실한 것처럼 적지 않는다
    known = {c["col"]: c for c in out if c["p"] == "known_at_prediction"}
    for cell in out:
        basis = known.get(cell["col"]) if cell["p"] == "role" and cell["v"] == "ok" else None
        if basis and basis["v"] != "na" and basis["by"] in OPEN_BY and cell["by"] == "calc" and not cell.get("why"):
            why = "입력으로 씀 — 예측하는 때 이미 아는 값인지는 계산이나 사람이 확인하지 않았습니다."
            cell.update(v="ok" if basis["v"] == "ok" else "unknown", by=basis["by"], why=why)
    return {**ledger, "cells": out, "summary": summarize_ledger(out)}


def list_caution_reasons(ledger: dict[str, Any], inputs: Iterable[str]) -> list[str]:
    """판정을 '주의'로 올릴 까닭(열 이름과 함께). 계산이 찾았고 아무도 닫지 않은, 표·행·입력을 바꾸는 칸만."""
    used = set(inputs)
    out = []
    for cell in ledger["cells"]:
        if (
            cell["p"] not in RAISES
            or cell["v"] not in ("issue", "unknown")
            or cell["by"] not in ("calc", "calc_candidate")
        ):
            continue
        if cell.get("q"):  # 질문으로 이어졌다 — 답이 없으면 그 질문이 멈추고, 답이 있으면 닫혔다
            continue
        if cell["p"] == "known_at_prediction" and cell["col"] not in used:
            continue
        if cell["p"] in ("analyzable", "target", "time_column"):
            continue  # 거절·질문·결론으로 이미 다뤄진다
        where = f"'{cell['col']}' " if cell["col"] and f"'{cell['col']}'" not in (cell.get("why") or "") else ""
        out.append(f"{where}{cell.get('why') or PROPS[cell['p']][4]}".strip())
    return out


def summarize_ledger(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """화면에 바로 쓰는 요약 — 열린 칸(문제·모름)을 앞에, AI 만 본 칸은 한 묶음 개수로."""
    count: dict[str, int] = {}
    for c in cells:
        count[c["v"]] = count.get(c["v"], 0) + 1
    issues = [c for c in cells if c["v"] == "issue"]
    unknown = [c for c in cells if c["v"] == "unknown"]
    ai_only = [c for c in cells if c["v"] != "na" and c["by"] in OPEN_BY]
    return {
        "cells": len(cells),
        "by_value": count,
        "issues": [{"p": c["p"], "col": c["col"], "by": c["by"], "why": c.get("why", "")} for c in issues][:60],
        "unknown": [{"p": c["p"], "col": c["col"], "by": c["by"]} for c in unknown][:60],
        "ai_only": len(ai_only),
        "not_checked": sum(1 for c in cells if c["by"] in ("not_checked", "too_many") and c["v"] != "na"),
        "labels": {p[0]: p[4] for p in PROPERTIES},
    }


def check_complete(ledger: dict[str, Any], columns: list[str]) -> list[str]:
    """계약: 모든 (열 성질 × 열)과 표 성질에 칸이 하나씩 있고, 확인 못 한 칸이 'ok' 가 아니다. 어긋난 것 목록."""
    have = {(c["p"], c["col"]) for c in ledger["cells"]}
    want = {(p, n) for p in COLUMN_PROPS for n in columns} | {(p, None) for p in TABLE_PROPS}
    bad = [f"빠진 칸: {p}·{n}" for p, n in sorted(want - have, key=str)]
    bad += [f"확인 못 했는데 ok: {c['p']}·{c['col']}" for c in ledger["cells"]
            if c["v"] == "ok" and c["by"] in ("not_checked", "too_many")]  # fmt: skip
    return bad
