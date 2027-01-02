"""한 행이 무엇을 뜻하는지 묻는다 — 같은 대상의 반복, 시간 순서의 기록, 집계표."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis import hidden_entity_checks, row_checks, time_checks
from pipelines.tabular_ml.diagnosis.column_checks import is_number
from pipelines.tabular_ml.diagnosis.column_names import get_display_name, is_named_like
from pipelines.tabular_ml.diagnosis.diagnosis_format import ColumnFact, Plan
from pipelines.tabular_ml.diagnosis.diagnosis_report import UNKNOWN, DiagnosisReport, join_names
from pipelines.tabular_ml.diagnosis.drift_checks import find_drift, is_counting_up
from pipelines.tabular_ml.diagnosis.target_checks import MIN_PER_CLASS, MIN_ROWS, get_target_type


def ask_row_unit(
    r: DiagnosisReport,
    work: pd.DataFrame,
    columns: list[ColumnFact],
    target: str | None,
    plan: Plan,
    computed: set[str] | frozenset[str] = frozenset(),
) -> None:
    """한 행의 뜻 — 대상 반복, 집계표, 시간 기록. computed: 다른 열로 계산한 열."""
    entities = row_checks.find_entities(work, columns, target, (plan.get("fill_down") or [])[:1])
    timed = _ask_time(r, work, columns, target, plan)
    if timed is not None:  # 시간 기록의 대상은 이미 안다 — 정답이 대상마다 하나뿐일 때만 어떻게 쓰는지 더 묻는다
        entities = [
            e for e in entities
            if e["column"] not in timed and not (timed and (work.groupby(timed)[e["column"]].nunique() <= 1).all())
            or target and is_fixed_per_entity(work, e["column"], target)
        ]  # fmt: skip
    if timed and timed[0] not in {e["column"] for e in entities}:
        # 시간 기록의 대상도 처음 보는 대상을 예측하는지는 따로 정한다 — 말없이 '이미 아는 대상'으로 두면
        # 대상 번호가 입력에 남는다(설비 번호). 대상인 것은 확실하므로 '소속'·'보통 값'은 고르지 않게 된다
        entities.append({"column": timed[0], "count": int(work[timed[0]].nunique()), "fixed": [], "named": True,
                         "sure": True, "firm": True, "must": True, "looks_only": False})  # fmt: skip
    guessed = {e["column"] for e in entities if e["looks_only"]}
    if timed is None and guessed & set(row_checks.find_grid(work, columns, target) or ()):
        entities = [e for e in entities if not e["looks_only"]]  # 집계표의 항목이라 되풀이된다 — 집계표인지 묻는다
    for e in entities:
        _ask_entity(r, work, columns, target, plan, e)
    told = {r.answers.get(f"entity:{e['column']}", "" if e["must"] else None) for e in entities}  # "": 답을 기다린다
    if timed is None and all(e["looks_only"] for e in entities) and not told & {"new", "same", ""}:
        # 되풀이되는 대상의 번호 열을 이미 안다면 번호가 없는지 물을 까닭이 없다.
        # 계산한 열은 재료가 같으면 늘 같다 — 함께 되풀이되어도 같은 대상이라는 근거가 아니다
        _ask_hidden_entity(r, work, [c for c in columns if c["name"] not in computed], target, guessed)
    if timed is None:
        again = time_checks.find_same_moment(work, columns, target, [e["column"] for e in entities])
        if again:
            _note_twice(r, again["columns"], again["twice"])
        firm = {e["column"] for e in entities if e["firm"]}
        _ask_grid(r, work, columns, target, {e["column"] for e in entities}, firm)
    note_drift(r, work, columns, target, plan)


_BIRTH = re.compile(r"(?i)생년|생일|출생|birth|dob")
_FEW_CASES = "정답이 대상마다 하나뿐이라 실제 사례가 모자랄 수 있는 일이라"
_STOPS = "반복 대상이라고 답하면 대상 수가 모자라 분석을 멈추게 되는 일이라"
_SEASONS = 18 * 30  # 이보다 짧은 기간의 변화는 계절과 구별할 수 없다(일)


def note_drift(
    r: DiagnosisReport, work: pd.DataFrame, columns: list[ColumnFact], target: str | None, plan: Plan
) -> None:
    """시간이 지나며 정답이나 값의 모양이 크게 달라졌는지."""
    dates = [
        c["name"]
        for c in columns
        if c["role"] == "date" and c["name"] != target and not is_named_like(_BIRTH, c["name"])
    ]
    if plan.get("time_column") in dates:
        dates = [plan["time_column"]]
    skip = {
        *dates,
        *plan["exclude"],
        *(plan.get("id_columns") or []),
        plan.get("source_column"),
    }  # 파일 이름은 값이 아니다
    looked = [c["name"] for c in columns if c["role"] == "input" and c["name"] not in skip and c["name"] != target]
    for when in dates[:2]:
        moved = [e for e in find_drift(work, work[when], looked, target) if not e["repeats"]]
        moved = [e for e in moved if e["target"] or not is_counting_up(work, work[when], e["column"])]
        if not moved:
            continue
        span = (work[when].max() - work[when].min()).days
        names = [e["column"] for e in moved]
        what = f"맞힐 값 '{target}' 의 모양이" if moved[0]["target"] else f"{join_names(names)} 의 모양이"
        season = " 기간이 짧아 계절 탓일 수도 있습니다." if span < _SEASONS else ""
        r.add_finding(
            6, "drift", "caution",
            f"'{when}' 앞쪽과 뒤쪽에서 {what} 크게 다릅니다.{season} 예전에 배운 것이 지금과 맞지 않을 수 있습니다.",
            "오래된 기간을 빼거나, 뒤쪽 기간으로 따로 평가해 보세요.", names,
        )  # fmt: skip
        return


def _note_twice(r: DiagnosisReport, columns: list[str], twice: int) -> None:
    r.add_finding(
        2, "time_twice", "caution",
        f"{join_names(columns)} 이(가) 똑같은 행이 {twice:,}개 더 있습니다. 같은 때를 두 번 적었거나 서로 다른 값이 "
        "섞였을 수 있습니다.", "어느 행이 맞는지 확인해 주세요.", columns,
    )  # fmt: skip


def _ask_hidden_entity(
    r: DiagnosisReport, work: pd.DataFrame, columns: list[ColumnFact], target: str | None, asked: set[str]
) -> None:
    """번호 열이 없는데 같은 대상이 되풀이되는지 — 몇 행씩 이어지면 꼭 묻고, 흩어져 있으면 기본값을 두고 묻는다."""
    hidden = hidden_entity_checks.find_running_entity(work, columns, target)
    turns = hidden_entity_checks.find_numbered_turns(work, columns)
    if turns:
        hidden = turns
        text = (
            f"{join_names(turns['columns'])} 의 끝 번호를 떼면 {turns['count']:,}가지로 묶입니다(예: S01_1, S01_2 …)."
        )
    elif hidden:
        text = f"{join_names(hidden['columns'])} 값이 몇 행씩 함께 이어집니다({hidden['runs']:,}묶음)."
    else:
        usable = [c["name"] for c in columns if c["role"] in ("input", "date") and c["name"] != target]
        hidden = hidden_entity_checks.find_scattered_entity(work, usable)
        if not hidden or hidden["kind"] != "entity":
            return
        text = f"{join_names(hidden['columns'])} 이(가) 모두 같은 행이 여러 번 나옵니다(약 {hidden['count']:,}가지)."
    if asked & set(hidden["columns"]):  # 그 번호 열이 무엇인지 따로 묻는다
        return
    running = bool(turns) or "runs" in hidden
    apart = r.answers.get("hidden_entity") == "separate"  # 답을 듣고도 같은 의심을 되풀이하지 않는다
    r.add_finding(
        2, "hidden_entity", "info" if apart else "strong" if running else "caution",
        f"{text} " + ("줄마다 다른 대상으로 보았습니다." if apart else "같은 대상을 여러 번 적은 기록일 수 있습니다."),
        columns=hidden["columns"],
    )  # fmt: skip
    answer = r.ask_question(
        "hidden_entity", "같은 사람·설비·제품을 여러 번 적은 기록인가요?",
        f"{text} 그런 기록이라면 대상을 구별하는 번호 열이 있어야 바르게 평가할 수 있습니다.",
        [("separate", "아니요, 행마다 다른 대상입니다"),
         ("repeated", "네, 같은 대상의 반복 기록입니다"),
         (UNKNOWN, "모름")],
        blocking=True, unknown_ok=None if running else "번호 열이 없어 행마다 다른 대상으로 보고 진행합니다.",
    )  # fmt: skip
    if answer == "repeated":  # 분석은 할 수 있다. 점수를 어떻게 읽어야 하는지를 알린다
        r.add_finding(
            2, "no_entity_id", "strong",
            "같은 사람이나 물건이 여러 줄에 나오지만, 누구의 줄인지 가리키는 번호 열이 없습니다. 같은 대상의 줄이 "
            "학습과 평가에 나뉘어 들어가 점수가 실제보다 좋게 나올 수 있습니다.",
            "번호 열이 있으면 넣어 다시 올려 주세요. 없으면 점수를 조심해서 읽어 주세요.", hidden["columns"],
        )  # fmt: skip


def _ask_entity(
    r: DiagnosisReport,
    work: pd.DataFrame,
    columns: list[ColumnFact],
    target: str | None,
    plan: Plan,
    entity: dict[str, Any],
) -> None:
    """같은 값이 여러 행에 반복되는 열이 소속인지, 기록이 반복되는 대상인지."""
    name, count, must = entity["column"], entity["count"], entity["must"]
    fact = next(c for c in columns if c["name"] == name)
    tied = bool(target) and is_fixed_per_entity(work, name, target)
    # 처음 보는 대상을 예측하려면 대상 수가 행 수의 노릇을 한다
    few = _lacks_entities(work, columns, target, name, count, MIN_ROWS, MIN_PER_CLASS)
    # 대상별로 나눠 평가하는 것조차 할 수 없으면, '처음 보는 대상'이라 답할 때 멈추게 된다
    stops = few and _lacks_entities(work, columns, target, name, count, MIN_GROUPS, 2)
    answer = r.ask_question(
        f"entity:{name}",
        f"'{name}' 은(는) 무엇인가요?" if entity["named"] or fact["kind"] != "number"
        else f"'{name}' 값이 같은 행은 같은 대상의 기록인가요?",
        "같은 사람·설비의 기록이 여러 행이면, 그 대상을 외워서 맞힌 점수가 실력처럼 보입니다.",
        [
            ("group", "소속이나 분류입니다 (지점·지역·제품군 등)"),
            ("new", "기록이 반복되는 대상이고, 처음 보는 대상을 예측합니다"),
            ("same", "기록이 반복되는 대상이고, 이미 아는 대상의 다른 기록을 예측합니다"),
            ("none", "대상도 소속도 아닌 보통 값입니다 (금액·측정값처럼 우연히 같은 값)"),
            (UNKNOWN, "모름"),
        ],
        blocking=must, default=None if must else "group",
        unknown_ok=None if entity["firm"] else "소속이나 분류로 보고 진행합니다.",
        # 대상마다 나눠 평가하면 적어도 점수가 부풀지는 않는다. 단 그 답이 분석을 멈추게 하면 안전한 답이 아니다
        safe="new" if entity["firm"] and not stops else None,
        hard_to_know=entity["firm"] and stops,  # 답에 자격이 달렸다
        # 고르는 답에 따라 분석을 멈추게 된다 — 반복 대상인지는 AI 혼자 닫지 않는다
        for_person=_FEW_CASES if entity["named"] and tied and few else _STOPS if stops and must else "",
        assumed=f"'{name}' 은(는) 소속이나 분류로 보았습니다.",
        group="entity", column=get_display_name(name), reason=f"{count:,}가지 값이 {len(work):,}행에 반복됩니다.",
    )  # fmt: skip
    # 소속·분류로 보고 진행하면 되풀이되는 것은 문제가 아니다(가구 안의 사람 번호 1 · 2 · 3)
    r.add_finding(
        2, "entity", "caution" if must and answer == UNKNOWN else "info",
        f"같은 '{name}' 값이 여러 행에 반복됩니다({count:,}가지, 전체 {len(work):,}행).", columns=[name],
    )  # fmt: skip
    if tied:
        r.add_finding(
            7, "target_per_entity", "strong",
            f"'{target}' 값이 '{name}' 마다 하나로 "
            "정해져 있습니다. 실제 사례 수는 행 수보다 적습니다.", columns=[name],
        )  # fmt: skip
    # r.answers 에는 AI 가 정한 답도 들어 있다 — AI 가 고른 답인지는 r.decided 로 본다
    forced = answer == "same" and f"entity:{name}" in r.decided and _is_mostly_once(work, name)
    # 대부분 한 번만 나오는 대상은 '이미 아는 대상'으로 배울 수 없다 — AI 의 답이 모순이라 안전한 쪽으로 둔다
    if forced:
        answer = "new"
        r.add_finding(
            2, "entity_once", "info",
            f"'{name}' 값의 절반 넘게가 한 번만 나와, 이미 아는 대상의 다른 기록을 예측할 수 없습니다. "
            "처음 보는 대상을 예측하는 것으로 보고 번호를 입력에서 뺍니다.", columns=[name],
        )  # fmt: skip
    elif answer == "same" and _is_mostly_once(work, name):
        r.add_finding(
            2, "entity_once", "caution",
            f"'{name}' 값의 절반 넘게가 한 번만 나옵니다. 이미 아는 대상의 다른 기록을 예측하기에는 기록이 모자랍니다.",
            columns=[name],
        )  # fmt: skip
    if answer in ("new", "same"):
        plan["group_column"], plan["group_purpose"] = name, answer
        # 지금 학습 단계는 행을 무작위로 나눈다 — 같은 대상이 학습·평가 양쪽에 섞여 점수가 부풀 수 있다는 것을
        # 지키지 못하는 약속으로 감추지 않고 그대로 적는다
        r.add_finding(
            2, "group_split", "caution",
            f"같은 '{name}' 의 기록이 여러 행입니다({count:,}가지, 전체 {len(work):,}행). "
            "학습 단계가 대상별로 나눠 평가하지 않으므로, 같은 대상이 "
            "학습·평가 양쪽에 섞여 점수가 실제보다 좋게 나올 수 있습니다.", columns=[name],
        )  # fmt: skip
    if answer == "new":  # 처음 보는 대상의 번호는 배운 적 없는 값이다 — 입력으로 쓰지 않는다
        plan["exclude"] = sorted({*(plan.get("exclude") or []), name})
    elif (
        answer in ("group", "none") and plan.get("group_column") == name
    ):  # 시간 기록의 대상으로 보았지만 아니라고 답했다
        plan["group_column"] = plan["group_purpose"] = None
    _note_few_entities(answer, forced, stops, name, count, r, few)


def _note_few_entities(
    answer: Any, forced: Any, stops: Any, name: str, count: Any, r: DiagnosisReport, few: bool
) -> None:
    """서로 다른 대상이 너무 적으면 멈추거나 점수가 흔들린다고 알린다."""
    if answer == "new" and not forced and stops:
        text = f"서로 다른 '{name}' 이(가) {count:,}개라, 처음 보는 대상으로 나눠 평가할 수 없습니다."
        r.stop_analysis(text)
        r.add_finding(
            2,
            "entity_few",
            "hold",
            text,
            f"대상을 {MIN_ROWS}개 이상, 종류마다 {MIN_PER_CLASS}개 이상 모아 주세요.",
            [name],
        )
    elif answer == "new" and not forced and few:  # 나눠 평가할 수는 있다 — 멈추지 않고 점수가 흔들린다고 알린다
        r.add_finding(
            2,
            "entity_few",
            "caution",
            f"서로 다른 '{name}' 이(가) {count:,}개뿐입니다. 처음 보는 대상으로 나눠 평가하면 점수가 크게 흔들릴 수 "
            "있습니다.",
            f"대상을 {MIN_ROWS}개 이상, 종류마다 {MIN_PER_CLASS}개 이상 모으면 점수를 더 믿을 수 있습니다.",
            [name],
        )


ONCE_SHARE = 0.5  # 대상의 이만큼이 한 번만 나오면, 같은 대상의 다른 기록으로 배울 것이 거의 없다


def _is_mostly_once(work: pd.DataFrame, name: str) -> bool:
    counts = work[name].value_counts()
    return bool(len(counts)) and float((counts == 1).mean()) >= ONCE_SHARE


MIN_GROUPS = 5  # 대상별로 나눠 평가하려면(묶음 교차검증) 적어도 나눌 조각 수만큼 대상이 있어야 한다


def _lacks_entities(
    work: pd.DataFrame,
    columns: list[ColumnFact],
    target: str | None,
    name: str,
    count: int,
    fewest: int,
    each: int,
) -> bool:
    """대상이 fewest 보다 적거나, 대상이 each 이상인 종류가 둘이 안 되는지."""
    if count < fewest:
        return True
    role = next((c["role"] for c in columns if c["name"] == target), None)
    if role != "input" or get_target_type(work[target]) != "classification":
        return False
    return int((work.groupby(target)[name].nunique() >= each).sum()) < 2


def _ask_grid(
    r: DiagnosisReport, work: pd.DataFrame, columns: list[ColumnFact], target: str | None, entities: set[str],
    firm: set[str],
) -> None:  # fmt: skip
    """집계표인지 묻는다. 한 줄이 무엇을 모은 값인지는 표를 만든 사람만 안다 — AI 가 대신 닫지 않는다.

    firm: 기록이 되풀이되는 것이 분명한 대상(사람·설비) — 대상마다 같은 횟수로 잰 실제 기록이다.
    """
    grid = row_checks.find_grid(work, columns, target) or ()
    if entities & set(grid):
        grid = ()
    cross = () if grid else row_checks.find_full_cross(work) or ()
    if (firm if len(cross) > 2 else entities) & set(cross):
        cross = ()
    grid = grid or cross
    kind = "집계표나 정해 둔 기준표" if cross else "집계표"
    shares = row_checks.find_shares(work, columns)
    if not grid and not (shares and shares["counted"]):  # 성분비처럼 더해서 100 인 실제 기록도 있다
        return
    # 가로 x 세로 좌표는 모은 값이 아니라 자리마다 잰 값일 때가 많다
    places = not shares and len(grid) == 2 and all(is_number(work[c]) for c in grid)
    seen = ["항목들의 조합이 한 번씩만 나옵니다."] if grid else []
    if cross:
        seen = [
            f"{join_names(cross)} 의 조합이 한 줄씩만 있고 거의 다 차 있습니다. 저절로 쌓인 기록에서는 드문 모양이고, "
            "조합마다 건수를 센 표나 미리 정해 둔 기준표(요금표 등)에 흔합니다."
        ]
    if shares:
        seen.append(f"{join_names(shares['columns'])} 을(를) 더하면 줄마다 {shares['total']} 입니다 — 여러 건을 모은 "
                    "비율일 때가 많습니다.")  # fmt: skip
    answer = r.ask_question(
        "grid", f"{' x '.join(grid)} 로 정리한 {kind}인가요?" if grid else "여러 건을 모은 집계표인가요?",
        f"{' '.join(seen)} 합계·평균·비율을 모은 표라면 개별 건의 예측에는 쓸 수 없습니다.",
        [
            ("summary", f"네, 여러 건을 모은 {kind}입니다 — 한 건씩의 예측에는 쓸 수 없습니다"),
            ("unit", "집계한 값이지만, 집계 단위 그대로 예측합니다 (예: 지역·제품마다의 매출)"),
            ("records", "집계표가 아니라 실제 기록입니다"),
            (UNKNOWN, "모름"),
        ],
        blocking=not places, default="records" if places else None,
        for_person="" if places else "한 줄이 무엇을 모은 값인지는 표를 만든 사람이 압니다.",
    )  # fmt: skip
    if answer == "summary":
        r.stop_analysis(f"여러 건을 모은 {kind}입니다. 모으기 전의 원자료 — 한 줄이 한 건인 표 — 를 올려 주세요.")
    if not grid:
        r.add_finding(
            2, "grid", "caution" if answer != "records" else "info", " ".join(seen), columns=shares["columns"]
        )
        return
    r.add_finding(
        2,
        "grid",
        "caution" if answer != "records" else "info",
        seen[0] if cross else f"{join_names(grid)} 의 조합이 한 번씩만 나옵니다.",
        columns=grid,
    )


def is_fixed_per_entity(work: pd.DataFrame, name: str, target: str) -> bool:
    """정답이 대상마다 하나로 정해져 있는지."""
    return bool((work.groupby(name)[target].nunique() <= 1).mean() >= 0.99)


def ask_row_date(r: DiagnosisReport, basis: dict[str, Any], plan: Plan) -> dict[str, Any]:
    """행의 때를 적은 날짜가 둘 이상일 수 있으면 짐작을 보이고 확인받는다. 확정한 결론을 돌려준다.

    설치일과 점검일처럼, 한 번 정해진 날짜인지 그 일을 적은 때인지는 값만으로 가릴 수 없다. 잘못 고르면 시간 순서와
    관찰 기간 판단이 조용히 어긋난다.
    """
    now = basis["doubt"][0] if basis.get("sorted") else None
    for name in basis.get("answered") or []:  # 앞서 답한 열 — 다른 열로 넘어가도 답을 잃지 않는다
        if name != now:
            _ask_sorted(r, name, basis, plan)
    if now:
        return _ask_sorted(r, now, basis, plan)
    options = basis.get("doubt") or []
    before = r.answers.get("row_date")
    if len(options) < 2 and before in (basis.get("dates") or []):  # 의심이 풀려도 사람이 고른 날짜는 그대로 쓴다
        options = list(dict.fromkeys([basis["column"], before, *basis["dates"]]))
    if len(options) < 2:
        return basis
    guess = options[0]
    answer = r.ask_question(
        "row_date", f"이 표의 한 행은 {join_names([guess])} 에 일어난 일로 보입니다. 맞습니까?",
        f"날짜 열이 여럿인데 {join_names(options[1:])} 도 행의 때일 수 있어, 값만으로는 가리지 못했습니다. "
        "고른 날짜로 시간 순서를 봅니다.",
        [(guess, f"맞습니다 — {join_names([guess])}"), *((d, f"아닙니다 — {join_names([d])}") for d in options[1:6]),
         (UNKNOWN, "모름")],
        blocking=True, unknown_ok=f"행의 때를 {join_names([guess])} 로 보고 진행합니다.",
        for_person="어느 날짜가 행의 때인지는 표를 만든 사람이 압니다.",
    )  # fmt: skip
    if answer not in options:
        return basis
    plan["time_column"] = answer
    return {**basis, "column": answer, "by": "person", "why": f"행의 때: {join_names([answer])} (사람이 확인)"}


def _ask_sorted(r: DiagnosisReport, name: str, basis: dict[str, Any], plan: Plan) -> dict[str, Any]:
    """행을 따라 오르는 숫자가 시간 순서인지, 번호순으로 정렬했을 뿐인지."""
    answer = r.ask_question(
        f"row_date:{name}", f"{join_names([name])} 은(는) 시간 순서를 적은 값인가요?",
        "행이 이 숫자가 커지는 순서로 적혀 있습니다. 시간 순서(회차·주차)일 수도, 번호순으로 정렬한 것(지역 번호)일 "
        "수도 있어 값만으로는 가리지 못했습니다.",
        [("time", "네, 시간이 흐르는 순서입니다"), ("sorted", "아니요, 번호나 종류 순으로 정렬한 것입니다"),
         (UNKNOWN, "모름")],
        blocking=True, unknown_ok="시간 순서로 보지 않고 진행합니다.",
        for_person="숫자가 무엇을 뜻하는지는 표를 만든 사람이 압니다.",
    )  # fmt: skip
    if answer == "time":
        plan["time_column"] = name
        return {"column": name, "by": "person", "why": f"행의 때: {join_names([name])} (사람이 확인)"}
    if answer == "sorted":
        return {"column": None, "by": "person", "why": f"{join_names([name])} 은(는) 시간 순서가 아님 (사람이 확인)"}
    return basis


def _ask_time(
    r: DiagnosisReport, work: pd.DataFrame, columns: list[ColumnFact], target: str | None, plan: Plan
) -> list[str] | None:
    """시간 순서로 이어진 기록인지 묻는다. 기록이면 대상 열들(하나뿐인 흐름이면 빈 목록), 아니면 None."""
    found = time_checks.find_time_rows(work, columns, target)
    if not found:
        return None
    times, owner = found["time"], found["owner"]
    what = f"{join_names(owner)} 마다 {join_names(times)} 순서로" if owner else f"{join_names(times)} 순서로"
    r.add_finding(
        2, "time_order", "caution",
        f"{what} 이어진 기록입니다. 무작위로 나눠 평가하면 앞뒤 시점을 보고 맞혀 점수가 부풀 수 있습니다.",
        columns=[*owner, *times],
    )  # fmt: skip
    if found["twice"]:
        _note_twice(r, [*owner, *times], found["twice"])
    if found["gaps"]:
        r.add_finding(2, "time_gaps", "info", f"{join_names(times)} 에 빠진 시점이 있습니다.", columns=times)
    plan["time_column"] = times[0]
    if owner:
        plan["group_column"], plan["group_purpose"] = owner[0], "same"
        if target and is_fixed_per_entity(work, owner[0], target):
            return owner  # 정답이 대상마다 하나라 앞날을 묻는 문제가 아니다 — 대상을 어떻게 쓰는지만 묻는다
    others = [c["name"] for c in columns if c["role"] == "input" and c["name"] not in (*times, *owner, target)]
    beside = f"({join_names(others[:2])} 등)" if others else ""
    answer = r.ask_question(
        "row_time",
        f"'{target}' 을(를) 앞선 줄들의 값으로 맞히려고 하나요?" if target else "앞선 줄들의 값으로 맞히려고 하나요?",
        f"한 줄이 {what} 적은 한 시점입니다.",
        [("same_time", f"아니요, 같은 줄에 적힌 다른 값{beside}으로 맞힙니다"),
         ("future", "네, 다른 열은 쓰지 않고 앞선 줄의 값만 이어서 맞힙니다 (아직 할 수 없어 여기서 멈춥니다)"),
         (UNKNOWN, "모름")],
        blocking=True, unknown_ok="각 행에 적힌 정답을 그 행의 다른 값으로 맞히는 것으로 보고 진행합니다.",
    )  # fmt: skip
    if answer == "future":
        r.stop_analysis(
            "앞날의 값을 이어서 만드는 시계열 예측은 아직 할 수 없습니다. '다음 달 값'처럼 맞힐 값을 각 행에 "
            "열로 적어 다시 올리면 분석할 수 있습니다.",
            beyond=True,
        )
    return owner
