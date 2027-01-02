"""예측할 열을 정하고, 그 열로 배울 수 있는지 알린다."""

from __future__ import annotations

from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.analysis_type_checks import ask_survival
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import find_unknown_target
from pipelines.tabular_ml.diagnosis.column_checks import is_date
from pipelines.tabular_ml.diagnosis.column_names import get_display_name, get_person_meaning
from pipelines.tabular_ml.diagnosis.column_periods import Period, compare_periods, read_period
from pipelines.tabular_ml.diagnosis.diagnosis_format import ColumnFact, Plan
from pipelines.tabular_ml.diagnosis.diagnosis_report import (
    NOTHING,
    SHOWN,
    TARGET,
    UNKNOWN,
    DiagnosisReport,
    join_names,
)
from pipelines.tabular_ml.diagnosis.leak_questions import ask_leaks
from pipelines.tabular_ml.diagnosis.row_unit_questions import is_fixed_per_entity, note_drift
from pipelines.tabular_ml.diagnosis.target_checks import (
    MIN_PER_CLASS,
    NOTABLE,
    UNDATED,
    explain_target_problem,
    get_target_type,
    guess_target,
    is_maybe_outcome,
)
from pipelines.tabular_ml.diagnosis.target_meaning import (
    apply_target_rule,
    ask_target_meaning,
    can_mean_absence,
    note_target_shape,
)
from pipelines.tabular_ml.diagnosis.time_checks import is_running_along_rows

NO_TARGET = "__none__"  # '맞힐 열이 없습니다' 라는 답


def list_target_candidates(work: pd.DataFrame, columns: list[ColumnFact], pii: dict[str, str]) -> list[str]:
    """예측할 값으로 쓸 수 있는 열."""
    good = [
        c["name"] for c in columns
        if c["role"] == "input" and c["name"] not in pii and explain_target_problem(work[c["name"]]) is None
    ]  # fmt: skip
    # 값이 한 가지뿐이거나 날짜여도, 빈칸이 '아니오'라는 뜻이면 적혀 있는지를 맞힐 수 있다
    good += [
        c["name"] for c in columns
        if c["name"] not in good and c["name"] not in pii and c["role"] in ("input", "constant", "date")
        and can_mean_absence(work[c["name"]])
    ]  # fmt: skip
    return good


def _explain_why_not(work: pd.DataFrame, fact: ColumnFact) -> str:
    """이 열을 예측할 값으로 쓸 수 없는 이유."""
    if fact["role"] == "id":
        return "행마다 다른 번호라 맞힐 규칙이 없습니다."
    problem = explain_target_problem(work[fact["name"]])
    return problem or "개인정보이거나 분석에서 빼기로 한 열입니다."


def ask_target(
    r: DiagnosisReport,
    work: pd.DataFrame,
    columns: list[ColumnFact],
    usable: list[str],
    wanted: str | None,
    *,
    later: bool = False,
) -> str | None:
    """예측할 열을 정한다. 못 정하거나 쓸 수 없는 열이면 꼭 답해야 하는 질문으로 남긴다.

    later: 맞힐 열을 뒤 단계에서 고른다 — 아직 고르지 않은 것을 '맞힐 열이 없다'로 보지 않는다.
    """
    names = {c["name"] for c in columns}
    none = wanted == NO_TARGET
    picked = None if none else wanted if wanted in names else guess_target(columns, usable)
    by_blank = {c["name"] for c in columns if c["role"] in ("constant", "date") or c.get("n_unique") == 1}
    options = [
        (c, f"{get_display_name(c)} (적혀 있는지 맞히기)" if c in by_blank else get_display_name(c)) for c in usable
    ]
    options.append((NO_TARGET, "맞힐 열이 없습니다 (비슷한 것끼리 묶기·이상한 것 찾기)"))
    if picked and picked not in usable:
        options.insert(0, (picked, f"{get_display_name(picked)} (지금은 쓸 수 없음)"))
    if usable:
        r.answers["target"] = r.answers.get("target") if r.answers.get("target") in {*names, NO_TARGET} else None
        good = (picked in usable or none) and not r.is_handed_over("target")
        r.ask_question(
            "target", "무엇을 예측할까요?",
            "이 열의 값을 나머지 열로 맞히는 것이 분석의 목표가 됩니다."
            if good else "예측할 열을 확실히 정하지 못했습니다. 직접 골라 주세요." if not picked or picked in usable
            else f"'{picked}' 은(는) 예측할 값으로 쓸 수 없습니다: "
            f"{_explain_why_not(work, next(c for c in columns if c['name'] == picked))} 다른 열을 골라 주세요.",
            options, blocking=not good, default=picked if picked in usable else None, kind="target",
        )  # fmt: skip
        if not good:
            r.questions[-1]["answer"] = None  # 쓸 수 없는 열을 고른 답은 답으로 치지 않고 다시 묻는다
            if "무엇을 예측할까요?" not in r.holds:
                r.holds.append("무엇을 예측할까요?")
    if none and not later:
        r.stop_analysis(
            "맞힐 열이 없는 분석(비슷한 것끼리 묶기·이상한 것 찾기)은 아직 할 수 없습니다. "
            "맞힐 값이 든 열을 고르거나, 정답을 적은 열을 넣어 다시 올려 주세요.",
            beyond=True,
        )
    return picked


def convert_settled_target(work: pd.DataFrame, table: pd.DataFrame, target: str, plan: Plan) -> pd.Series:
    """정한 뜻대로 바꾼 정답."""
    unknown = find_unknown_target(table, plan, target)
    y = apply_target_rule(work[target], plan.get("target_rule"))
    return y if unknown is None else y.mask(unknown)


def settle_meaning(
    r: DiagnosisReport, work: pd.DataFrame, table: pd.DataFrame, columns: list[ColumnFact], chosen: str, plan: Plan
) -> tuple[pd.Series, str]:
    """정답의 뜻을 확인한다. (뜻대로 바꾼 정답, classification | regression). table: 날짜로 읽기 전의 원래 값."""
    # 9 는 무응답, -5 는 잘못 적은 값이라고 이미 정했다 — 그 칸은 빈칸의 뜻이 무엇이든 모르는 값이다
    unknown = find_unknown_target(table, plan, chosen)
    coded = chosen in (plan.get("missing_codes") or {}) or chosen in (plan.get("valid_range") or {})
    y = work[chosen] if unknown is None else work[chosen].mask(unknown)
    rule, kind = ask_target_meaning(r, y, chosen, get_target_type(y), unknown=unknown, known_blank=coded)
    plan["target_rule"] = rule
    y = convert_settled_target(work, table, chosen, plan)
    ask_survival(r, work.assign(**{chosen: y}) if rule else work, columns, chosen)
    return y, kind


def check_chosen_target(
    r: DiagnosisReport,
    work: pd.DataFrame,
    columns: list[ColumnFact],
    target: str,
    kind: str,
    inputs: list[str],
    plan: Plan,
    memo: dict[Any, dict[str, Any]] | None,
    late: dict[str, str],
    ask_when: bool = False,
    guesses: dict[str, str] | None = None,
    computed: list[dict[str, Any]] | None = None,
    former: list[str] | None = None,
    undated: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """⑦ 타깃 점검과 누수 질문. (답을 반영한 입력 열, 결과).

    ask_when: AI 조사까지 끝났다 — 나머지 열도 미리 아는 값인지 꼭 정하고 넘어간다. guesses: AI 가 짐작한 열의 뜻.
    former: 앞서 맞힐 열이었다가 바뀐 열 — 새 맞힐 열과 함께 정해지는 결과일 수 있어 꼭 묻는다.
    """
    ids = [c["name"] for c in columns if c["role"] == "id" and c["name"] != target]
    periods = compare_periods(target, work.columns)
    relative = (read_period(target) or Period("")).kind != "absolute"
    by_fact = [c for c, when in periods.items() if c in inputs and (when == "after" or when == "same" and relative)]
    firm = {c: f"이름에 적힌 때가 맞힐 값 '{target}' 과(와) 같거나 그 뒤입니다." for c in by_fact}
    # 앞서 맞힐 값으로 보았던 열은 꼭 따로 짚어 묻는다 — 다만 사실이 아니라 짐작이라 AI 가 두 번 같게 답하면 따른다
    for c in former or []:
        if c in inputs:
            firm.setdefault(c, f"앞서 맞힐 값으로 보았던 열입니다. '{target}' 과(와) 함께 정해지는 결과일 수 있습니다.")
    kept, drop, out, hints, asked = ask_leaks(
        r, work, target, inputs, ids, kind, memo, late, all_at_once=ask_when, made=computed, firm=firm
    )
    # 이름의 해가 맞힐 값과 같은 열(인구_2010 · 범죄_2010)은 따로따로 묻지 않고, 아래 한 질문에 의심 열로 묶는다
    together = [c for c, when in periods.items() if when == "same" and not relative and c in inputs and c not in asked]
    hints.update({c: f"이름에 적힌 때가 맞힐 값 '{target}' 과(와) 같습니다." for c in together if c not in hints})
    joined = [c for c in (undated or {}) if c in inputs and c not in asked]
    for c in joined:  # 값으로 짚은 까닭이 있으면 지우지 않고 덧붙인다
        text = f"{UNDATED} '{(undated or {})[c]}' 표에서 붙인 열이라 언제 적힌 값인지 알 수 없습니다."
        hints[c] = f"{hints[c]} / {text}" if hints.get(c) else text
    out.pop("rare_all", None)
    out["doubts"] = {c: hints[c] for c in inputs if c in hints}
    out["periods"], out["firm"] = periods, sorted(by_fact)
    if inputs:
        rest = [c for c in inputs if c not in asked]  # 따로 물은 열은 또 묻지 않는다
        must = ask_when or bool(together) or bool(joined)
        _ask_when_known(r, rest, out, hints, guesses or {}, must=must, more=len(rest) < len(inputs))
    plan["exclude"] = [*plan["exclude"], *sorted(drop)]
    if drop:
        r.add_finding(
            7, "excluded", "info", f"예측 시점에 알 수 없어 뺀 열: {join_names(sorted(drop))}", columns=sorted(drop)
        )
    if inputs and not kept:
        r.add_finding(8, "no_inputs", "reject", "뺄 열을 빼고 나니 예측에 쓸 열이 없습니다.")

    if out["problem"]:
        r.add_finding(7, "target_bad", "strong", f"'{target}': {out['problem']}", columns=[target])
        if any(q["phase"] == TARGET and q["blocking"] and q["answer"] is None for q in r.questions):
            return kept, out  # 정답의 뜻을 아직 묻는 중이다
        r.stop_analysis(f"'{target}' 은(는) 예측할 수 없습니다. {out['problem']}")
        return kept, out
    note_target_shape(r, work[target], target, kind)
    _note_amounts(r, target, kind, out)
    others = [c for c in kept if c != target and is_maybe_outcome(c, work[c])]
    if others and is_maybe_outcome(target, work[target]):
        r.add_finding(
            7,
            "other_outcomes",
            "info",
            f"'{target}' 말고 결과일 수 있는 열이 더 있습니다: {join_names(others)}. 한 번에 하나씩 맞힙니다.",
            "맞힐 값과 함께 정해지는 값이면 빼고 보아야 합니다.",
            others,
        )
    _note_order(r, work, target, plan, out["order"])
    _note_signal(r, target, out)
    if plan.get("group_column") or out["order"]["ordered"]:
        r.assumptions.append(
            "학습·평가 단계는 아직 행을 무작위로 나눕니다. 대상이나 "
            "시간이 이어지는 자료라 점수가 실제보다 높게 나올 수 있습니다."
        )
    return kept, out


def _ask_when_known(
    r: DiagnosisReport,
    inputs: list[str],
    out: dict[str, Any],
    hints: dict[str, str],
    guesses: dict[str, str],
    *,
    must: bool,
    more: bool,
) -> None:
    """예측하는 시점에 아직 모르는 열을 고르게 한다. 언제 적히는 값인지는 숫자만 보아서는 알 수 없다."""
    # 정답을 잘 맞히는 열일수록 놓쳤을 때 손해가 크다 — 사람이 먼저 보게 맨 위에 둔다
    power = {c: float(s) for c, s in (out.get("scores") or {}).items() if c in inputs and s >= NOTABLE}
    # AI 의 판단이 엇갈렸거나 훑어보다 표시한 열도 의심이다 — 접힌 목록 속에 묻히지 않게 앞에 둔다
    looked = r.decided.get("future_cols") or {}
    torn = {*(looked.get("seen") or []), *(c for c, v in (looked.get("scan") or {}).items() if v[0] != "before")}
    advised = set(looked.get("late") or [])
    # 식의 한 부분이라 AI 가 빼자고 했지만 따르지 않은 열도 사람이 다시 볼 수 있게 앞에 둔다
    back = {c: r.decided[f"leak:{c}"] for c in inputs if f"leak:{c}" in r.decided}
    torn |= {c for c, d in back.items() if d.get("value") is None}
    parts = [c for c, d in back.items() if d.get("part") and d.get("value") is None]
    advised |= set(parts)
    listed = sorted(inputs, key=lambda c: (c not in hints, c not in torn, -power.get(c, 0.0)))

    def write_label(c: str) -> str:
        guess = "" if get_person_meaning(c) or not guesses.get(c) else f" — AI 짐작: {guesses[c][:40]}"
        score = f" (맞힌 정도 {power[c]:.0%})" if c in power else ""
        doubt = (
            "의심됨"
            if c in hints
            else "AI 는 나중 값으로 봄"
            if c in advised
            else "AI 판단 엇갈림"
            if c in torn
            else ""
        )
        return f"{get_display_name(c)}{guess}{score}{f' · {doubt}' if doubt else ''}"

    why = "결과가 나온 뒤에야 적히는 열(해지 사유, 걸린 시간, 처리 결과 등)을 고르면 분석에서 뺍니다."
    if power:
        why += " 정답을 잘 맞히는 열부터 보여 드립니다."
    if hints:
        why += " 의심한 이유: " + " / ".join(f"'{c}' {hints[c]}" for c in list(hints)[:4])
    if parts:
        why += (
            f" {join_names([get_display_name(c) for c in parts])} 은(는) AI 가 나중에 아는 값으로 보았지만, "
            "쓸 수 있는 열일 수도 있어 빼지 않았습니다. 결과가 나온 뒤에 적는 값이면 골라 주세요."
        )
    if out.get("too_good"):
        why += " 지금 열들을 합치면 답을 거의 완벽하게 맞혀, 나중에 적는 열이 섞였을 수 있습니다."
    none = f"없습니다 — {'아래 열은 ' if more else ''}모두 예측하기 전에 이미 압니다"
    r.ask_question(
        "future_cols", f"예측하는 시점에는 아직 모르는 열이 {'더 ' if more else ''}있나요?", why,
        [(NOTHING, none), *((c, write_label(c)) for c in listed)],
        blocking=must, default=None if must else [], kind="multi", by_target=True,
        assumed="따로 고르지 않은 열은 모두 예측하는 시점에 알 수 있는 값으로 보았습니다.",
    )  # fmt: skip
    r.questions[-1].update(suspects=sum(c in hints or c in torn for c in listed), shown=r.answers.get(SHOWN))


def _note_amounts(r: DiagnosisReport, target: str, kind: str, out: dict[str, Any]) -> None:
    """정답이 빈 행과, 가장 적은 종류의 건수."""
    if out["missing"]:
        r.add_finding(
            7, "target_missing", "info", f"'{target}' 값이 빈 {out['missing']:,}행은 학습에서 뺍니다.", columns=[target]
        )
    if kind != "classification":
        return
    smallest = out["smallest_class"]
    if smallest < 50:
        r.add_finding(
            7, "small_class", "strong", f"가장 적은 종류가 {smallest}건뿐이라 그 종류의 점수는 믿기 어렵습니다."
        )
    elif smallest < 100:
        r.add_finding(
            7, "small_class", "caution", f"가장 적은 종류가 {smallest}건이라 그 종류의 점수가 흔들릴 수 있습니다."
        )


def _note_order(r: DiagnosisReport, work: pd.DataFrame, target: str, plan: Plan, order: dict[str, Any]) -> None:
    """정답이 행이나 날짜 순서를 따라 이어지는지, 몇 덩어리로만 나타나는지."""
    if order["ordered"] and not plan.get("time_column"):
        line = [order["by"]] if order["by"] else [c for c in work if c != target and is_running_along_rows(work[c])][:2]
        by = f"{join_names(line)} 순서" if line else "행 순서"
        r.add_finding(
            7, "time_order", "caution",
            f"'{target}' 값이 {by}를 따라 이어집니다. 무작위로 나눠 평가하면 점수가 부풀 수 있습니다.", columns=line,
        )  # fmt: skip
        others = [c for c in work if c not in (target, order["by"]) and is_date(work[c])]
        if not any(work[c].notna().mean() >= 0.5 for c in others):  # 날짜가 여럿이면 행의 때는 S9 가 정한다
            plan["time_column"] = order["by"]
    if order["sorted_by_target"]:
        r.add_finding(7, "sorted", "info", f"행이 '{target}' 값 순서로 정렬돼 있습니다.")
    group = plan.get("group_column")
    if order["few_runs"] is None or group and is_fixed_per_entity(work, group, target):  # 대상 질문이 같은 것을 묻는다
        return
    answer = r.ask_question(
        "independent", f"이어진 '{target}' 구간은 각각 별개의 사건인가요?",
        f"같은 값이 한 덩어리로 길게 이어지고, 적은 쪽은 {order['few_runs']}덩어리뿐입니다. "
        f"한 덩어리가 사건 하나라면 배울 사례가 {order['few_runs']}건인 셈입니다.",
        [("rows", "행마다 별개의 사건입니다"), ("runs", "한 덩어리가 사건 하나입니다"), (UNKNOWN, "모름")],
        blocking=True, by_target=True, phase=TARGET,
        unknown_ok=None if order["few_runs_sure"] else "행마다 별개의 사건으로 보고 진행합니다.",
        hard_to_know=order["few_runs_sure"],
    )  # fmt: skip
    r.add_finding(7, "few_runs", "strong", f"'{target}' 값이 {order['few_runs']}덩어리로만 나타납니다.")
    if answer == "runs":
        r.stop_analysis(f"사건이 {order['few_runs']}건뿐입니다. 사건을 {MIN_PER_CLASS}건 이상 모아 주세요.")


def _note_signal(r: DiagnosisReport, target: str, out: dict[str, Any]) -> None:
    """지금 열들로 맞힐 수 있는지 — 너무 잘 맞거나, 전혀 안 맞거나, 같은 입력에 정답이 다르거나."""
    if out.get("contradictions", 0) >= 0.05:
        r.add_finding(
            7, "contradiction", "caution", f"입력이 똑같은데 정답이 다른 행이 {out['contradictions']:.0%} 있습니다."
        )
    if out["linked_ids"]:
        r.add_finding(
            7,
            "linked_id",
            "caution",
            f"번호 열로도 답이 어느 정도 맞습니다: {join_names(out['linked_ids'])}. 모은 순서에 답이 섞였을 수 "
            "있습니다.",
        )
    if out.get("too_good"):
        r.add_finding(
            7,
            "too_good",
            "strong",
            f"지금 열들을 합치면 '{target}' 을(를) 거의 완벽하게 맞힙니다({out['together']:.1%}).",
            "원래 쉬운 문제가 아니라면, 결과가 나온 뒤에 적는 열이 섞였는지 확인해 주세요.",
        )
    if out.get("signal_p", 0) > 0.05:
        r.add_finding(7, "no_signal", "strong", f"지금 열들로는 '{target}' 을(를) 찍는 것보다 낫게 맞히지 못했습니다.")


def ask_censoring(
    r: DiagnosisReport, work: pd.DataFrame, columns: list[ColumnFact], target: str | None, plan: Plan
) -> None:
    """최근 행의 결과가 자료를 뽑을 때 아직 정해지지 않았을 수 있으면 알리고, 사람에게 확인받는다(답이 없어도 진행).

    1단계는 행을 빼지 않는다 — ``plan["censoring"]`` 에 날짜와 근거, 사람의 답을 적어 뒤 단계에 넘긴다.
    """
    look = plan.get("censoring") or {}
    if look.get("state") == "unknown" and look.get("waits") and not look.get("ask"):
        r.assumptions.append(look["why"])
    if look.get("state") not in ("issue", "candidate") and not look.get("ask"):
        return
    answer = None
    if (plan.get("intent") or {}).get("when") != "explain":  # 설명이 목적이면 알리기만 한다
        answer = r.ask_question(
            "censoring",
            f"{look['after']} 뒤의 행은 '{get_display_name(target)}' 결과가 아직 정해지지 않았을 수 있나요?",
            look["why"],
            [
                ("yes", "네 — 자료를 뽑을 때 아직 결과를 기다리던 행이 있습니다"),
                ("no", "아니요 — 모두 결과가 정해진 뒤에 뽑았습니다"),
                (UNKNOWN, "모름"),
            ],
            blocking=False,
            default=UNKNOWN,
            by_target=True,
            changes=("yes",),
        )
    look["answer"] = answer if answer in ("yes", "no") else None
    if answer == "no":
        return
    r.add_finding(8, "censoring", "info", look["why"], "그 행을 학습과 평가에서 뺄지 다음 단계에서 정합니다.", [target])
    if answer != "yes":
        r.assumptions.append(f"{look['after']} 뒤의 행은 결과가 정해졌는지 확인하지 못한 채 진행합니다.")
    # 같은 일을 '앞뒤 기간의 모양이 다르다'고 또 말하지 않는다 — 그 행을 빼고도 달라졌을 때만 남긴다
    told = [f for f in r.findings if f["code"] == "drift" and target in f["columns"]]
    if told and look["state"] != "unknown" and work[look["date_column"]].dtype.kind == "M":
        r.findings = [f for f in r.findings if f not in told]
        early = work[~(work[look["date_column"]] > pd.Timestamp(look["after"]))]
        note_drift(r, early, columns, target, plan)
