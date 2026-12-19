"""예측할 열을 정하고, 그 열로 배울 수 있는지 알린다."""

from __future__ import annotations

from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.analysis_type_checks import ask_survival
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import unknown_target
from pipelines.tabular_ml.diagnosis.diagnosis_format import ColumnFact, Plan
from pipelines.tabular_ml.diagnosis.diagnosis_report import TARGET, UNKNOWN, DiagnosisReport, names_of
from pipelines.tabular_ml.diagnosis.leak_questions import ask_leaks
from pipelines.tabular_ml.diagnosis.row_unit_questions import fixed_per
from pipelines.tabular_ml.diagnosis.target_checks import (
    MIN_PER_CLASS,
    NOTABLE,
    guess_target,
    target_problem,
    target_type,
)
from pipelines.tabular_ml.diagnosis.target_meaning import (
    apply_target_rule,
    ask_target_meaning,
    can_mean_absence,
    notice_target,
)
from pipelines.tabular_ml.diagnosis.time_checks import runs_along_rows

NO_TARGET = "__none__"  # '맞힐 열이 없습니다' 라는 답


def target_candidates(work: pd.DataFrame, columns: list[ColumnFact], pii: dict[str, str]) -> list[str]:
    """예측할 값으로 쓸 수 있는 열."""
    good = [
        c["name"] for c in columns
        if c["role"] == "input" and c["name"] not in pii and target_problem(work[c["name"]]) is None
    ]  # fmt: skip
    # 값이 한 가지뿐이거나 날짜여도, 빈칸이 '아니오'라는 뜻이면 적혀 있는지를 맞힐 수 있다
    good += [
        c["name"] for c in columns
        if c["name"] not in good and c["name"] not in pii and c["role"] in ("input", "constant", "date")
        and can_mean_absence(work[c["name"]])
    ]  # fmt: skip
    return good


def _why_not(work: pd.DataFrame, fact: ColumnFact) -> str:
    """이 열을 예측할 값으로 쓸 수 없는 이유."""
    if fact["role"] == "id":
        return "행마다 다른 번호라 맞힐 규칙이 없습니다."
    problem = target_problem(work[fact["name"]])
    return problem or "개인정보이거나 분석에서 빼기로 한 열입니다."


def ask_target(
    r: DiagnosisReport, work: pd.DataFrame, columns: list[ColumnFact], usable: list[str], wanted: str | None
) -> str | None:
    """예측할 열을 정한다. 못 정하거나 쓸 수 없는 열이면 사람에게 묻는다."""
    names = {c["name"] for c in columns}
    none = wanted == NO_TARGET
    picked = None if none else wanted if wanted in names else guess_target(columns, usable)
    by_blank = {c["name"] for c in columns if c["role"] in ("constant", "date")}
    options = [(c, f"{c} (적혀 있는지 맞히기)" if c in by_blank else c) for c in usable]
    options.append((NO_TARGET, "맞힐 열이 없습니다 (비슷한 것끼리 묶기·이상한 것 찾기)"))
    if picked and picked not in usable:
        options.insert(0, (picked, f"{picked} (지금은 쓸 수 없음)"))
    if usable:
        r.answers["target"] = r.answers.get("target") if r.answers.get("target") in {*names, NO_TARGET} else None
        good = picked in usable or none
        r.ask(
            "target", "무엇을 예측할까요?",
            "이 열의 값을 나머지 열로 맞히는 것이 분석의 목표가 됩니다."
            if good else "예측할 열을 확실히 정하지 못했습니다. 직접 골라 주세요." if not picked
            else f"'{picked}' 은(는) 예측할 값으로 쓸 수 없습니다: "
            f"{_why_not(work, next(c for c in columns if c['name'] == picked))} 다른 열을 골라 주세요.",
            options, blocking=not good, default=picked if picked in usable else None, kind="target",
        )  # fmt: skip
        if not good:
            r.questions[-1]["answer"] = None  # 쓸 수 없는 열을 고른 답은 답으로 치지 않고 다시 묻는다
            if "무엇을 예측할까요?" not in r.holds:
                r.holds.append("무엇을 예측할까요?")
    if none:
        r.stop(
            "맞힐 열이 없는 분석(비슷한 것끼리 묶기·이상한 것 찾기)은 아직 할 수 없습니다. "
            "맞힐 값이 든 열을 고르거나, 정답을 적은 열을 넣어 다시 올려 주세요."
        )
    return picked


def settled_target(work: pd.DataFrame, table: pd.DataFrame, target: str, plan: Plan) -> pd.Series:
    """사람이 확인한 뜻대로 바꾼 정답."""
    unknown = unknown_target(table, plan, target)
    y = apply_target_rule(work[target], plan.get("target_rule"))
    return y if unknown is None else y.mask(unknown)


def settle_meaning(
    r: DiagnosisReport, work: pd.DataFrame, table: pd.DataFrame, columns: list[ColumnFact], chosen: str, plan: Plan
) -> tuple[pd.Series, str]:
    """정답의 뜻을 확인한다. (뜻대로 바꾼 정답, classification | regression). table: 날짜로 읽기 전의 원래 값."""
    # 9 는 무응답, -5 는 잘못 적은 값이라고 이미 정했다 — 그 칸은 빈칸의 뜻이 무엇이든 모르는 값이다
    unknown = unknown_target(table, plan, chosen)
    coded = chosen in (plan.get("missing_codes") or {}) or chosen in (plan.get("valid_range") or {})
    y = work[chosen] if unknown is None else work[chosen].mask(unknown)
    rule, kind = ask_target_meaning(r, y, chosen, target_type(y), unknown=unknown, known_blank=coded)
    plan["target_rule"] = rule
    y = settled_target(work, table, chosen, plan)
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
) -> tuple[list[str], dict[str, Any]]:
    """⑦ 타깃 점검과 누수 질문. (답을 반영한 입력 열, 결과)."""
    ids = [c["name"] for c in columns if c["role"] == "id" and c["name"] != target]
    kept, drop, out = ask_leaks(r, work, target, inputs, ids, kind, memo, late)
    out.pop("rare_all", None)
    if inputs:
        # 정답을 잘 맞히는 열일수록 놓쳤을 때 손해가 크다 — 사람이 먼저 보게 맨 위에 둔다
        power = {c: float(s) for c, s in (out.get("scores") or {}).items() if c in inputs and s >= NOTABLE}
        listed = sorted(inputs, key=lambda c: -power.get(c, 0.0))
        r.ask(
            "future_cols", "예측하는 시점에는 아직 모르는 열이 더 있나요?",
            "결과가 나온 뒤에야 적히는 열(해지 사유, 걸린 시간, 처리 결과 등)을 고르면 분석에서 뺍니다."
            + (" 정답을 잘 맞히는 열부터 보여 드립니다." if power else ""),
            [(c, f"{c} (맞힌 정도 {power[c]:.0%})" if c in power else c) for c in listed],
            blocking=False, default=[], kind="multi", by_target=True,
            assumed="따로 고르지 않은 열은 모두 예측하는 시점에 알 수 있는 값으로 보았습니다.",
        )  # fmt: skip
    plan["exclude"] = [*plan["exclude"], *sorted(drop)]
    if drop:
        r.find(7, "excluded", "info", f"예측 시점에 알 수 없어 뺀 열: {names_of(sorted(drop))}", columns=sorted(drop))
    if inputs and not kept:
        r.find(8, "no_inputs", "reject", "뺄 열을 빼고 나니 예측에 쓸 열이 없습니다.")

    if out["problem"]:
        r.find(7, "target_bad", "strong", f"'{target}': {out['problem']}", columns=[target])
        if any(q["phase"] == TARGET and q["blocking"] and q["answer"] is None for q in r.questions):
            return kept, out  # 정답의 뜻을 아직 묻는 중이다
        r.stop(f"'{target}' 은(는) 예측할 수 없습니다. {out['problem']}")
        return kept, out
    notice_target(r, work[target], target, kind)
    _note_amounts(r, target, kind, out)
    _note_order(r, work, target, plan, out["order"])
    _note_signal(r, target, out)
    if plan.get("group_column") or out["order"]["ordered"]:
        r.assumptions.append(
            "학습·평가 단계는 아직 행을 무작위로 나눕니다. 대상이나 "
            "시간이 이어지는 자료라 점수가 실제보다 높게 나올 수 있습니다."
        )
    return kept, out


def _note_amounts(r: DiagnosisReport, target: str, kind: str, out: dict[str, Any]) -> None:
    """정답이 빈 행과, 가장 적은 종류의 건수."""
    if out["missing"]:
        r.find(
            7, "target_missing", "info", f"'{target}' 값이 빈 {out['missing']:,}행은 학습에서 뺍니다.", columns=[target]
        )
    if kind != "classification":
        return
    smallest = out["smallest_class"]
    if smallest < 50:
        r.find(7, "small_class", "strong", f"가장 적은 종류가 {smallest}건뿐이라 그 종류의 점수는 믿기 어렵습니다.")
    elif smallest < 100:
        r.find(7, "small_class", "caution", f"가장 적은 종류가 {smallest}건이라 그 종류의 점수가 흔들릴 수 있습니다.")


def _note_order(r: DiagnosisReport, work: pd.DataFrame, target: str, plan: Plan, order: dict[str, Any]) -> None:
    """정답이 행이나 날짜 순서를 따라 이어지는지, 몇 덩어리로만 나타나는지."""
    if order["ordered"] and not plan.get("time_column"):
        line = [order["by"]] if order["by"] else [c for c in work if c != target and runs_along_rows(work[c])][:2]
        by = f"{names_of(line)} 순서" if line else "행 순서"
        r.find(
            7, "time_order", "caution",
            f"'{target}' 값이 {by}를 따라 이어집니다. 무작위로 나눠 평가하면 점수가 부풀 수 있습니다.", columns=line,
        )  # fmt: skip
        plan["time_column"] = order["by"]
    if order["sorted_by_target"]:
        r.find(7, "sorted", "info", f"행이 '{target}' 값 순서로 정렬돼 있습니다.")
    group = plan.get("group_column")
    if order["few_runs"] is None or group and fixed_per(work, group, target):  # 대상 질문이 같은 것을 묻는다
        return
    answer = r.ask(
        "independent", f"이어진 '{target}' 구간은 각각 별개의 사건인가요?",
        f"같은 값이 한 덩어리로 길게 이어지고, 적은 쪽은 {order['few_runs']}덩어리뿐입니다. "
        f"한 덩어리가 사건 하나라면 배울 사례가 {order['few_runs']}건인 셈입니다.",
        [("rows", "행마다 별개의 사건입니다"), ("runs", "한 덩어리가 사건 하나입니다"), (UNKNOWN, "모름")],
        blocking=order["few_runs_sure"], default=None if order["few_runs_sure"] else "rows",
        by_target=True, phase=TARGET, assumed=f"이어진 '{target}' 구간은 행마다 별개의 사건으로 보았습니다.",
    )  # fmt: skip
    r.find(7, "few_runs", "strong", f"'{target}' 값이 {order['few_runs']}덩어리로만 나타납니다.")
    if answer == "runs":
        r.stop(f"사건이 {order['few_runs']}건뿐입니다. 사건을 {MIN_PER_CLASS}건 이상 모아 주세요.")


def _note_signal(r: DiagnosisReport, target: str, out: dict[str, Any]) -> None:
    """지금 열들로 맞힐 수 있는지 — 너무 잘 맞거나, 전혀 안 맞거나, 같은 입력에 정답이 다르거나."""
    if out.get("contradictions", 0) >= 0.05:
        r.find(7, "contradiction", "caution", f"입력이 똑같은데 정답이 다른 행이 {out['contradictions']:.0%} 있습니다.")
    if out["linked_ids"]:
        r.find(
            7,
            "linked_id",
            "caution",
            f"번호 열로도 답이 어느 정도 맞습니다: {names_of(out['linked_ids'])}. 모은 순서에 답이 섞였을 수 있습니다.",
        )
    if out.get("too_good"):
        r.find(
            7,
            "too_good",
            "strong",
            f"지금 열들을 합치면 '{target}' 을(를) 거의 완벽하게 맞힙니다({out['together']:.1%}).",
            "원래 쉬운 문제가 아니라면, 결과가 나온 뒤에 적는 열이 섞였는지 확인해 주세요.",
        )
    if out.get("signal_p", 0) > 0.05:
        r.find(7, "no_signal", "strong", f"지금 열들로는 '{target}' 을(를) 찍는 것보다 낫게 맞히지 못했습니다.")
