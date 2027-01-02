"""분석할 수 없는 표인지 가리고, 어떤 답이면 살릴 수 있는지 찾는다."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pipelines.tabular_ml.diagnosis.diagnosis_format import Diagnosis
from pipelines.tabular_ml.diagnosis.diagnosis_report import (
    NOTHING,
    UNKNOWN,
    DiagnosisReport,
    join_names,
)
from pipelines.tabular_ml.diagnosis.target_checks import MIN_ROWS
from pipelines.tabular_ml.diagnosis.target_questions import (
    NO_TARGET,
)
from tools.table_combine import base_of, label_of

MANY_OPTIONS = 8  # 거절하기 전에, 질문마다 바꿔 볼 답의 수


MAX_RETRIES = 20  # 거절하기 전에 다시 진단해 보는 횟수의 상한 — 큰 표에서 오래 걸리지 않게


ASK_AT_ONCE = 3  # 그중 살릴 수 있는 질문을 이만큼 찾으면 먼저 묻는다


def reject_if_empty(
    r: DiagnosisReport,
    n: int,
    inputs: list[str],
    usable: list[str],
    wanted: str | None,
    info: dict[str, Any],
    *,
    pairs: bool,
    summary: bool,
) -> None:
    """⑧ 답을 바꿔도 분석할 수 없는 자료."""
    # 행이 적은 까닭이 '요약표'라서면 그 까닭을 말한다. 시점이 열로 펼쳐지고 합계 줄과 제목·여러 줄 머리가 모두 있으면
    # 행이 많아도 요약 보고서다(합계 줄 하나만으로는 거절하지 않는다 — 매장마다 한 줄인 원자료에도 합계가 붙는다)
    crosstab = is_crosstab_report(r, info)
    if pairs:
        r.add_finding(
            8, "pair_matrix", "reject",
            "행과 열이 같은 대상을 가리키는 표입니다(거리표·상관표·연결표처럼 둘씩 짝지은 값). 한 줄이 한 건인 기록이 "
            "아니라서 맞힐 값(타겟)을 둘 수 없습니다.",
            "대상마다 한 줄로 특징을 적은 표나, 짝마다 한 줄로 적은 표(출발·도착·거리·걸린 시간)를 올려 주세요.",
        )  # fmt: skip
    elif summary:
        r.add_finding(
            8, "summary_report", "reject",
            f"줄마다 여러 건을 요약한 통계표입니다(행 {n}개, 평균·최소·최대·표준편차 같은 값뿐이고 숫자도 그 관계를 "
            "지킵니다). 예측은 한 줄이 한 건인 원자료로 배웁니다.",
            "요약하기 전의 원자료 — 한 줄이 사람·거래·기록 한 건인 표 — 를 올려 주세요.",
        )  # fmt: skip
    elif crosstab or (n < MIN_ROWS and _is_summary_table(r, info)):
        r.add_finding(
            8, "summary_report", "reject",
            f"요약·집계 보고서로 보입니다(행 {n}개, 합계 줄이나 제목·여러 줄 머리가 있음"
            + (", 시점마다 한 열" if crosstab else "") + "). 예측은 한 줄이 한 건인 원자료로 배웁니다.",
            "요약하기 전의 원자료 — 한 줄이 사람·거래·기록 한 건인 표 — 를 올려 주세요.",
        )  # fmt: skip
    elif n < MIN_ROWS:
        r.add_finding(
            8, "few_rows", "reject", f"분석할 행이 {n}개뿐입니다(최소 {MIN_ROWS}개).", "행을 더 모아 다시 올려 주세요."
        )
    if not inputs:
        r.add_finding(
            8,
            "no_inputs",
            "reject",
            "예측에 쓸 수 있는 열이 하나도 없습니다(빈 열·한 값뿐인 열·번호 열·개인정보 제외).",
        )
    if not usable and n >= MIN_ROWS and wanted != NO_TARGET:  # 행이 모자라면 그 이유 하나만 말한다
        r.add_finding(
            8,
            "no_target",
            "reject",
            "예측할 값으로 쓸 수 있는 열이 하나도 없습니다.",
            "정답이 든 열을 넣어 다시 올려 주세요.",
        )


def _is_summary_table(r: DiagnosisReport, info: dict[str, Any]) -> bool:
    """합계 줄·이름표 없는 합계·제목 줄이 있는 작은 표 — 원자료가 아니라 요약 보고서다."""
    totals, titled = _find_summary_signs(r, info)
    return totals or (titled and bool({"merged_numbers", "side_by_side"} & {f["code"] for f in r.findings}))


def is_crosstab_report(r: DiagnosisReport, info: dict[str, Any]) -> bool:
    """시점이 열로 펼쳐지고 합계 줄과 제목·여러 줄 머리가 모두 있는 교차표 보고서."""
    return any(f["code"] == "wide_series" for f in r.findings) and all(_find_summary_signs(r, info))


def _find_summary_signs(r: DiagnosisReport, info: dict[str, Any]) -> tuple[bool, bool]:
    """요약 보고서의 두 흔적 — (합계 줄이 있나, 표 위에 제목 줄이나 여러 줄 머리가 있나)."""
    codes = {f["code"] for f in r.findings}
    totals = bool(info.get("total_rows") or info.get("maybe_totals")) or bool({"total_rows", "hidden_totals"} & codes)
    titled = (info.get("header_row") or 1) > 1 or bool(info.get("header_guess") or info.get("two_row_header"))
    return totals, titled


def keep_answerable(r: DiagnosisReport, retry: Callable[[dict[str, Any]], Diagnosis], *, target_set: bool) -> None:
    """답을 바꾸면 분석할 수 있는 표는 거절하지 않고 그 답을 묻는다.

    어느 질문이 상관있는지 짐작하지 않고, 답을 바꿔 실제로 다시 진단해 본다.
    """

    def is_saved_by(answers: dict[str, Any]) -> bool:
        d = retry(answers)
        return d["verdict"]["level"] != "reject" and not d["stopped_by_answer"]

    saving, reasons = _find_saving_questions(r, is_saved_by), list(r.rejects)
    meant = [q for q in r.questions if q["kind"] == "text" and q["answer"] not in (None, UNKNOWN)]
    if not saving and meant and is_saved_by({k: v for k, v in r.answers.items() if k not in {q["id"] for q in meant}}):
        saving = meant  # 사람이 적은 뜻 때문에 막혔다 — 거절하지 않고 뜻을 고칠 수 있게 한다
        reasons = [f"{x} 적어 주신 뜻({join_names(q['id'].partition(':')[2] for q in meant)})이 맞는지 확인해 주세요."
                   for x in reasons]  # fmt: skip
    if not saving:
        return
    for f in r.findings:
        if f["level"] == "reject":
            f["level"] = "strong"
    r.rejects.clear()
    left = [q for q in saving if q["answer"] is None and not (q["id"] == "target" and target_set)]
    for q in left:
        if not q["blocking"]:
            why = f"{q['why']} 이 답에 따라 분석할 수 있는지가 정해집니다. 지금대로면: {reasons[0]}"
            q.update(blocking=True, default=None, why=why, decides=True)
            r.holds.append(q["title"])
    if not left:  # 이미 답한 것뿐이다 — 답을 바꿀 수 있게 멈춘다
        for reason in reasons:
            r.stop_analysis(reason)


def _find_saving_questions(r: DiagnosisReport, saved_by: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
    """답을 바꾸면 거절을 면하는 질문."""
    asked = [q for q in r.questions if q["id"] not in ("sheet", "understanding", "collection") and q["kind"] != "text"]
    saving, tries = [], 0
    for at, q in enumerate(asked):
        others = [[NOTHING]] if q["kind"] == "multi" else [o["value"] for o in q["options"][:MANY_OPTIONS]]
        used = q["answer"] if q["answer"] is not None else q["default"]
        for value in others:
            if value in (used, UNKNOWN, NO_TARGET):
                continue
            if (
                tries == MAX_RETRIES
            ):  # 다 해 보지 못했다 — 거절하지 않고, 남은 것 가운데 꼭 답할 것과 답한 것을 보여 준다
                return saving + [x for x in asked[at:] if x["blocking"] or x["answer"] is not None]
            tries += 1
            if saved_by({**r.answers, q["id"]: value}):
                saving.append(q)
                break
        if len(saving) == ASK_AT_ONCE:
            break
    answered = [q for q in asked if q["answer"] is not None and q["id"] != "target"]
    if not saving and len(answered) > 1 and saved_by(_keep_basic_answers(r.answers)):
        return answered  # 여러 답이 함께 막고 있다
    return saving


def _keep_basic_answers(answers: dict[str, Any]) -> dict[str, Any]:
    """어느 표의 무엇을 맞힐지와 열의 뜻만 남긴 답."""
    return {k: v for k, v in answers.items() if k in ("sheet", "target") or k.startswith("meaning:")}


def offer_other_table(r: DiagnosisReport, info: dict[str, Any]) -> None:
    """고른 표는 분석할 수 없어도 파일에 다른 표가 있으면, 거절하지 않고 다시 고르게 한다."""
    base = base_of(info.get("sheet"))
    others = [t for t in info.get("tables") or [] if t["name"] != base and t["rows"] >= MIN_ROWS]
    question = next((q for q in r.questions if q["id"] == "sheet"), None)
    if not r.rejects or not others or question is None:
        return
    reason = f"'{label_of(info.get('sheet'))}' 표로는 분석할 수 없습니다: {r.rejects[0]}"
    default = question["default"] if question["default"] != base else None
    question.update(answer=None, blocking=True, default=default, why=f"{reason} 다른 표를 골라 주세요.")
    r.questions[:] = [question]
    r.holds[:] = [reason]
    r.rejects.clear()
    r.stops.clear()
    r.beyond = False
