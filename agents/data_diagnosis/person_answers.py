"""사람의 답 다루기 — 앞 차례의 답과 합치고, 예측할 열이 바뀌면 새 열에 맞게 고친다."""

from __future__ import annotations

from typing import Any

from ada.core.state import PipelineState
from pipelines.tabular_ml.diagnosis.diagnosis_report import UNKNOWN


def merge_answers(state: PipelineState, previous: dict[str, Any]) -> tuple[dict[str, Any], str | None, bool]:
    """(지금까지의 답, 사람이 정한 타깃, 타깃이 바뀌었는지)."""
    choice = ((state.gate_responses or {}).get("G1") or {}).get("user_choice")
    given = choice.get("answers") if isinstance(choice, dict) else None
    # 답은 글자이거나 글자 목록이다. 모양이 다른 값은 버린다
    given = {
        str(k): v
        for k, v in (given.items() if isinstance(given, dict) else ())
        if isinstance(v, str) or (isinstance(v, list) and k == "future_cols" and all(isinstance(x, str) for x in v))
    }
    earlier = previous.get("answers") or {}
    if given.get("target") == UNKNOWN:  # '모르겠습니다' — AI 가 조사해서 권한다
        del given["target"]
    answers = {**earlier, **given}
    settled = (previous.get("plan") or {}).get("target")
    names = {c["name"] for c in previous.get("columns") or []}
    if previous.get("passed") and state.target_column != settled and state.target_column in names:
        answers["target"] = state.target_column  # 2단계에서 다른 열을 예측하기로 했다
    first = not previous or bool(previous.get("waiting_table"))
    target = answers.get("target") or (state.target_column if first else None)
    changed = not first and bool(target) and target != settled
    if changed and settled:
        answers = _for_new_target(answers, target, previous)
    return answers, target, changed


def remember_target_answers(report: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """예측할 열에 달린 질문이 무엇이었는지 쌓아 둔다. 조사 전에는 질문 일부만 화면에 보내기 때문이다."""
    now = [q["id"] for q in report["questions"] if q["by_target"]]
    report["by_target"] = sorted({*(previous.get("by_target") or []), *(report.get("by_target") or []), *now})
    return report


def _for_new_target(answers: dict[str, Any], target: str, previous: dict[str, Any]) -> dict[str, Any]:
    """앞 타깃을 두고 한 답은 새 타깃에 쓰지 않고 다시 묻는다. 빼기로 한 열만 계속 뺀다."""
    gone = {*(previous.get("by_target") or []), *(q["id"] for q in previous["questions"] if q.get("by_target"))}
    later = list(answers.get("future_cols") or [])
    later += [k.removeprefix("leak:") for k, v in answers.items() if k.startswith("leak:") and v != "known"]
    later = [c for c in dict.fromkeys(later) if c != target]
    kept = {k: v for k, v in answers.items() if k not in gone and not (k.startswith("agent:") and v == "keep")}
    return {**kept, "future_cols": later} if later else kept


def forget_guess(report: dict[str, Any]) -> None:
    """이름으로 짐작했을 뿐인 예측할 열을 지운다. 그 열을 두고 묻거나 찾은 것도 함께 지운다."""
    gone = {q["title"] for q in report["questions"] if q["by_target"]}
    report["plan"].update(target=None, target_rule=None)
    report.update(target=None, inputs=[], assumptions=[])
    report["questions"] = [q for q in report["questions"] if not q["by_target"]]
    report["findings"] = [f for f in report["findings"] if f["step"] != 7]
    report["verdict"]["reasons"] = [x for x in report["verdict"]["reasons"] if x not in gone]
    report["answers"] = {q["id"]: q["answer"] for q in report["questions"] if q["answer"] is not None}


def show_carried(report: dict[str, Any]) -> bool:
    """앞 타깃에서 뺀 열은 새 타깃에서도 일단 빼 두고, 그대로 뺄지 사람에게 다시 보인다."""
    for q in report["questions"]:
        if q["id"] == "future_cols" and q["answer"]:
            q["confirm"] = True
            q["why"] = (
                "예측할 열을 바꾸기 전에 뺀 열을 골라 두었습니다. 새로 예측할 값보다 먼저 아는 열이면 풀어 주세요."
            )
            return True
    return False
