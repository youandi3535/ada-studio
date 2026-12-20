"""사람의 답 다루기 — 앞 차례의 답과 합치고, 예측할 열이 바뀌면 새 열에 맞게 고친다."""

from __future__ import annotations

from typing import Any

from ada.core.state import PipelineState
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING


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
    # 열의 뜻을 새로 적으면, 앞의 뜻으로 물은 것은 다시 묻는다
    renewed = [k.removeprefix("meaning:") for k, v in given.items() if k.startswith("meaning:") and earlier.get(k) != v]
    stale = {f"{kind}:{c}" for c in renewed for kind in ("range", "pii")}
    answers = {**{k: v for k, v in earlier.items() if k not in stale}, **given}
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


def still_decided(
    previous: dict[str, Any], answers: dict[str, Any], *, target_changed: bool, look_again: bool = False
) -> dict[str, Any]:
    """앞 차례에 AI 가 정한 것 가운데 그대로 쓸 것. 사람이 답한 것과, 바뀐 답에 달린 것은 뺀다.

    look_again: 앞 조사를 마치지 못해 다시 조사한다.
    """
    gone = {"target", *(previous.get("by_target") or [])} if target_changed else set()
    if target_changed or look_again:  # 다시 조사하면 짚는 값과 범위가 달라진다 — 번호가 같아도 같은 질문이 아니다
        gone |= {k for k in previous.get("decided") or {} if from_investigation(k)}
    before = previous.get("answers") or {}
    for k, v in answers.items():  # 뜻을 새로 적은 열은 다시 본다
        if k.startswith("meaning:") and before.get(k) != v:
            c = k.removeprefix("meaning:")
            gone |= {x for x in previous.get("decided") or {} if x.split(":", 1)[-1] == c or f":{c}=" in x}
    return {k: v for k, v in (previous.get("decided") or {}).items() if k not in answers and k not in gone}


def remember_target_answers(report: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """예측할 열에 달린 질문이 무엇이었는지 쌓아 둔다 — 예측할 열이 바뀌면 그 답은 쓰지 않는다."""
    now = [q["id"] for q in report["questions"] if q["by_target"]]
    report["by_target"] = sorted({*(previous.get("by_target") or []), *(report.get("by_target") or []), *now})
    return report


def _for_new_target(answers: dict[str, Any], target: str, previous: dict[str, Any]) -> dict[str, Any]:
    """앞 타깃을 두고 한 답은 새 타깃에 쓰지 않고 다시 묻는다. 빼기로 한 열만 계속 뺀다."""
    gone = {*(previous.get("by_target") or []), *(q["id"] for q in previous["questions"] if q.get("by_target"))}
    later = list(answers.get("future_cols") or [])
    later += [k.removeprefix("leak:") for k, v in answers.items() if k.startswith("leak:") and v != "known"]
    later = [c for c in dict.fromkeys(later) if c not in (target, NOTHING)]
    kept = {
        k: v for k, v in answers.items()
        if k not in gone and not (from_investigation(k) and (v == "keep" or k.startswith("range:")))
    }  # fmt: skip
    return {**kept, "future_cols": later} if later else kept


def from_investigation(qid: str) -> bool:
    """에이전트가 조사하며 짚은 값이나 말한 범위를 두고 물은 질문인지."""
    return qid.startswith("agent:") or qid.startswith("range:") and qid.endswith("=meaning")


def forget_guess(report: dict[str, Any]) -> None:
    """이름으로 짐작했을 뿐인 예측할 열을 지운다. 그 열을 두고 묻거나 찾은 것도 함께 지운다."""
    gone = {q["title"] for q in report["questions"] if q["by_target"]}
    report["plan"].update(target=None, target_rule=None)
    report.update(target=None, inputs=[], assumptions=[])
    report["questions"] = [q for q in report["questions"] if not q["by_target"]]
    report["findings"] = [f for f in report["findings"] if f["step"] != 7]
    report["verdict"]["reasons"] = [x for x in report["verdict"]["reasons"] if x not in gone]
    report["answers"] = {q["id"]: q["answer"] for q in report["questions"] if q["by"] == "person"}


def show_carried(report: dict[str, Any]) -> bool:
    """앞 타깃에서 뺀 열은 새 타깃에서도 일단 빼 두고, 그대로 뺄지 사람에게 다시 보인다."""
    for q in report["questions"]:
        if q["id"] == "future_cols" and q["by"] == "person" and set(q["answer"]) - {NOTHING}:
            q["confirm"] = True
            q["why"] = (
                "예측할 열을 바꾸기 전에 뺀 열을 골라 두었습니다. 새로 예측할 값보다 먼저 아는 열이면 풀어 주세요."
            )
            return True
    return False
