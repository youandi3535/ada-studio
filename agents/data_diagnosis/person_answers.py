"""사람의 답 다루기 — 앞 차례의 답과 합치고, 예측할 열이 바뀌면 새 열에 맞게 고친다."""

from __future__ import annotations

from typing import Any

from ada.core.state import PipelineState
from pipelines.tabular_ml.diagnosis.check_ledger import FOLDED_OVER, UNFOLDED
from pipelines.tabular_ml.diagnosis.column_names import clean_meaning
from pipelines.tabular_ml.diagnosis.diagnosis_report import BULK, CARRIED, NOTHING, SHOWN
from pipelines.tabular_ml.diagnosis.meaning_questions import is_same_as_guess
from pipelines.tabular_ml.diagnosis.table_questions import is_personal_meaning


def list_changed_meanings(previous: dict[str, Any], answers: dict[str, Any]) -> list[str]:
    """사람의 답으로 뜻이 달라진 열(같은 답을 쓰는 묶음까지). 맞다고 했거나 모른다고 한 열은 앞의 판단이 그대로 맞다."""
    before = previous.get("answers") or {}
    known = (previous.get("understood") or {}).get("columns") or {}
    out: list[str] = []
    for k, v in answers.items():
        c = k.removeprefix("meaning:")
        if c == k:
            continue
        guess = (known.get(c) or {}).get("was") or known.get(c) or {}
        was, now = (
            "" if x is None or is_same_as_guess(guess, x) else clean_meaning(x) or "" for x in (before.get(k), v)
        )  # 빈 글 = AI 의 짐작대로
        if was != now:
            out += [c, *(m for m in guess.get("family") or [] if m != c)]
    return list(dict.fromkeys(out))


def is_about_column(qid: str, column: str, kinds: tuple[str, ...] = ()) -> bool:
    """그 열을 두고 한 질문인지. 'range:나이' 와 'range:나이=meaning', 'code:나이=99' 를 모두 본다."""
    kind, _, rest = qid.partition(":")
    return bool(rest) and (not kinds or kind in kinds) and (rest == column or rest.startswith(f"{column}="))


def merge_answers(state: PipelineState, previous: dict[str, Any]) -> tuple[dict[str, Any], str | None, bool]:
    """(지금까지의 답, 사람이 정한 타깃, 타깃이 바뀌었는지)."""
    choice = ((state.gate_responses or {}).get("G1") or {}).get("user_choice")
    given = choice.get("answers") if isinstance(choice, dict) else None
    # 답은 글자이거나 글자 목록이다. 모양이 다른 값은 버린다
    lists = ("future_cols", BULK)
    given = {
        str(k): v
        for k, v in (given.items() if isinstance(given, dict) else ())
        if isinstance(v, str) or (isinstance(v, list) and k in lists and all(isinstance(x, str) for x in v))
    }
    earlier = previous.get("answers") or {}
    # 열의 뜻을 새로 적으면, 앞의 뜻으로 물은 것은 다시 묻는다
    changed_meaning = list_changed_meanings(previous, given)
    stale = {k for k in earlier for c in changed_meaning if is_about_column(k, c, ("range", "pii", "code"))}
    # 개인정보가 아니라고 한 답은, 새로 적은 뜻이 사람 이름·주소를 말할 때만 거두고
    # 다시 묻는다(list_answers_to_ask_again)
    stale -= {k for k in stale if earlier[k] == "keep" and k.startswith("pii:") and not _is_now_personal(k, given)}
    answers = {**{k: v for k, v in earlier.items() if k not in stale}, **given}
    # 한꺼번에 넘긴 답은, 그 뒤에 그 열을 따로 답하면 한 열씩 본 답이 된다
    bulk = [*(k for k in earlier.get(BULK) or [] if k not in given), *(given.get(BULK) or [])]
    answers = {k: v for k, v in answers.items() if k != BULK} | ({BULK: bulk} if bulk else {})
    asked = next((q for q in previous.get("questions") or [] if q["id"] == "future_cols"), None)
    if asked and "future_cols" in given:
        listed = [o["value"] for o in asked["options"] if o["value"] != NOTHING]
        folded = len(asked["options"]) > FOLDED_OVER
        answers[SHOWN] = listed[: max(UNFOLDED, asked.get("suspects") or 0)] if folded else listed
    settled = (previous.get("plan") or {}).get("target")
    names = {c["name"] for c in previous.get("columns") or []}
    if previous.get("passed") and state.target_column != settled and state.target_column in names:
        answers["target"] = state.target_column  # 2단계에서 다른 열을 예측하기로 했다
    first = not previous or bool(previous.get("waiting_table"))
    target = answers.get("target") or (state.target_column if first else None)
    changed = not first and bool(target) and target != settled
    if changed and settled:
        answers = _reset_for_new_target(answers, target, previous)
    return answers, target, changed


def _is_now_personal(qid: str, answers: dict[str, Any]) -> bool:
    """개인정보가 아니라고 한 열(pii:열)에 새로 적은 뜻이 개인의 이름·주소를 말하는지."""
    meaning = clean_meaning(answers.get(f"meaning:{qid.removeprefix('pii:')}") or "")
    return bool(meaning) and is_personal_meaning(meaning)


def list_answers_to_ask_again(previous: dict[str, Any], answers: dict[str, Any]) -> dict[str, Any]:
    """값을 바꾸라거나 개인정보가 아니라고 답한 뒤 뜻을 고쳐 적어 내려놓은 답 {번호: 앞서 한 답}.

    다시 답할 때까지 들고 간다.

    고친 뜻으로는 의심이 풀려 질문이 사라질 수 있다. 사람의 답을 말없이 버리지도, 몰래 그대로 쓰지도 않고 다시 묻는다.
    """
    changed = list_changed_meanings(previous, answers)
    let_go = {
        k: v for k, v in (previous.get("answers") or {}).items() for c in changed
        if v == "missing" and is_about_column(k, c, ("range", "code"))
        or v == "keep" and is_about_column(k, c, ("pii",)) and _is_now_personal(k, answers)
    }  # fmt: skip
    waiting = {**(previous.get("ask_again") or {}), **let_go}
    return {k: v for k, v in waiting.items() if answers.get(k) is None}


def keep_valid_decisions(
    previous: dict[str, Any], answers: dict[str, Any], *, target_changed: bool, look_again: bool = False
) -> dict[str, Any]:
    """앞 차례에 AI 가 정한 것 가운데 그대로 쓸 것. 사람이 답한 것과, 바뀐 답에 달린 것은 뺀다.

    look_again: 앞 조사를 마치지 못해 다시 조사한다.
    """
    gone = {"target", *(previous.get("by_target") or [])} if target_changed else set()
    if target_changed or look_again:  # 다시 조사하면 짚는 값과 범위가 달라진다 — 번호가 같아도 같은 질문이 아니다
        gone |= {k for k in previous.get("decided") or {} if is_from_investigation(k)}
    for c in list_changed_meanings(previous, answers):  # 뜻을 새로 적은 열은 다시 본다 — 언제 아는 값인지도
        gone |= {x for x in previous.get("decided") or {} if is_about_column(x, c)}
        gone.add("future_cols")
    return {k: v for k, v in (previous.get("decided") or {}).items() if k not in answers and k not in gone}


def remember_target_answers(report: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """예측할 열에 달린 질문이 무엇이었는지 쌓아 둔다 — 예측할 열이 바뀌면 그 답은 쓰지 않는다."""
    now = [q["id"] for q in report["questions"] if q["by_target"]]
    report["by_target"] = sorted({*(previous.get("by_target") or []), *(report.get("by_target") or []), *now})
    return report


def _reset_for_new_target(answers: dict[str, Any], target: str, previous: dict[str, Any]) -> dict[str, Any]:
    """앞 타깃을 두고 한 답은 새 타깃에 쓰지 않고 다시 묻는다. 빼기로 한 열만 계속 뺀다."""
    gone = {*(previous.get("by_target") or []), *(q["id"] for q in previous["questions"] if q.get("by_target"))}
    later = list(answers.get("future_cols") or [])
    later += [k.removeprefix("leak:") for k, v in answers.items() if k.startswith("leak:") and v != "known"]
    later = [c for c in dict.fromkeys(later) if c not in (target, NOTHING, CARRIED)]
    kept = {
        k: v for k, v in answers.items()
        if k not in gone and not (is_from_investigation(k) and (v == "keep" or k.startswith("range:")))
    }  # fmt: skip
    return {**kept, "future_cols": [*later, CARRIED]} if later else kept


def is_from_investigation(qid: str) -> bool:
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
    # 뜻을 한꺼번에 넘겼다는 표시는 남긴다
    marks = {k: v for k, v in (report.get("answers") or {}).items() if k == BULK}
    report["answers"] = {q["id"]: q["answer"] for q in report["questions"] if q["by"] == "person"} | marks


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
