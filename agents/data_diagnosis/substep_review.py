"""사람의 확인 — 주제를 고르기 앞의 세부 단계마다 '문제없음' 이나 '고칠 것 있음' 을 적고, 모두 확인해야 주제로 간다.

단계가 끝나는 대로 확인할 수 있고, 뒤에도 바꿀 수 있다. 확인은 그때 본 결과의 지문과 함께 적는다.
그 단계의 결과가 나중에 달라지면 지문이 어긋나, 확인하지 않은 것으로 돌아간다.

쓰는 쪽이 둘로 나뉜다. 서로 덮어쓰지 않게 저마다 자기 것만 적는다.
- 화면을 받는 쪽: 사람의 체크(``CHECKS.json``). 진단이 도는 동안에도 적는다.
- 진단하는 쪽: ``records.kept["review"]`` — 글을 읽은 것(plan), 고친 것(fixes), 어느 체크까지 처리했나(heard),
  넘어가기를 누를 때의 체크 전체의 지문(passed). 체크를 나중에 바꾸면 지문이 어긋나 저절로 다시 막힌다.
여기 함수는 기록만 받는다. 진단기나 AI 가 없는 화면 쪽에서도 부를 수 있다.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

from ada.core.stage_records import digest_of
from ada.core.substep_records import SubstepRecords
from ada.security.pii_masking import mask_text
from pipelines.tabular_ml.diagnosis.substep_list import INDEX, STEPS

FINE, TO_FIX = "ok", "fix"
NOT_YET, EMPTY_NOTE, CHANGED, TOLD = "none", "empty", "changed", "told"
CHECKED = (FINE, TO_FIX, TOLD)  # 사람이 확인을 마친 것
CHECKED_STEPS = tuple(s["id"] for s in STEPS[: INDEX["topic"]])
LONGEST_NOTE = 1000
SHOWN = ("checks", "tables", "charts", "result", "out")
_ONE_AT_A_TIME = threading.Lock()  # 겹쳐 온 확인 둘이 서로의 것을 지우지 않게
NOTHING_DONE: dict[str, Any] = {"plan": [], "fixes": [], "heard": {}, "passed": ""}


class WrongCheckError(ValueError):
    """지금은 할 수 없는 확인. 글을 그대로 화면에 보인다."""


def get_review(records: SubstepRecords) -> dict[str, Any]:
    """진단하는 쪽이 적어 둔 것."""
    return {**NOTHING_DONE, **(records.kept.get("review") or {})}


def digest_shown_result(body: Mapping[str, Any]) -> str:
    """사람이 그 단계에서 본 것의 지문."""
    return digest_of({k: body[k] for k in SHOWN})[:16]


def mark_question(ask: Mapping[str, Any]) -> str:
    """질문의 지문 — 화면에서 본 뒤에 보기나 짐작이 바뀐 질문에 그 답을 적용하지 않는다."""
    return digest_of([ask["title"], ask["suggest"], ask["options"], ask.get("codes"), ask.get("fill")])[:16]


def mark_step(records: SubstepRecords, step_id: str, state: str, note: str = "", seen: str = "") -> None:
    """끝난 단계 하나에 확인을 적는다. seen: 사람이 보던 결과의 지문. 그 사이 결과가 바뀌었으면 받지 않는다."""
    if len(records.done) == len(STEPS):
        raise WrongCheckError("주제를 정해 1단계를 마쳤습니다.")
    if state not in (FINE, TO_FIX) or step_id not in CHECKED_STEPS:
        raise WrongCheckError("확인하는 단계가 아닙니다.")
    body = next((e["body"] for e in records.done if e["step"] == step_id), None)
    if body is None:
        raise WrongCheckError("아직 끝나지 않은 단계입니다. 끝난 뒤에 확인해 주세요.")
    now = digest_shown_result(body)
    if seen and seen != now:
        raise WrongCheckError("그 사이 이 단계의 결과가 바뀌었습니다. 다시 보고 확인해 주세요.")
    note = mask_text(note.strip()) if state == TO_FIX else ""
    if len(note) > LONGEST_NOTE:
        raise WrongCheckError(f"{LONGEST_NOTE:,}자까지 적을 수 있습니다. 지금은 {len(note):,}자입니다.")
    with _ONE_AT_A_TIME:
        checks = records.load_checks()
        before, handled = checks.get(step_id) or {}, get_review(records)["heard"].get(step_id) or {}
        mark = {"state": state, "note": note, "seen": now}
        same = {k: before.get(k) for k in mark} == mark and handled.get("mark") != digest_of(before)
        # 바꿀 때마다 센다 — 바꿨다 되돌려도 넘어가기를 다시 누르고, 이미 처리한 글도 다시 적을 수 있다
        checks[step_id] = {**mark, "turn": before.get("turn", 0) + (not same)}
        records.save_checks(checks)


def judge_steps(records: SubstepRecords) -> dict[str, str]:
    """{단계: 확인이 어디까지 왔나}. 고칠 것을 고르고 내용을 적지 않은 단계는 아직 확인한 것이 아니다."""
    checks, heard = records.load_checks(), get_review(records)["heard"]
    now = {e["step"]: digest_shown_result(e["body"]) for e in records.done}
    out = {}
    for step in CHECKED_STEPS:
        mark = checks.get(step)
        handled = heard.get(step) or {}
        if mark is None:
            out[step] = NOT_YET
        elif now.get(step) != mark["seen"]:
            out[step] = CHANGED
        elif mark["state"] == FINE:
            out[step] = FINE
        elif not mark["note"]:
            out[step] = EMPTY_NOTE
        elif handled.get("mark") == digest_of(mark):  # 이미 처리한 글이다. 고쳤으면 다시 보고, 넘기기만 했으면 끝났다
            out[step] = handled["how"] if handled["how"] in (TOLD, NOT_YET) else CHANGED
        else:
            out[step] = TO_FIX
    return out


def list_unchecked(records: SubstepRecords) -> list[str]:
    return [step for step, state in judge_steps(records).items() if state not in CHECKED]


def list_notes_to_fix(records: SubstepRecords) -> dict[str, str]:
    """{단계: 적은 글} — 아직 처리하지 않은 것만, 단계의 차례대로."""
    checks = records.load_checks()
    return {step: checks[step]["note"] for step, state in judge_steps(records).items() if state == TO_FIX}


def may_pass(records: SubstepRecords) -> bool:
    return all(state in (FINE, TOLD) for state in judge_steps(records).values())


def is_plan_current(records: SubstepRecords) -> bool:
    """읽어 둔 것이 지금 적힌 글 그대로를 읽은 것인지. 그 뒤에 글을 바꿨으면 다시 읽어야 한다."""
    read = {f["step"]: f["mark"] for f in get_review(records)["plan"] if f["kind"] == "note"}
    checks = records.load_checks()
    return read == {step: digest_of(checks[step]) for step in list_notes_to_fix(records)}


def digest_checks(records: SubstepRecords) -> str:
    return digest_of(records.load_checks())[:16]


def blocks_topic(records: SubstepRecords) -> bool:
    """주제로 가지 못하게 막는지. 모두 확인하고 사람이 넘어가기를 눌러야 열린다."""
    return not may_pass(records) or get_review(records)["passed"] != digest_checks(records)


def waits_for_review(records: SubstepRecords) -> bool:
    """주제만 남기고 모두 끝나, 사람의 확인을 기다리는지."""
    return len(records.done) == INDEX["topic"] and blocks_topic(records)


def describe_review(records: SubstepRecords) -> dict[str, Any]:
    """화면이 그릴 것."""
    checks, states, review = records.load_checks(), judge_steps(records), get_review(records)
    left = [step for step, state in states.items() if state not in CHECKED]
    return {
        "total": len(CHECKED_STEPS),
        "checked": len(CHECKED_STEPS) - len(left),
        "left": left,
        "steps": {
            step: {"state": state, "note": (checks.get(step) or {}).get("note", "")} for step, state in states.items()
        },
        "seen": {e["step"]: digest_shown_result(e["body"]) for e in records.done},
        "plan": review["plan"] if is_plan_current(records) else [],
        "fixes": review["fixes"],
        "waiting": waits_for_review(records),
        "may_pass": may_pass(records),
    }


def remember_questions(dropped: Sequence[Mapping[str, Any]], before: Mapping[str, str]) -> dict[str, str]:
    """{질문 번호: 그때 보인 질문의 지문}. 똑같은 질문을 두 번 묻지 않는 데 쓴다."""
    seen = {
        a["id"]: mark_question(a) for e in dropped for a in e["body"]["asked"] if a["answer"] and "suggest" in a
    }  # 사람이 카드에서 바로 고친 것은 질문이 아니라 짐작이 없다
    return {**before, **seen}


def find_same_answer(draft: Mapping[str, Any], ask: Mapping[str, Any]) -> dict[str, Any] | None:
    """앞 단계를 고쳐 다시 온 자리에서, 전과 똑같은 질문이면 그때의 답. 하나라도 달라졌으면 None(다시 묻는다)."""
    if draft.get("ask_all"):
        return None
    seen = (draft.get("seen_asks") or {}).get(ask["id"])
    return draft["earlier"].get(ask["id"]) if seen and seen == mark_question(ask) else None
