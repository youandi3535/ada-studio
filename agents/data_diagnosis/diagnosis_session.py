"""서비스에서 1단계를 이어 가기 — 저장한 자리에서 진행기를 되살리고, 사람이 화면에서 한 행동을 적용한다.

실행기는 답이 올 때마다 새로 시작한다. 그래서 진행기를 늘 기록에서 되살리고, 질문을 다시 만든 뒤에 답을 적용한다.
같은 행동이 두 번 배달돼도(프로그램이 죽었다 다시 돈 때) 한 번만 적용한다.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

from ada.core.logger import get_logger
from ada.core.stage_records import digest_of, drop_stage_records
from ada.core.state import PipelineState
from ada.core.substep_records import SubstepRecords
from agents.data_diagnosis.final_check import apply_plan, pass_review, read_notes, retire_fixes, undo_fix
from agents.data_diagnosis.saved_diagnosis import with_diagnosis
from agents.data_diagnosis.substep_runner import SubstepRunner, build_screen_view, mark_question, read_answer
from agents.data_diagnosis.substep_tasks import TASKS
from agents.data_diagnosis.substep_work import Answer, WrongAnswerError
from pipelines.tabular_ml.diagnosis.column_rename import convert_to_new_name, convert_to_original_name
from pipelines.tabular_ml.diagnosis.data_profile_and_card import sanitize_for_serialization
from pipelines.tabular_ml.diagnosis.substep_list import STEPS
from tools.file_store import get_store, read_uploaded_file
from tools.person_notes import clean_note, load_notes

log = get_logger("data_diagnosis.session")

ACTIONS = ("answer", "redo", "fix", "again", "without", "continue", "review", "apply", "pass", "undo")
FINAL_CHECK = {"review": read_notes, "apply": apply_plan, "pass": pass_review, "undo": undo_fix}
CHANGED = "그사이 질문이 달라져 답을 적용하지 않았습니다. 하신 답을 채워 두었으니 그대로 맞는지 봐 주세요."
READ_AS = "적어 주신 글을 읽어 채워 두었습니다. 맞는지 보고 다시 눌러 주세요."
NOT_READ = "적어 주신 글이 어느 보기를 뜻하는지 읽지 못했습니다. 다르게 적거나 보기에서 골라 주세요."


def read_action(choice: Any) -> dict[str, Any] | None:
    """화면이 보낸 행동. 모르는 모양이면 없는 것으로 본다."""
    return choice if isinstance(choice, dict) and choice.get("do") in ACTIONS else None


def open_runner(agent: Any, state: PipelineState, show: Callable[[dict[str, Any]], None]) -> SubstepRunner:
    """저장한 자리에서 되살린다. 처음이면 첫 단계부터다. show: 단계나 하는 일이 바뀔 때마다 화면을 보낸다."""
    body, name = read_uploaded_file(state.file_id)
    told = f"{state.target_column} 예측" if state.target_column else ""  # 시작할 때 맞힐 열을 적어 보낸 것
    sent: list[Any] = [None]

    def show_if_changed() -> None:
        view = build_screen_view(runner)
        now = [(s["id"], s["status"]) for s in view["steps"]], (view["busy"] or {}).get("say"), view["stopped"]
        if now != sent[0]:
            sent[0] = now
            show(sanitize_for_serialization(view))

    runner = SubstepRunner(
        agent, SubstepRecords(get_store(), str(state.job_id)), body, name, TASKS,
        goal=load_notes(state.job_id).goal or clean_note(state.user_question or state.user_intent) or told,
        today=date.today().isoformat(), on_change=show_if_changed, read_notes=lambda: load_notes(state.job_id),
    )  # fmt: skip
    return runner


def is_still_passed(state: PipelineState, previous: dict[str, Any]) -> bool:
    """통과한 진단이 그대로인지 — 맞힐 열도, 세부 단계 기록도 그때 그대로다."""
    plan = previous.get("plan") or {}
    if not previous.get("passed") or not state.data_profile:
        return False
    if state.target_column not in (None, convert_to_new_name(plan, plan["target"])):
        return False
    if "records" not in previous:  # 세부 단계로 나누기 전에 통과한 작업
        return True
    return SubstepRecords(get_store(), str(state.job_id)).make_fingerprint() == previous["records"]


def pass_through(state: PipelineState, previous: dict[str, Any]) -> PipelineState:
    plan = previous["plan"]
    return state.with_update(
        target_column=convert_to_new_name(plan, plan["target"]),
        user_intent=(previous.get("topic") or {}).get("title"),
        current_gate=None,
        re_loop_count=0,
    )


def change_target(runner: SubstepRunner, state: PipelineState, previous: dict[str, Any]) -> None:
    """2단계에서 맞힐 열을 바꿨다 — 그 열로 맞힐 값 단계부터 다시 본다. 표에 없는 열이면 정한 열을 그대로 둔다."""
    plan = previous["plan"]
    wanted = convert_to_original_name(plan, state.target_column)
    if wanted == plan["target"] or wanted not in {c["name"] for c in previous.get("columns") or []}:
        return
    if runner.finished:
        retire_fixes(runner, ("target",))
        runner.go_back("target", {"target": {"how": "no", "value": wanted}}, ask_all=False)


def wait_for_person(state: PipelineState, report: dict[str, Any]) -> PipelineState:
    """사람의 답을 기다린다. 앞서 통과한 결과는 다음 단계에 넘기지 않는다."""
    responses = dict(state.gate_responses or {})
    responses["G1"] = {"proposals": [], "awaiting_decision": True, "auto_resolved": False}
    return with_diagnosis(drop_stage_records(get_store(), state, 1), report).with_update(
        category="tabular_ml", gate_responses=responses, current_gate="G1", re_loop_count=0
    )


async def run_with_action(runner: SubstepRunner, action: dict[str, Any] | None) -> str:
    """행동을 적용하고 답이 필요한 데까지 간다. 적용하지 못했으면 화면에 보일 까닭을 돌려준다."""
    notice = ""
    if action and runner.records.kept.get("last_action") != digest_of(action):
        try:
            notice = await _apply_action(runner, action)
        except WrongAnswerError as e:
            notice = str(e)
            runner.keep_draft()
    await runner.run_until_blocked()
    while runner.hear_late_notes():  # 분석하는 동안 적은 글이 있으면 그 글로 달라질 단계부터 다시 본다
        await runner.run_until_blocked()
    return notice


async def _apply_action(runner: SubstepRunner, action: dict[str, Any]) -> str:
    do, step = action["do"], str(action.get("step") or "")
    if do in ("answer", "fix"):  # 질문과 지금까지 읽은 열의 뜻을 되살린다. AI 의 답은 적어 두어 다시 묻지 않는다
        await runner.run_until_blocked()
    runner.records.kept["last_action"] = digest_of(action)  # 아래에서 바뀌는 것과 한 번에 적힌다
    if do == "answer":
        return await _apply_answers(runner, step, action)
    if do == "redo":
        now = STEPS[min(runner.draft["at"], len(STEPS) - 1)]["id"]
        if step not in {e["step"] for e in runner.records.done} | {now}:
            raise WrongAnswerError("아직 하지 않은 단계입니다.")
        asked = [a["id"] for e in runner.records.done if e["step"] == step for a in e["body"]["asked"]]
        retire_fixes(runner, asked)  # 답을 다시 하려는 것이니, 고친 것도 앞서 한 답으로 채워 다시 묻는다
        runner.go_back(step)
        runner.agent.read_afresh()
    elif do == "fix":
        runner.correct_by_person(str(action.get("column") or ""), str(action.get("text") or ""))
    elif do in ("again", "without"):
        runner.try_again(go_without=do == "without")
    elif do in FINAL_CHECK:
        await FINAL_CHECK[do](runner, action)
    return ""


async def _apply_answers(runner: SubstepRunner, step: str, action: dict[str, Any]) -> str:
    said, seen = action.get("answers") or {}, action.get("seen") or {}
    asks = {a["id"]: a for a in runner.asks}
    here = bool(runner.now and runner.now.spec["id"] == step)
    if not here or set(said) != set(asks) or any(seen.get(k) != mark_question(a) for k, a in asks.items()):
        _put_back(runner, {k: a for k, a in said.items() if k in asks and here})
        return CHANGED
    typed = [k for k, a in said.items() if _needs_reading(asks[k], a)]
    if not typed:
        runner.accept_answers(step, said)
        return ""
    read: dict[str, Any] = {}
    for k in typed:  # 어느 보기로 읽었는지 먼저 보여 주고, 사람이 맞다고 한 뒤에 적용한다
        found = await runner.read_words(k, str(said[k].get("text") or ""))
        if found["value"] is not None:
            read[k] = {**said[k], "value": found["value"]}
    _put_back(runner, {**{k: a for k, a in said.items() if k not in typed}, **read})
    return READ_AS if len(read) == len(typed) else NOT_READ


def _needs_reading(ask: dict[str, Any], a: Any) -> bool:
    plain = ask["options"] and ask["kind"] not in ("meaning", "topic", "codes")
    return bool(plain and isinstance(a, dict) and a.get("how") == "text" and a.get("value") in (None, "", []))


def _put_back(runner: SubstepRunner, said: dict[str, Any]) -> None:
    """적용하지 않은 답을 '앞서 하신 답'으로 채워 같은 질문을 다시 보인다."""
    asks = {a["id"]: a for a in runner.asks}
    good: dict[str, Answer] = {}
    for k, a in said.items():
        try:
            good[k] = read_answer(asks[k], a)
        except WrongAnswerError:  # 지금 보기에는 없는 답이다. 비워 두고 다시 고르게 한다
            log.info("answer_not_kept", question=k.partition(":")[0])
    runner.draft["earlier"].update(good)
    runner.keep_draft()


def build_waiting_report(runner: SubstepRunner, previous: dict[str, Any], notice: str) -> dict[str, Any]:
    """사람의 답을 기다리는 동안 저장해 둘 것. 정한 것은 모두 기록에 있으므로 화면만 담는다."""
    return {
        "gate": "G1",
        "round": int(previous.get("round") or 0) + 1,
        "notes": {"version": runner.heard_version},
        "view": {**build_screen_view(runner), "notice": notice},
    }
