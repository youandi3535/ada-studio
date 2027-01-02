"""agents.data_diagnosis.data_diagnosis_agent — 1단계 데이터 진단 에이전트.

파이프라인의 시작점이자 1단계의 유일한 에이전트다. 자료를 고치지 않고, 무엇인지 **파악**한다.

1. 계산으로 가볍게 훑는다(크기·빈칸·튀는 값·똑같은 줄) — ``pipelines.tabular_ml.diagnosis``
2. 무슨 자료인지와 **모든 열의 뜻**을 파악한다 — ``column_meanings``
3. 계산만으로 정할 수 없는 것(어느 표인지·맞힐 열·복제 등)을 **스스로 정하고** — ``own_decisions``
   의심스러운 것은 도구로 **스스로 조사한다** — ``diagnosis_tools``
4. 판정하고, 이 자료로 할 만한 주제 셋을 권한다 — ``topic_choice``. 주제는 사람이 고른다.
   고른 주제와 1단계에서 알아낸 모든 것이 다음 단계로 넘어간다.

하는 일은 모두 장면으로 화면에 보인다(``progress_display``). 사람이 그동안 적어 준 글은 확인 지점마다 읽어
관련된 것만 다시 본다 — 열의 뜻, AI 가 고른 표와 맞힐 열.

판정 기준은 코드에 고정돼 있다. 에이전트는 위험을 더 찾아낼 수만 있고 기준을 낮출 수는 없다.
1번에서 이미 자격 미달이면 AI 를 부르지 않고 이유와 함께 바로 거절한다. 조사는 거절을 풀 수 없다.
거꾸로 에이전트가 정한 답 때문에 멈추거나 거절되면, 그 답은 쓰지 않고 사람에게 묻는다.
해야 할 확인은 시간이 걸려도 건너뛰지 않는다. AI 가 정하지 못한 것은 넘겨짚지 않고 사람에게 묻는다.
도중에 연결이 끊기면 보류다. 계산 결과만으로는 다음 단계로 넘어가지 않고, AI 가 정할 것을 사람에게
떠넘기지도 않는다 — 다시 진단하면 남은 것부터 이어서 한다.
"""

from __future__ import annotations

import asyncio
import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

from ada.core.stage_records import add_stage_record, drop_stage_records
from ada.core.state import CATEGORIES, PipelineState
from ada.security.pii_masking import Masker, find_pii_columns, mask_text
from agents.data_diagnosis.ai_report import (
    build_agent_part,
    join_agent_parts,
    looked_into,
    meanings_of,
    no_investigation,
    read_late_columns,
    read_ranges,
    trusted_report,
    understanding_text,
    with_understanding,
)
from agents.data_diagnosis.column_meanings import (
    apply_corrections,
    apply_person_answers,
    find_column_meanings,
    is_complete,
    revise_and_ask_unknown,
)
from agents.data_diagnosis.diagnosis_tools import TOOL_LABEL, DiagnosisTools
from agents.data_diagnosis.investigation_prompt import (
    ENGLISH_NAMES,
    FINISH,
    GOAL,
    RANGE_RULES,
    describe_table,
    list_outcome_options,
    write_briefing,
    write_range_question,
)
from agents.data_diagnosis.live_scenes import (
    decide_scene,
    look_scene,
    meaning_scene,
    missing_scene,
    odd_scene,
    open_scene,
    size_scene,
    target_scene,
    verdict_scene,
)
from agents.data_diagnosis.numbered_answers import (
    ask_shorter,
    asks_by_number,
    count_items,
    fit_example,
    is_cut,
    read_cut_answer,
)
from agents.data_diagnosis.own_decisions import (
    JUDGE_RULES,
    KEPT,
    Decisions,
    choose_table,
    decide_questions,
    next_questions,
    recheck_target,
    settle_target,
    target_doubts,
    waits_till_end,
)
from agents.data_diagnosis.person_answers import (
    forget_guess,
    keep_valid_decisions,
    list_answers_to_ask_again,
    list_changed_meanings,
    merge_answers,
    remember_target_answers,
    show_carried,
)
from agents.data_diagnosis.progress_display import (
    LiveScreen,
    announce_next_screen,
    step_for_decisions,
    step_for_screen,
)
from agents.data_diagnosis.read_once import HEARD, SAME_SO_FAR, ReadOnce, add_table_text, split_instruction, split_table
from agents.data_diagnosis.saved_diagnosis import (
    answer_label,
    case_summary,
    make_diagnosis_fingerprint,
    next_round,
    saved_diagnosis,
    unreadable_report,
    validation_summary,
    with_diagnosis,
)
from agents.data_diagnosis.time_plan import Clock, count_tokens, seconds_to_wait
from agents.data_diagnosis.topic_choice import (
    Topic,
    fill_topics,
    make_choice_topics,
    read_picked_topic,
    read_topic,
    suggest_topics,
)
from agents.tool_use_loop import Investigation, ToolUsingAgent, UnreadableAnswerError
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan, clean_rows
from pipelines.tabular_ml.diagnosis.check_ledger import record_ai_views as settle_ledger
from pipelines.tabular_ml.diagnosis.column_names import clean_meaning, find_silent, use_meanings
from pipelines.tabular_ml.diagnosis.column_rename import (
    build_rename,
    convert_to_new_name,
    convert_to_original_name,
    make_ascii_name,
)
from pipelines.tabular_ml.diagnosis.data_description import build_stage_record, describe_data, list_far_values
from pipelines.tabular_ml.diagnosis.data_profile_and_card import (
    build_profile_and_card,
    contribute_dataset_and_domain,
    sanitize_for_serialization,
)
from pipelines.tabular_ml.diagnosis.diagnose_table import VERDICT_LABEL, diagnose_table
from pipelines.tabular_ml.diagnosis.diagnosis_report import UNKNOWN
from pipelines.tabular_ml.diagnosis.diagnosis_steps import build_step_log, find_step_of_question, list_unfinished_steps
from pipelines.tabular_ml.diagnosis.meaning_questions import ABOUT_DATA, LONGEST_ABOUT
from tools import table_size
from tools.file_store import load_raw_table
from tools.person_notes import PersonNotes, clean_note, load_notes, read_notes
from tools.table_combine import base_of, combine_name, recipe_from
from tools.table_reader import TableReadError

CATEGORY = "tabular_ml"
MAX_TURNS = 8  # 답이 새 질문을 부를 때 이어서 정하는 횟수
MAX_LOOKS = 3  # 적어 준 글 때문에 맞힐 열이 바뀌면 다시 조사하는 횟수
_JUDGED = ("verdict", "stopped_by_answer", "stops", "beyond", "facts", "table", "columns", "target",
           "target_options", "inputs", "findings", "questions", "pii", "answers", "assumptions", "plan", "agent",
           "understood", "held_steps", "agent_done", "ledger", "ask_again")  # fmt: skip
_NAMES_AT_ONCE = 40  # 한 번에 영어로 옮기는 열 이름 수
MAX_MOVES = 2  # 글을 보고 다른 표로 옮겨 가는 횟수. 넘으면 지금 표로 마친다


class OtherTableError(Exception):
    """적어 준 글을 보니 다른 표를 봐야 한다."""

    def __init__(self, picked: dict[str, Any], notes: PersonNotes) -> None:
        super().__init__(picked["value"])
        self.picked, self.notes = picked, notes


@dataclass
class Checkup:
    """진단 한 번 동안 함께 들고 다니는 것."""

    state: PipelineState
    previous: dict[str, Any]
    notes: PersonNotes
    screen: LiveScreen
    df: Any = None
    info: dict[str, Any] = field(default_factory=dict)
    pii: dict[str, str] = field(default_factory=dict)
    answers: dict[str, Any] = field(default_factory=dict)
    target: str | None = None  # 사람이 정한 맞힐 열
    table_by_ai: dict[str, Any] | None = None
    agent_part: dict[str, Any] | None = None  # 조사 결과
    known: dict[str, Any] | None = None  # 파악한 자료와 열의 뜻
    decided: Decisions = field(default_factory=dict)
    looked_for: str | None = None  # AI 가 조사할 때의 맞힐 열
    told: str = ""  # '어떤 자료인가요?' 라는 질문에 적어 준 답
    unclear: bool | list[str] = False  # 무슨 자료인지 알 실마리가 없다. 글 목록이면 AI 가 짐작한 자료들
    doubted: set[str] = field(default_factory=set)  # 계산과 어긋나 한 번 더 따진 맞힐 열
    voted_again: bool = False  # 적어 준 글 때문에 맞힐 열을 다시 골랐다
    report: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)  # 이번에 정하고 조사한 과정
    memo: dict[Any, dict[str, Any]] = field(default_factory=dict)  # 같은 점검을 두 번 계산하지 않는다
    picked: Topic | None = None  # 이번에 고른 주제
    again: dict[str, Any] = field(default_factory=dict)  # 답한 뒤에 뜻이 바뀌어 다시 물을 것 {질문 번호: 앞서 한 답}
    formers: list[str] = field(default_factory=list)  # 맞힐 열이었다가 바뀐 열들 — 결과와 함께 정해지는 값일 수 있다

    def get_person_notes(self) -> PersonNotes:
        """지금까지 적어 준 글. '없음'이라고 했으면 앞에서 알던 것을 지우지 않는다."""
        now = load_notes(self.state.job_id)
        if now.version <= self.notes.version:
            return self.notes
        if not now.text:
            return replace(self.notes, version=now.version)
        return _add_answer_to_notes(now, self.told)

    def get_masker(self) -> Masker:
        return Masker(
            self.report["pii"] if "pii" in self.report else self.pii
        )  # 개인정보가 아니라고 정한 열은 빠져 있다

    def judge_table(self, target: str | None, agent: dict[str, Any] | None, decided: Decisions) -> dict[str, Any]:
        """지금까지 정한 것으로 판정한다."""
        agent = with_understanding(agent, self.known)
        said = (agent or {}).get("report") or {}
        report = diagnose_table(
            self.df,
            self.info,
            answers={**self.answers, **intent_answers(self.notes)},
            decided=decided,
            target=target,
            suggested=said.get("target"),
            pii=self.pii,
            extra_questions=(agent or {}).get("questions") or (),
            extra_cautions=list((agent or {}).get("cautions") or ()),
            understanding=understanding_text(said),
            purpose=self.notes.goal,
            analysis=said.get("analysis") or "",
            # 조사 전의 1차 판정에는 묻지 않는다
            agent_done=looked_into(agent) and not (agent or {}).get("cut") if agent else True,
            today=(self.previous.get("plan") or {}).get("today", ""),  # 며칠 뒤에 답해도 처음 진단한 날을 기준으로 본다
            memo=self.memo,
            unsure=said.get("unsure_columns") or (),
            confirm=said.get("confirm_columns") or {},
            guesses=said.get("column_meanings") or {},
            ask_when=looked_into(agent),
            unclear=self.unclear,
            id_like=said.get("id_like") or (),
            former_targets=self.formers,
            ask_again=self.again,
        )
        report.update(agent=agent, understood=self.known)
        return report

    async def judge_now(self) -> None:
        self.report = await asyncio.to_thread(self.judge_table, self.target, self.agent_part, self.decided)


_RANGE_SKIPPED = "AI 답을 받지 못해, 열의 뜻에 비추어 있을 수 없는 값인지는 따져 보지 못했습니다."


_MEANING_SKIPPED = "뜻을 새로 적어 주신 열은, 그 뜻에 비추어 있을 수 없는 값이 있는지 확인하지 못했습니다."


def flatten_numbered_answers(answer: dict[str, Any]) -> dict[str, Any]:
    """번호마다 적은 답을 나란히 편다 — {"1": {…, "2": {…}}} 처럼 괄호를 늦게 닫으면 둘째부터의 답을 모두 잃는다."""
    out = dict(answer)
    for key in list(answer):
        head, number = re.fullmatch(r"(\D*)(\d+)", key).groups() if re.fullmatch(r"\D*\d+", key) else ("", "")
        while number:
            here, after = out[key], f"{head}{int(number) + 1}"
            if not isinstance(here, dict) or not isinstance(here.get(after), dict) or after in out:
                break
            # 둘째 답 안에 셋째가 들었을 수도, 첫째 안에 나란히 들었을 수도 있다
            inner = [k for k in here if re.fullmatch(rf"{re.escape(head)}\d+", k) and isinstance(here[k], dict)]
            out[key] = {k: v for k, v in here.items() if k not in inner}
            out.update({k: here[k] for k in inner if k not in out})
            key, number = after, str(int(number) + 1)
    return out


class DataDiagnosisAgent(ToolUsingAgent):
    """자료가 무엇인지 파악하고, 애매한 것을 스스로 정하고, 분석할 수 있는지 판정한다."""

    model_name = "claude-sonnet-4-6"
    uses_db_session = True  # Job 의 타깃 저장, 과거 사례 검색·저장
    gate_code = "G1"
    max_steps = 3  # 자유 조사는 두 걸음 + 마지막 답 고치기 한 번 — 정해진 단계가 먼저 보고, 조사는 따로 볼 것만 본다

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._reading = ReadOnce()  # AI 에게 보인 표 설명 — 같은 것을 두 번 읽히지 않는다
        self.reads_table_first = False  # 표를 따로 먼저 읽히고 질문만 보낸다(세부 단계 진행기가 켠다)
        self._read: dict[str, ReadOnce] = {}  # 규칙 글마다 읽힌 표 설명
        self._clock = Clock()
        self._answer_tokens = 0  # 지금 묻는 답의 가장 긴 길이
        self._sent: set[str] = set()  # 이번 차례에 AI 에게 보낸 글 — 다시 보낸 것은 시간에 세지 않는다

    def _answer_limit_sec(self) -> float:
        """멈춘 답을 끝없이 기다리지 않는다 — 이만큼 지나면 끊고 다시 묻는다."""
        return seconds_to_wait(self._answer_tokens)

    async def __call__(self, state: PipelineState) -> PipelineState:
        async with self.log_agent_run(state):
            self._clock, self._sent = Clock(), set()
            problem = _input_problem(state)
            if problem:
                return state.with_update(error=problem, next_agent="error_recovery")
            previous = saved_diagnosis(state)
            if not previous.get("passed"):  # 1단계 전체에 시계는 하나 — 사람의 답을 듣고 다시 볼 때도 이어서 센다
                self._clock = Clock.resume_clock(previous.get("clock"))
            if (previous.get("plan") or {}).get("rename"):  # 진단은 원래 열 이름으로 — 뒤 단계가 바꾼 이름을 되돌린다
                state = state.with_update(target_column=convert_to_original_name(previous["plan"], state.target_column))
            choice = ((state.gate_responses or {}).get(self.gate_code) or {}).get("user_choice")
            picked = read_picked_topic(choice, previous)
            if self._has_already_passed(state, previous, picked, answered=choice is not None):
                # 이미 통과한 진단 — 그대로 지나간다. 자료에 없는 열이 타깃으로 들어와 있으면 확정한 타깃으로 되돌린다
                return state.with_update(
                    target_column=convert_to_new_name(previous["plan"], previous["plan"]["target"]),
                    user_intent=(previous.get("topic") or {}).get("title"),
                    current_gate=None, re_loop_count=0,
                )  # fmt: skip
            moves = 0
            while True:
                try:
                    return await self._diagnose_file(state, previous, picked)
                except OtherTableError as e:  # 다른 표는 다른 자료다 — 앞 표에 준 답과 주제는 쓰지 않는다
                    moves, settled = moves + 1, (previous.get("plan") or {}).get("target")
                    previous = {"decided": {"sheet": e.picked}, "notes": e.notes.as_dict(), "waiting_table": True,
                                "round": previous.get("round"), "table_settled": moves >= MAX_MOVES}  # fmt: skip
                    state, picked = _without_answers(state, settled), None
                    self._reading = ReadOnce()  # 앞 표의 설명이 남으면 두 표를 섞어 본다

    def _has_already_passed(
        self, state: PipelineState, previous: dict[str, Any], picked: Topic | None, *, answered: bool
    ) -> bool:
        answers, target, _ = merge_answers(state, previous)
        settled = (previous.get("plan") or {}).get("target")
        if previous.get("passed") != make_diagnosis_fingerprint(state.file_id, answers, target or settled) or picked:
            return False
        if not (state.data_profile and looked_into(previous.get("agent"))):
            return False
        # 늦게 적은 글은 1단계로 돌아와 다시 진단할 때만 반영한다 — 뒤 단계를 이어 갈 때 1단계가 다시 돌지 않는다
        now = load_notes(state.job_id) if answered else PersonNotes()
        return not (now.text and now.version > read_notes(previous.get("notes")).version)

    async def _diagnose_file(
        self, state: PipelineState, previous: dict[str, Any], picked: Topic | None, opened: Checkup | None = None
    ) -> PipelineState:
        """opened: 방금 같은 표를 열어 본 진단 — 표를 다시 읽거나 이미 한 점검을 다시 하지 않는다."""
        answers, target, target_changed = merge_answers(state, previous)
        settled = (previous.get("plan") or {}).get("target")
        run = Checkup(state, previous, _first_notes(state, previous), LiveScreen(state.job_id, previous.get("scenes")))
        run.notes = run.get_person_notes() if not previous.get("columns") else run.notes
        run.picked = picked
        try:
            if opened:
                run.df, run.info, run.table_by_ai = opened.df, opened.info, opened.table_by_ai
                run.pii, run.memo = opened.pii, opened.memo
            else:
                run.df, run.info, run.table_by_ai = await self._open_table(state, answers, previous, run.notes.text)
        except TableReadError as e:
            return self._stop_for_person(run, unreadable_report(str(e), e.file))
        except Exception as e:  # noqa: BLE001 — 파일 저장소 오류 등 자료 탓이 아닌 실패
            return state.with_update(error=f"file load failed: {e}", next_agent="error_recovery")

        waited = bool(previous.get("waiting_table"))  # 앞 차례에는 어느 표인지만 물었다
        # 합친 표는 기준 표가 같으면 같은 자료다 — 붙인 표가 늘어도 앞에서 받은 답을 이어 쓴다
        moved = bool(previous) and not waited and base_of(previous.get("sheet")) != base_of(run.info.get("sheet"))
        if moved:  # 다른 표는 다른 자료다 — 앞 표의 답을 쓰지 않는다
            answers, target, target_changed = {"sheet": run.info.get("sheet")}, None, False
            run.screen.clear_scenes()
        elif (
            target is None
            and settled in (previous.get("target_options") or [])
            and not _is_target_chosen_by_ai(state, previous)
        ):
            target = settled  # 올릴 때 고른 타깃은, 뒤늦게 연결된 AI 가 바꾸지 못한다
        run.answers, run.target = answers, target
        run.formers = [] if moved else list((previous.get("plan") or {}).get("former_targets") or [])
        if target_changed and settled and settled != target and not moved:
            run.formers = list(dict.fromkeys([*run.formers, settled]))
        if not opened:  # 이것을 알기 전에는 화면에 아무것도 내보내지 않는다
            run.pii = await asyncio.to_thread(find_pii_columns, run.df)
        if not moved:
            run.agent_part, run.known = previous.get("agent"), previous.get("understood")
            run.looked_for = previous.get("looked_for")
            run.again = list_answers_to_ask_again(previous, answers)
            run.known = apply_person_answers(run.known, answers)
        if run.agent_part:  # 앞 차례에 연결이 끊겨 정하지 못한 것은 이번에 이어서 정한다
            run.agent_part = {k: v for k, v in run.agent_part.items() if k != "cut"}
        if target and run.looked_for and target != run.looked_for and looked_into(run.agent_part):
            target_changed = True  # 앞 차례에 바꿨지만 답 때문에 멈춰, 새 열로는 아직 조사하지 못했다
        unfinished = not looked_into(run.agent_part) or not target and _is_target_uninvestigated(previous, run)
        if not moved:
            run.decided = keep_valid_decisions(previous, answers, target_changed=target_changed, look_again=unfinished)
        if run.table_by_ai and "sheet" not in answers:
            run.decided["sheet"] = run.table_by_ai
        self._take_answer(run)
        if not run.screen.scenes:
            run.screen.show_scene(partial(open_scene, run.df, run.info, Masker(run.pii)), 0.02)
        if (
            picked
            and not moved
            and not unfinished
            and not target_changed
            and _has_same_answers(previous, answers, target)
        ):
            run.report = _as_judged(previous)  # 주제만 골랐다 — 판정이 달라질 것이 없다
        else:
            await run.judge_now()
        settled_already = run.report["stopped_by_answer"] or run.report["verdict"]["level"] == "reject"
        await asyncio.to_thread(self._show_first_look, run)
        if settled_already and (unfinished or target_changed):
            # 자격 미달이거나 사람의 답으로 이미 멈췄다 — 몇 분 걸리는 조사를 해도 결과가 바뀌지 않는다
            return self._stop_for_person(run)
        if run.report.get("waiting_table"):
            return self._stop_for_person(run)

        if picked and not (unfinished or target_changed):
            picked, changed = await self._settle_topic(run, picked)
            if changed is not None:  # 주제가 다른 열을 맞히는 일이다 — 그 열을 고른 것으로 보고 다시 본다
                return await self._diagnose_file(changed, previous, picked, run)
            if picked is None:
                return self._stop_for_person(run)

        if not await self._find_meanings(run):
            run.agent_part = {**run.agent_part, "cut": True} if run.agent_part else no_investigation("offline")
            await run.judge_now()
            self._forget_guess_before_looking(run)
            return self._stop_for_person(run)
        look = unfinished or target_changed
        if not look and not moved:
            await self._look_at_new_meanings(run, list_changed_meanings(previous, answers))
        if target_changed:
            run.screen.drop_target()
        for _ in range(MAX_LOOKS):
            earlier = run.agent_part if look and looked_into(run.agent_part) else None
            if look and not await self._settle_and_investigate(run, earlier):
                return self._stop_for_person(run, before_ai=True)
            cut = looked_into(run.agent_part) and await self._settle_rest(run)
            now = run.report["plan"]["target"]
            if cut or not looked_into(run.agent_part) or not run.voted_again or now in (None, run.looked_for):
                break
            target_changed, look = True, True  # 적어 준 글 때문에 맞힐 열이 바뀌었다 — 새 열로 다시 조사한다
            if run.looked_for:  # 앞서 결과로 본 열은 새 맞힐 열과 함께 정해지는 값일 수 있다
                run.formers = list(dict.fromkeys([*run.formers, run.looked_for]))
            run.voted_again = False
            run.screen.drop_target()
            vote = run.decided.get("target")
            run.decided = keep_valid_decisions(_convert_to_previous(run), run.answers, target_changed=True)
            run.decided.update({"target": vote} if vote else {})
            await run.judge_now()

        remember_target_answers(run.report, previous)
        # 주제 팝업에서 '분야가 맞아요'를 누른 분야 — 그 분야 글 그대로 남겨, 분야가 바뀌면 다시 확인받는다
        run.report["domain_ok"] = (picked or {}).get("domain_ok") or previous.get("domain_ok") or ""
        self._forget_guess_before_looking(run)
        carried = target_changed and run.target and show_carried(run.report)
        now = run.report["plan"]["target"]
        if carried or run.report["verdict"]["level"] in ("hold", "reject"):
            return self._stop_for_person(run)
        topic = picked or _still_fits(previous, now)
        if topic is None or topic["target"] != now:  # 주제는 확정된 열의 이야기여야 한다 — 보고서의 제목이 된다
            await self._offer_topics(run)
            if topic:
                run.report["topic_problem"] = _note_topic_mismatch(topic, now)
            return self._stop_for_person(run)
        return await self._pass_to_next_stage(run, topic)

    @staticmethod
    def _take_answer(run: Checkup) -> None:
        """'어떤 자료인가요?' 의 답은 적어 준 글로 읽는다. 처음 듣는 답이면 열의 뜻부터 다시 파악한다."""
        said = run.answers.get(ABOUT_DATA)
        run.told = clean_note(clean_meaning(said, LONGEST_ABOUT)) if said != UNKNOWN else ""
        if not run.told or run.told in run.notes.about:
            return
        run.notes = _add_answer_to_notes(run.notes, run.told)
        about = (run.known or {}).get("about") or {}
        if run.known and run.told == clean_note(clean_meaning(about.get("what"), LONGEST_ABOUT)):
            run.known = {**run.known, "guessed": []}  # 짐작이 맞았다 — 그 짐작으로 읽은 열의 뜻을 다시 묻지 않는다
            return
        run.known = None
        run.voted_again = "target" in run.decided
        run.decided = {k: v for k, v in run.decided.items() if k not in ("target", "purpose")}

    @staticmethod
    def _forget_guess_before_looking(run: Checkup) -> None:
        """AI 가 아직 조사하지 못했다 — 이름으로 짐작했을 뿐인 열을 보이지 않는다."""
        if not run.target and not looked_into(run.agent_part) and not (run.decided.get("target") or {}).get("value"):
            forget_guess(run.report)

    # ------------------------------------------------------------------
    # 파악하기 — 무슨 자료이고 열마다 무슨 뜻인지
    # ------------------------------------------------------------------
    async def _find_meanings(self, run: Checkup) -> bool:
        """모든 열의 뜻을 파악한다. 도중에 연결이 끊기면 거짓 — 안 것은 남아 다음에 이어서 한다."""
        names = [c["name"] for c in run.report["columns"]]
        self._clock.step = "S6"
        if is_complete(run.known, names):
            return True
        run.screen.say_progress("어떤 자료인지 알아보는 중")
        goal = run.notes.goal

        def show_known(known: dict[str, Any]) -> None:
            done = len(known["columns"]) / max(1, len(names))
            run.screen.show_scene(partial(meaning_scene, run.report, known, finished=False), 0.05 + 0.25 * done)

        run.known = await find_column_meanings(
            self._ask_model, run.report, run.get_masker(), run.get_person_notes, run.known, show_known, self._clock
        )
        if not is_complete(run.known, names):
            self.logger.warning("diagnosis_meanings_failed", error=run.known.get("error"))
            return False
        now = run.get_person_notes()  # 한 번만 읽는다 — 두 번 읽는 사이에 온 글을 본 것으로 치지 않는다
        if run.known["notes"] >= now.version:
            run.notes = now  # 처음부터 이 글을 보고 파악했다
        run.known = apply_person_answers(run.known, run.answers)
        self._show_meanings(run)
        if run.agent_part or run.notes.goal != goal:
            await run.judge_now()
        else:  # 조사하기 전에는 뜻이 판정을 바꾸지 않는다
            run.report["understood"] = run.known
        return True

    async def _catch_up(self, run: Checkup) -> None:
        """글을 새로 적었으면 그 글로 달라질 것만 다시 본다. 연결이 끊기면 오류를 올린다(글은 다음에 다시 읽는다)."""
        now = run.get_person_notes()
        if now.version <= run.notes.version:
            return
        run.unclear = False  # 적을 것이 없다는 것도 답이다
        if not now.text or now.text == run.notes.text:
            run.notes = now
            return
        if run.table_by_ai and len(run.info.get("tables") or []) > 1 and not run.previous.get("table_settled"):
            again = await choose_table(self._ask_model, run.info, now.text)
            if again["value"] not in (None, base_of(run.info.get("sheet"))):
                raise OtherTableError(again, now)
        if run.known:
            self._clock.step = "S6"
            run.known = await revise_and_ask_unknown(
                self._ask_model, run.report, run.get_masker(), run.get_person_notes, run.known, self._clock
            )
            self._show_meanings(run)
        run.notes = now
        if not run.target:  # 사람이 고른 열은 글이 바꾸지 못한다
            run.voted_again = run.voted_again or "target" in run.decided
            run.decided = {k: v for k, v in run.decided.items() if k not in ("target", "purpose")}
        await run.judge_now()

    # ------------------------------------------------------------------
    # 사람에게 묻기 전에 스스로 정하기
    # ------------------------------------------------------------------
    async def _settle_questions(self, run: Checkup, *, before: bool) -> bool:
        """질문을 차례대로 AI 가 정하고 다시 판정한다. 도중에 연결이 끊겼으면 참."""

        def tell_progress(done: int, total: int) -> None:
            run.screen.say_progress(f"애매한 것을 정하는 중 ({total:,}개 중 {done:,}개)")

        for _ in range(MAX_TURNS):  # 앞의 답이 뒤의 질문을 바꾼다
            try:
                await self._catch_up(run)
                known = bool(run.target or (run.decided.get("target") or {}).get("value"))
                questions = next_questions(run.report, run.decided, before=before, target_set=known)
                if not questions:
                    return False
                run.screen.say_progress("애매한 것을 정하는 중")
                new = await decide_questions(
                    self._ask_model, run.report, questions, run.get_masker(), run.notes.text, tell_progress, self._clock
                )
            except OtherTableError:
                raise
            except Exception as e:  # noqa: BLE001 — 남은 질문은 정하지 않은 채로 두고 보류한다
                self.logger.warning("diagnosis_decisions_failed", error=f"{type(e).__name__}: {e}"[:200])
                return True
            run.report, new = await asyncio.to_thread(_judge_with, run, new)
            run.decided = {**run.decided, **new}
            run.steps.append(step_for_decisions(questions, run.report, new))
            self._show_decisions(run)
            if before and _must_ask_first(run.report, run.decided):  # 사람의 답이 뒤의 질문을 바꾼다
                return False
        return False

    async def _settle_rest(self, run: Checkup) -> bool:
        """조사한 뒤에 남은 것을 정한다. 연결이 끊겼으면 참."""
        cut = await self._settle_questions(run, before=False)
        if cut:
            run.agent_part["cut"] = True
            await run.judge_now()
        run.agent_part["steps"] = [*(s for s in run.agent_part["steps"] if s not in run.steps), *run.steps]
        run.report["agent"] = {
            **with_understanding(run.agent_part, run.known),
            "calls": self._clock.calls, "used": round(self._clock.used),
        }  # fmt: skip
        return cut

    async def _settle_and_investigate(self, run: Checkup, earlier: dict[str, Any] | None) -> bool:
        """조사 전에 정할 것을 정하고 조사한다. 사람의 답부터 받아야 하면 거짓."""
        await self._ask_what_it_is(run, every=True)
        if isinstance(run.unclear, list):  # 무슨 자료인지부터 확인받는다 — 짐작한 분야로 조사하면 헛걸음이다
            return False
        if run.unclear and _must_ask_first(run.report, run.decided):
            return False
        await self._settle_questions(run, before=True)
        await self._doubt_target(run)
        await self._ask_what_it_is(run)
        if _must_ask_first(run.report, run.decided):  # 답에 따라 조사할 표가 달라지는데 AI 도 정하지 못했다
            return False
        if not run.target and (run.decided.get("target") or {}).get("nothing"):
            self._forget_guess_before_looking(run)  # 맞힐 결과가 없는 자료다 — 무엇을 조사할지부터 사람이 정한다
            return False
        self._show_target(run)
        chosen = run.target or (run.decided.get("target") or {}).get("value")
        looked = await self._investigate_table(run, chosen, earlier)
        run.agent_part = join_agent_parts(run.agent_part, looked)  # 이번에 못 마쳤으면 상태도 '못 마침'이 되어 보류된다
        await run.judge_now()
        new = settle_target(run.decided, run.report, run.agent_part["report"])
        if new:
            run.report, new = await asyncio.to_thread(_judge_with, run, new)
            run.decided = {**run.decided, **new}
        if looked_into(looked):
            run.looked_for = run.report["plan"]["target"]
        return True

    async def _doubt_target(self, run: Checkup) -> None:
        """AI 가 고른 맞힐 열이 계산과 어긋나면 한 번 더 따진다."""
        self._clock.step = "S8"
        for _ in range(2):  # 바꾼 열도 같은 눈으로 본다
            vote = (run.decided.get("target") or {}).get("value")
            doubts = [] if run.target or not vote or vote in run.doubted else target_doubts(run.report)
            if not doubts:
                break
            run.doubted.add(vote)
            run.screen.say_progress("맞힐 값을 한 번 더 따져 보는 중")
            try:
                new = await recheck_target(self._ask_model, run.report, run.get_masker(), run.notes.text, doubts)
            except Exception as e:  # noqa: BLE001 — 다시 따지지 못하면 계산의 의심이 남은 채로 두지 않고 사람에게 묻는다
                self.logger.warning("diagnosis_decisions_failed", error=f"{type(e).__name__}: {e}"[:200])
                new = {"value": None, "why": KEPT.format(vote, doubts[0]), "seen": [vote], "close": True}
            run.decided = {
                **keep_valid_decisions(_convert_to_previous(run), run.answers, target_changed=True),
                "target": new,
            }
            await run.judge_now()
            await self._settle_questions(run, before=True)

    async def _ask_what_it_is(self, run: Checkup, *, every: bool = False) -> None:
        """실마리가 없는 자료면 무슨 자료인지 묻게 한다. every: 모든 열이 그렇다 — 맞힐 열을 고르게 할 것도 없다."""
        self._clock.step = "S6"
        if run.unclear:
            return
        guessed = (run.known or {}).get("guessed") or []
        if guessed and not run.target and not run.notes.text and ABOUT_DATA not in run.answers:
            run.unclear = list(guessed)  # 짐작한 분야를 보기로 보이고 묻는다
            await run.judge_now()
            return
        if not _has_no_clue(run):
            return
        if every and len(find_silent(run.report["columns"])) < len(run.report["columns"]):
            return
        run.unclear = True
        await run.judge_now()
        await self._settle_questions(run, before=True)

    async def _open_table(
        self, state: PipelineState, answers: dict[str, Any], previous: dict[str, Any], asked: str
    ) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
        """분석할 표를 연다. 파일에 표가 여럿이면 AI 가 먼저 고른다. (표, 읽은 기록, AI 가 고른 표)."""
        self._clock.step = "S1"
        by_ai = (previous.get("decided") or {}).get("sheet")
        sheet = answers.get("sheet") or (by_ai or {}).get("value")
        df, info = await asyncio.to_thread(load_raw_table, state, sheet)
        if sheet is None and (info.get("table_question") or {}).get("must"):
            by_ai = await self._pick_table(info, asked)
            if by_ai["value"] not in (None, info["sheet"]):
                df, info = await asyncio.to_thread(load_raw_table, state, by_ai["value"])
            elif by_ai["value"] is not None and info.get("columns_unchecked"):
                try:  # AI 가 열이 너무 많은 표를 그대로 골랐다 — 사람에게 다른 표를 고르게 한다
                    table_size.check_columns(df, TableReadError)
                except TableReadError as e:
                    by_ai = {"value": None, "why": str(e)}
        if info.get("combine_offers"):  # 함께 올린 파일 — 사람이 잇기로 한 표를 합친 표로 다시 연다
            recipe = recipe_from(base_of(info["sheet"]), info["combine_offers"], answers)
            if len(recipe["stack"]) > 1 or recipe["join"]:
                wanted = combine_name(recipe)
                if wanted != info["sheet"]:
                    df, info = await asyncio.to_thread(load_raw_table, state, wanted)
        return df, info, by_ai

    async def _pick_table(self, info: dict[str, Any], asked: str) -> dict[str, Any]:
        """파일에 표가 여럿일 때 어느 표를 볼지."""
        try:
            return await choose_table(self._ask_model, info, asked)
        except Exception as e:  # noqa: BLE001 — 연결이 안 되면 사람에게 묻는다
            self.logger.warning("diagnosis_decisions_failed", error=f"{type(e).__name__}: {e}"[:200])
            return {"value": None, "why": "AI 에게 연결하지 못해 고르지 못했습니다."}

    async def _english_names(
        self, report: dict[str, Any], done: dict[str, Any] | None = None, *, must: bool = False
    ) -> dict[str, str]:
        """모든 열의 새 이름. 영어 이름은 규칙으로, 한글 등은 1단계가 파악한 뜻을 보고 AI 가 영어로 옮긴다.

        done: 앞서 옮긴 것 {열: [그때의 뜻, 영어 이름]}. 뜻이 그대로면 다시 묻지 않는다.
        옮긴 것은 report["english"] 에 남긴다. must: 답을 받지 못하면 로마자로 대신하지 않고 오류를 올린다.
        """
        self._clock.step = "S13"
        names = [c["name"] for c in report["columns"]]
        known = (report.get("understood") or {}).get("columns") or {}
        told = report["plan"].get("meanings") or {}
        meanings = {n: told.get(n) or (known.get(n) or {}).get("meaning") or "" for n in names}
        kept = {n: v for n, v in (done or {}).items() if n in meanings and v[0] == meanings[n]}
        need = [n for n in names if make_ascii_name(n) is None and n not in kept]
        for start in range(0, len(need), _NAMES_AT_ONCE):
            part = need[start : start + _NAMES_AT_ONCE]
            lines = "\n".join(f"{i}) {n}: {meanings[n]}" for i, n in enumerate(part, 1))
            try:
                said = await self._ask_model(ENGLISH_NAMES, f"[열 이름: 뜻]\n{lines}", 24 * len(part) + 120)
            except Exception as e:  # noqa: BLE001 — must 가 아니면 옮기지 못한 이름은 소리 나는 대로 로마자로 적는다
                self.logger.warning("english_names_failed", error=f"{type(e).__name__}: {e}"[:200])
                if must:
                    raise
                said = {}
            # 번호 대신 이름으로 답하기도 한다. '2' 라는 열이 있을 수 있어 번호를 먼저 본다
            by_name = {n: said.get(str(i), said.get(n)) for i, n in enumerate(part, 1)}
            kept.update({n: [meanings[n], new] for n, new in by_name.items() if isinstance(new, str)})
        report["english"] = kept
        return build_rename(names, {n: v[1] for n, v in kept.items()})

    async def _ask_once(
        self, system: str, prompt: str, *, max_tokens: int, earlier: Sequence[tuple[str, str]] = ()
    ) -> str:
        """모델에 한 번 묻고, 보낸 글과 받은 답의 길이만큼 어림 시간을 쓴다.

        같은 글을 다시 보내는 것(시간 초과 뒤 한 번 더)은 세지 않는다 — 기계 사정으로 생긴 일이 판단을 바꾸지 않게.
        저장해 둔 답을 받아도 같은 만큼 센다.
        """
        self._answer_tokens = max_tokens
        sent = "\n".join([system, *(f"{a}\n{b}" for a, b in earlier), prompt])
        first = sent not in self._sent
        self._sent.add(sent)
        try:
            text = await super()._ask_once(system, prompt, max_tokens=max_tokens, earlier=earlier)
        except Exception:
            if first:
                self._clock.spend_time(sent)
            raise
        if first:
            self._clock.spend_time(sent, text)
            # 실제 토큰 수(ollama_timing)와 견줘 어림식을 맞출 때 쓴다
            self.logger.info(
                "diagnosis_time_estimate",
                sent_tokens=round(count_tokens(sent)),
                answer_tokens=round(count_tokens(text)),
                used=round(self._clock.used, 1),
            )
        return text

    async def _ask_model(self, rules: str, question: str, max_tokens: int) -> dict[str, Any]:
        """JSON 으로 답하는 짧은 질문 하나. 잠깐의 오류는 한 번만 다시 해 본다.

        답이 길어 잘렸거나 모양이 깨졌으면 빈 답으로 넘기지 않고, 답의 모양을 일러 주며 자리를 두 배로 늘려 다시 묻는다.
        그래도 읽을 수 없으면 UnreadableAnswerError 를 올린다.
        """
        first = self.reads_table_first
        listed = split_table(question)[1]
        count = count_items(listed)
        question = question[: len(question) - len(listed)] + fit_example(listed, count)
        count = count if asks_by_number(rules, listed) else 0
        question = mask_text(
            question if first else self._reading.arrange_question(question.replace(SAME_SO_FAR, "\n\n"))
        )
        for attempt in (1, 2):
            try:
                earlier, asked = await self._table_read(rules, question) if first else ((), question)
                text = await self._ask_once(rules, asked, max_tokens=max_tokens, earlier=earlier)
                if not is_cut(text):
                    said = self._parse_json_object(text)
                else:  # 처음이면 답의 모양을 일러 주고 다시 묻는다. 또 잘리면 다 적은 것만 읽는다
                    said = read_cut_answer(text, count) if attempt == 2 else None
                if said is None:
                    max_tokens *= 2
                    question += ask_shorter(count)
                    raise UnreadableAnswerError(f"{len(text)}자")
                return flatten_numbered_answers(said)
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise
        return {}

    def read_afresh(self) -> None:
        """다음 물음 앞에서 표 설명을 처음부터 새로 읽힌다. 덧붙여 읽힌 것이 쌓이면 앞의 틀린 짐작도 함께 보인다."""
        self._read.clear()

    async def _table_read(self, rules: str, question: str) -> tuple[Sequence[tuple[str, str]], str]:
        """질문 앞의 표 설명을 먼저 읽힌다. (읽힌 말과 들은 답, 표 설명을 뺀 질문)."""
        table, rest = split_table(question)
        if not table:
            return (), question
        read = self._read.setdefault(rules, ReadOnce())
        if text := read.get_unread_text(table):
            try:
                read.turns.append((text, await self._ask_once(rules, text, max_tokens=16, earlier=tuple(read.turns))))
            except BaseException:  # 사람이 멈춰 끊긴 것(CancelledError)도 읽지 못한 것이다
                self._read.pop(rules, None)  # 읽었는지 모른다. 다음에 처음부터 다시 읽힌다
                raise
        instruction, rest = split_instruction(rest)
        if not instruction:
            return tuple(read.turns), rest
        # 묶음마다 지시를 다시 읽지 않게, 지시까지 읽힌 자리에서 갈라진다(613토큰을 다시 읽으면 6초)
        ask, key = f"{instruction}\n{HEARD}", (len(read.turns), instruction)
        if key not in read.instructions:
            read.instructions[key] = await self._ask_once(rules, ask, max_tokens=16, earlier=tuple(read.turns))
        return (*read.turns, (ask, read.instructions[key])), rest

    # ------------------------------------------------------------------
    # 조사 — 에이전트가 스스로 하는 부분
    # ------------------------------------------------------------------
    async def _investigate_table(
        self, run: Checkup, chosen: str | None, earlier: dict[str, Any] | None
    ) -> dict[str, Any]:
        self._clock.step = "S11"  # 조사는 결과 뒤 값과 의심스러운 열을 직접 들여다본다
        meanings, masker = run.report["plan"].get("meanings"), run.get_masker()
        with use_meanings(meanings):  # 사람이 알려 준 뜻으로 열 이름을 읽는다
            kit = await asyncio.to_thread(
                DiagnosisTools, run.df, run.info, run.report, masker, self._search_past_cases, run.memo
            )
        try:
            with use_meanings(meanings):
                return await self._look_around(run, masker, chosen, earlier, kit)
        except Exception as e:  # noqa: BLE001 — 조사가 어떻게 끝나든 계산으로 한 진단은 남아야 한다
            self.logger.warning("diagnosis_investigation_failed", error=f"{type(e).__name__}: {e}"[:200])
            return build_agent_part("failed", run.steps, {}, kit, run.report)

    async def _look_around(
        self, run: Checkup, masker: Masker, chosen: str | None, earlier: dict[str, Any] | None, kit: DiagnosisTools
    ) -> dict[str, Any]:
        report, told = run.report, run.notes.version
        run.screen.say_progress("의심스러운 곳을 조사하는 중")

        def show_record(record: dict[str, Any]) -> None:
            run.steps.append({**step_for_screen(record), "target": chosen or ""})
            self._show_look(run, record, kit, masker)

        def get_news() -> str:
            nonlocal told
            now = run.get_person_notes()
            if now.version <= told:
                return ""
            told = now.version
            return f"자료를 올린 사람이 방금 알려 주었습니다: {now.text}" if now.text else ""

        def check_answer(answer: dict[str, Any]) -> list[str]:
            problems = []
            names = set(kit.facts)
            if not kit.looked:
                problems.append(
                    "도구로 확인한 것이 없습니다. 열을 살펴보고 정답이 새는 열이 있는지 확인한 뒤에 마치세요"
                )
            late = answer.get("late_columns")
            readable = isinstance(late, list) and all(set(read_late_columns([x])) & names for x in late)
            if not readable:
                problems.append(
                    'late_columns 는 [{"column": "실제 열 이름", "why": "이유"}] 모양입니다. 없으면 [] 로 적으세요'
                )
            options = [*list_outcome_options(report, run.notes.text), *([chosen] if chosen else [])]
            if answer.get("target") and str(answer["target"]) not in options:
                problems.append(f"target 은 다음 중에서 고르거나 null: {options[:40]}")
            return problems

        goal = GOAL
        if chosen in report["target_options"]:
            goal += f"\n예측할 열은 이미 '{chosen}' (으)로 정해졌습니다. target 에는 이 열을 적습니다."
        if earlier:
            goal += "\n예측할 열이 바뀌어 다시 하는 조사입니다. 새 타깃에서 정답이 새는 열이 있는지 중심으로 봅니다."
        found: Investigation = await self.investigate(
            goal=goal,
            briefing=write_briefing(report, run.notes.text),
            tools=kit.list_tools(),
            finish=FINISH,
            check=check_answer,
            on_step=show_record,
            clean=lambda text: mask_text(self._reading.arrange_question(text)),
            news=get_news,
            shared=(JUDGE_RULES, add_table_text(describe_table(report, masker, run.notes.text), "")),
        )
        if found.status != "offline" and found.result:
            run.known = apply_corrections(
                run.known, found.result.get("fixed_meanings"), found.result.get("fixed_about"),
                told=bool(run.notes.about),
            )  # fmt: skip
            found.result["possible_range"] = await self._ask_ranges(run)
            if not found.result["possible_range"] and write_range_question(run.report, meanings_of(run.known)):
                kit.add_caution(_RANGE_SKIPPED, [])  # 못 따진 것은 따졌다고 넘기지 않는다
        self._run_payload_extra["diagnosis"] = {"status": found.status, "steps": len(found.trace), "calls": found.calls}
        return build_agent_part(found.status, list(run.steps), found.result, kit, report)

    async def _look_at_new_meanings(self, run: Checkup, columns: list[str]) -> None:
        """사람이 다른 뜻을 적은 열은 그 뜻에 비추어 있을 수 없는 값인지 다시 따진다. 나머지는 다시 보지 않는다."""
        if not columns or not looked_into(run.agent_part):
            return
        said = [q for q in read_ranges(await self._ask_ranges(run, columns)) if q["column"] in columns]
        kept = [q for q in run.agent_part.get("questions") or [] if q["doubt"] != "range" or q["column"] not in columns]
        notes = [n for n in run.agent_part.get("cautions") or [] if n["text"] != _MEANING_SKIPPED]
        if not said and write_range_question(run.report, meanings_of(run.known), columns):
            notes.append({"step": 4, "text": _MEANING_SKIPPED, "columns": columns})  # 못 따진 것은 못 따졌다고 남긴다
        run.agent_part = {**run.agent_part, "questions": [*kept, *said], "cautions": notes}
        await run.judge_now()

    async def _ask_ranges(self, run: Checkup, only: Sequence[str] | None = None) -> dict[str, Any]:
        """열의 뜻으로 보아 있을 수 있는 값의 범위. 벗어난 값은 바로 지우지 않고 어떻게 할지 따로 정한다."""
        self._clock.step = "S10"
        question = write_range_question(run.report, meanings_of(run.known), only)
        if not question:
            return {}
        run.screen.say_progress("있을 수 있는 값인지 따져 보는 중")
        try:
            return await self._ask_model(RANGE_RULES, question, 1500)
        except Exception as e:  # noqa: BLE001 — 범위를 듣지 못해도 조사한 것은 남아야 한다
            self.logger.warning("diagnosis_ranges_failed", error=str(e)[:200])
            return {}

    async def _search_past_cases(self, query: str) -> list[dict[str, Any]]:
        if self.session is None:
            return []
        from ada.memory.rag import KBRAG

        return await KBRAG(self.session).search_datasets(query)

    # ------------------------------------------------------------------
    # 주제 — 다음 단계로 가기 전에 사람이 고른다
    # ------------------------------------------------------------------
    async def _offer_topics(self, run: Checkup, unfit: str | None = None) -> None:
        """이 자료로 할 만한 주제 셋을 권한다. 맞힐 열과 적어 준 글이 그대로면 앞에서 권한 것을 쓴다.

        unfit: 분석할 수 없다고 확인된 열 — 그 열의 주제는 더 권하지 않는다.
        """
        # 모든 판정이 끝난 뒤의 첫 일(S13)
        await self._english_names(run.report, run.report.get("english") or run.previous.get("english"))
        self._clock.step = "S15"
        now, before = run.report["plan"]["target"], run.previous
        basis = {"target": now, "notes": run.notes.version}
        topics = before.get("topics") if before.get("topics_for") == basis else None
        if topics:  # 지난번 '두 열 가운데 고르기' 보기 칸은 그 질문과 함께만 보인다 — 다시 쓸 때는 빼고 채운다
            topics = fill_topics([t for t in topics if t.get("by") != "person"], run.report)
        if not topics:
            run.screen.say_progress("할 만한 주제를 고르는 중")
            topics = await suggest_topics(
                self._ask_model, run.report, run.get_masker(), run.notes, fixed=bool(run.target)
            )
        if unfit:
            topics = fill_topics([t for t in topics if t["target"] != unfit], run.report)
        run.report.update(topics=topics, topics_for=basis, waiting_topic=True)

    async def _can_use(self, run: Checkup, target: str) -> bool:
        """그 열을 맞히는 분석이 자격 미달이 아닌지 계산으로 확인한다."""
        decided = keep_valid_decisions(_convert_to_previous(run), run.answers, target_changed=True)
        answers = {k: v for k, v in run.answers.items() if k != "target"}
        trial = Checkup(run.state, run.previous, run.notes, run.screen, run.df, run.info, run.pii, answers,
                        agent_part=run.agent_part, known=run.known, memo=run.memo, again=run.again)  # fmt: skip
        report = await asyncio.to_thread(trial.judge_table, target, run.agent_part, decided)
        return report["verdict"]["level"] != "reject" and not report["stopped_by_answer"]

    async def _settle_topic(self, run: Checkup, picked: Topic) -> tuple[Topic | None, PipelineState | None]:
        """고른 주제가 맞힐 열을 정한다. (주제, 맞힐 열이 바뀐 상태).

        다룰 수 없는 주제면 까닭을 적고 주제를 다시 묻는다(주제가 None).
        """
        self._clock.step = "S15"
        now, problem, keep, unfit, choices = run.report["plan"]["target"], "", False, None, []
        if now is None:
            return picked, None
        keep_asked = picked.pop("keep", False) if picked["target"] is None else False
        # 두 열 가운데 골라야 할 때는 '그래도 진행'이 어느 열도 아닌 지금 열로 가지 않게 한다
        if keep_asked and not (run.previous.get("topic_problem") or {}).get("choose"):
            picked["target"] = now
        if picked["target"] is None:
            run.screen.say_progress("적어 주신 주제를 살펴보는 중")
            try:
                said = await read_topic(self._ask_model, run.report, run.get_masker(), run.notes, picked["title"])
                picked.update(target=said["target"], why=said["why"])
                choices = said.get("choices") or []
                problem, keep = ("" if said["target"] else said["why"] or "이 주제의 답이 될 열을 찾지 못했어요."), True
            except Exception as e:  # noqa: BLE001
                self.logger.warning("diagnosis_topic_failed", error=f"{type(e).__name__}: {e}"[:200])
                problem = "AI 에 연결하지 못해 주제를 확인하지 못했어요. 잠시 뒤 다시 눌러 주세요."
        if not problem and picked["target"] != now and not await self._can_use(run, picked["target"]):
            unfit = picked["target"]
            problem = f"이 주제는 ‘{unfit}’ 열을 맞혀야 하는데, 그 열로는 분석할 수 없어요."
        if problem:
            await self._offer_topics(run, unfit)
            if choices:  # 두 열 가운데 고르는 보기를 맨 앞에 둔다 — 고르면 번호로 돌아와 그 열로 정해진다
                run.report["topics"] = make_choice_topics(picked["title"], choices, run.report["topics"])
            own = picked["by"] == "person"
            run.report["topic_problem"] = {
                "title": picked["title"], "why": problem, "can_keep": keep and not choices, "own": own,
                "choose": bool(choices),
            }  # fmt: skip
            return None, None
        if picked["target"] == now:
            return picked, None
        responses = dict(run.state.gate_responses or {})
        saved = dict(responses.get(self.gate_code) or {})
        choice = saved.get("user_choice") if isinstance(saved.get("user_choice"), dict) else {}
        saved["user_choice"] = {"answers": {**(choice.get("answers") or {}), "target": picked["target"]}}
        return picked, run.state.with_update(gate_responses={**responses, self.gate_code: saved})

    # ------------------------------------------------------------------
    # 화면에 보이기
    # ------------------------------------------------------------------
    def _show_first_look(self, run: Checkup) -> None:
        """계산으로 본 것 — 크기, 빈칸, 튀는 값."""
        if not run.report["columns"] or run.screen.has_scene("odd"):
            return
        run.screen.show_scene(partial(size_scene, run.df, run.report, run.info), 0.03)
        run.screen.show_scene(partial(missing_scene, run.report), 0.04)
        run.screen.show_scene(lambda: odd_scene(_drop_summary_rows(run), run.report, run.get_masker()), 0.05)

    def _show_meanings(self, run: Checkup) -> None:
        run.screen.show_scene(partial(meaning_scene, run.report, run.known or {}, finished=True), 0.3)

    def _show_target(self, run: Checkup) -> None:
        found = run.report["target"] or {}
        known = ((run.known or {}).get("columns") or {}).get(found.get("name")) or {}
        why = (run.decided.get("target") or {}).get("why") or ""
        run.screen.show_scene(lambda: target_scene(_drop_summary_rows(run), run.report, known, why), 0.35)

    def _show_look(self, run: Checkup, record: dict[str, Any], kit: DiagnosisTools, masker: Masker) -> None:
        good = [a for a in record["actions"] if "error" not in a]
        if not good or not record["thought"]:
            return
        columns = [c for a in good for v in a["args"].values() for c in (v if isinstance(v, list) else [v])
                   if isinstance(c, str) and c in kit.facts]  # fmt: skip
        label = TOOL_LABEL.get(good[0]["tool"], "살펴보기")
        share = min(0.9, 0.35 + 0.55 * len(run.steps) / self.max_steps)
        run.screen.show_scene(
            partial(look_scene, len(run.steps), record["thought"], columns, kit.work, masker, label), share
        )  # fmt: skip

    def _show_decisions(self, run: Checkup) -> None:
        items = [
            {"title": q["title"], "answer": answer_label(q, q["answer"]), "why": q["ai_why"]}
            for q in run.report["questions"]
            if q["by"] == "ai" and q["blocking"] and q["kind"] != "text" and q["id"] != "target"
        ]
        if items:
            run.screen.show_scene(partial(decide_scene, items), 0.35)

    # ------------------------------------------------------------------
    # 판정과 다음 단계로 넘기기
    # ------------------------------------------------------------------
    def _finish_report(self, run: Checkup, report: dict[str, Any]) -> dict[str, Any]:
        """화면과 다음 단계가 읽을 것을 모두 적는다."""
        if run.previous.get("english"):  # 앞 차례에 옮긴 열 이름 — 질문이 새로 생겨 멈춰도 잃지 않는다
            report.setdefault("english", run.previous["english"])
        report.update(
            agent=report.get("agent") or run.agent_part, looked_for=run.looked_for, decided=run.decided,
            notes=run.notes.as_dict(), understood=run.known, sheet=run.info.get("sheet"), gate=self.gate_code,
            round=next_round(run.previous),
        )  # fmt: skip
        for key in ("topics", "topics_for"):  # 통과한 뒤에도 주제를 바꿀 수 있게 권한 것을 남긴다
            report.setdefault(key, run.previous.get(key))
        report["clock"] = self._clock.save_clock()
        report["step_log"] = build_step_log(report, self._step_extras(run, report))
        if report.get("ledger"):  # AI 가 읽은 뜻·훑어본 것을 장부 칸에 적는다(판정은 바꾸지 않는다)
            log_ = report["step_log"]
            seen = ((run.known or {}).get("columns") or {}) if isinstance(run.known, dict) else {}
            report["ledger"] = settle_ledger(
                report["ledger"],
                meanings={c: {"meaning": m.get("meaning"), "sure": m.get("state") == "sure",
                              "open": bool(m.get("open")) or m.get("state") == "unknown"}
                          for c, m in seen.items() if isinstance(m, dict)},
                scan={c: tuple(v) for c, v in ((run.decided or {}).get("future_cols") or {}).get("scan", {}).items()},
                shortened_steps=[x["step_id"] for x in log_ if x["status"] == "too_many"],
                skipped_steps=[x["step_id"] for x in log_ if x["status"] == "skipped"],
            )  # fmt: skip
        # 판정을 다 마치지 못한 단계를 '통과'로 덮지 않는다 — 화면보다 먼저
        unfinished = [x["name"] for x in list_unfinished_steps(report["step_log"])]
        if unfinished:
            why = (
                f"표·행·맞힐 값을 바꾸는 판단을 다 마치지 못한 단계가 있습니다: {', '.join(unfinished)}. "
                "단계별 진단에서 확인해 주세요."
            )
            _raise_to_caution(report, why)
        if report["columns"]:
            odd = list_far_values(_drop_summary_rows(run), report, run.get_masker())
            report["description"] = describe_data(report, odd)
            if report["target"] and report["target"].get("type"):
                self._show_target(run)
            run.screen.show_scene(partial(verdict_scene, report), 0.95)
        report["scenes"] = run.screen.scenes
        report["clock"] = self._clock.save_clock()  # 화면을 그린 시간까지 다음 차례가 이어서 센다
        return report

    def _step_extras(self, run: Checkup, report: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """단계마다 AI 에게 물은 횟수·어림 시간, 질문이 많아 줄인 일, 그리고 오지 못한 단계."""
        spent: dict[str, list[float]] = self._clock.by_step
        out: dict[str, dict[str, Any]] = {k: {"ai_calls": int(c), "elapsed_sec": s} for k, (c, s) in spent.items()}
        level = (report.get("verdict") or {}).get("level")
        if level in ("hold", "reject"):  # 멈춘 진단 — AI 가 한 번도 보지 않은 뒤쪽 단계는 아직 오지 않았다
            answered = {q.get("step_id") for q in report.get("questions") or [] if q.get("answer") is not None}
            for step in ("S11", "S13", "S15"):
                if step not in spent and step not in answered:
                    out.setdefault(step, {})["not_reached"] = True
        by_id = {q["id"]: q for q in report.get("questions") or []}
        for qid, d in (run.decided or {}).items():
            q = by_id.get(qid)
            # 옛 진단의 질문에는 단계 번호가 없다 — 번호로 단계를 찾는다
            if q and (d or {}).get("filled") == "too_many":
                mine = out.setdefault(q.get("step_id") or find_step_of_question(qid, q.get("phase")), {})
                mine["too_many"] = True
                mine["note"] = f"질문이 많아 AI 가 직접 판정하지 못한 질문: {q['title']}"[:200]
        return out

    def _stop_for_person(
        self, run: Checkup, report: dict[str, Any] | None = None, *, before_ai: bool = False
    ) -> PipelineState:
        """사람의 확인을 기다린다."""
        report = run.report if report is None else report
        if report.get("columns"):
            remember_target_answers(report, run.previous)
        if before_ai:
            report["before_ai"] = True
        # 물을 것이 생겨 멈춰도 고른 주제는 남긴다 — 답한 뒤에 또 고르게 하지 않는다
        now, before = (report.get("plan") or {}).get("target"), run.previous.get("topic")
        report["topic"] = next(
            (t for t in (run.picked, before) if t and t["target"] and now in (None, t["target"])), None
        )
        self._finish_report(run, report)
        responses = dict(run.state.gate_responses or {})
        responses[self.gate_code] = {"proposals": [], "awaiting_decision": True, "auto_resolved": False}
        return with_diagnosis(drop_stage_records(run.state, 1), report).with_update(
            category=CATEGORY,
            gate_responses=responses,
            current_gate=self.gate_code,
            re_loop_count=0,
            validation=validation_summary(report),
        )

    async def _pass_to_next_stage(self, run: Checkup, topic: Topic) -> PipelineState:
        """주제까지 정해졌다 — 확정된 해석으로 표를 읽고, 다음 단계들이 쓸 것을 모두 넘긴다."""
        state, report = run.state, run.report
        plan = report["plan"]
        target = plan["target"]
        done = report.get("english") or run.previous.get("english")
        plan["rename"] = await self._english_names(report, done)  # 1단계의 유일한 고침 — 열 이름을 영어 소문자·밑줄로
        pii = report["pii"] if "pii" in report else run.pii  # 개인정보가 아니라고 정한 열은 빠져 있다
        masker = Masker(
            {convert_to_new_name(plan, c): kind for c, kind in pii.items()}
        )  # 표의 열 이름이 바뀐 뒤에도 가린다
        report["topic"] = {k: v for k, v in topic.items() if k != "keep"}
        self._finish_report(run, report)
        report["passed"] = make_diagnosis_fingerprint(state.file_id, report["answers"], target)
        responses = dict(state.gate_responses or {})
        # 답은 진단 결과에 옮겨 적었다. 여기 남겨 두면 나중에 2단계에서 바꾼 타깃을 옛 답이 되돌려 놓는다
        seen = responses.get(self.gate_code) or {}
        responses[self.gate_code] = {k: v for k, v in seen.items() if k != "user_choice"}
        new = with_diagnosis(state, report).with_update(
            category=CATEGORY,
            gate_responses=responses,
            target_column=convert_to_new_name(plan, target),
            task=report["target"]["type"],
            validation=validation_summary(report),
            user_intent=topic["title"],
            user_question=run.notes.text or state.user_question,
            current_gate=None,
            re_loop_count=0,
            error=None,
            next_agent="gate_direction",
        )
        new = add_stage_record(new, 1, sanitize_for_serialization(build_stage_record(report)))
        agent_report = trusted_report(report)
        domain = {
            "domain": agent_report.get("domain", ""),
            "dataset_summary": agent_report.get("summary", ""),
            "column_meanings": {
                convert_to_new_name(plan, c): m
                for c, m in {**(agent_report.get("column_meanings") or {}), **(plan.get("meanings") or {})}.items()
            },
            # 에이전트가 다른 열을 권했다면 그 근거는 확정된 타깃의 설명이 아니다
            "target_insight": agent_report.get("target_reason", "") if agent_report.get("target") == target else "",
            "domain_confirmed": bool(agent_report.get("domain_confirmed")),
        }

        def build_handover() -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
            table = apply_plan(run.df, run.info, plan)
            profile, card = build_profile_and_card(table, new, domain)
            profile["sample_rows"] = masker.rows(profile.get("sample_rows") or [])
            if plan.get("group_column"):  # 같은 대상이 학습·평가 양쪽에 섞이지 않게 나눌 때 쓸 대상 — 뒤 단계에 넘긴다
                profile["group_column"] = convert_to_new_name(plan, plan["group_column"])
                profile["group_purpose"] = plan.get("group_purpose")
            if plan.get("intent"):  # 사람이 고른 의도(예측하는 때·기간·성공 기준) — 평가 기준을 정할 때 쓴다
                profile["intent"] = dict(plan["intent"])
            return table, profile, card

        table, profile, card = await asyncio.to_thread(build_handover)
        new = new.with_update(data_profile=sanitize_for_serialization(profile), data_card=card)
        new = contribute_dataset_and_domain(self, new, table, card, profile, domain, masker)
        self._run_payload_extra["data_profile"] = {"rows": profile.get("rows"), "cols": profile.get("cols")}
        await self._save_to_db(new, report)
        if (new.gate_responses.get("G2") or {}).get("user_choice") is None:
            announce_next_screen(new)
        return new

    async def _save_to_db(self, state: PipelineState, report: dict[str, Any]) -> None:
        """Job 에 타깃을 남기고, 다음 진단이 참고할 사례를 기억해 둔다. 실패해도 분석은 이어 간다."""
        if self.session is None:
            return
        try:
            import uuid

            from ada.db.models import Job
            from ada.memory.rag import KBRAG

            job = await self.session.get(Job, uuid.UUID(str(state.job_id)))
            if job is not None:
                job.category, job.target_column = state.category, state.target_column
                job.user_intent = state.user_intent  # 사람이 정한 주제
            await KBRAG(self.session).remember_dataset(state.file_id, case_summary(report))
            await self.session.flush()
        except Exception as e:  # noqa: BLE001
            self.logger.warning("diagnosis_save_failed", error=str(e)[:200])


def _judge_with(run: Checkup, new: Decisions) -> tuple[dict[str, Any], Decisions]:
    """새로 정한 답으로 다시 판정한다. AI 의 답만으로 멈추거나 거절되면, 그렇게 만든 답은 사람에게 넘긴다."""

    def is_stuck(now: dict[str, Any]) -> bool:
        return now["stopped_by_answer"] or now["verdict"]["level"] == "reject"

    judge = partial(run.judge_table, run.target, run.agent_part)
    now = judge({**run.decided, **new})
    if not is_stuck(now) or is_stuck(run.report):
        return now, new
    kept: Decisions = {}
    for qid, said in new.items():
        now = judge({**run.decided, **kept, qid: said})
        kept[qid] = {**said, "value": None} if is_stuck(now) else said
    return judge({**run.decided, **kept}), kept


def _drop_summary_rows(run: Checkup) -> Any:
    """화면에 보일 표 — 합계 줄과 표 아래 설명 줄은 값이 아니므로 뺀다."""
    return clean_rows(run.df, run.info, run.report["plan"]) if run.report.get("plan") else run.df


def _add_answer_to_notes(notes: PersonNotes, told: str) -> PersonNotes:
    """적어 준 글에, 질문에 답한 글을 더한다. 길면 뒤가 잘리므로 답을 앞에 둔다."""
    if not told or told in notes.about:
        return notes
    return replace(notes, about=f"{told} {notes.about}".strip())


def _has_no_clue(run: Checkup) -> bool:
    """이름도 값도 뜻을 말해 주지 않는 열이 절반을 넘고, 맞힐 열도 그런 열이라 무엇을 맞힐지 알 수 없는지.

    사람이 이미 글을 적었거나(없음이라고 한 것도 답이다) 맞힐 열을 골랐으면 묻지 않는다.
    """
    if run.target or run.notes.version or run.notes.text or ABOUT_DATA in run.answers:
        return False
    silent, target = set(find_silent(run.report["columns"])), run.report["plan"]["target"]
    return len(silent) > len(run.report["columns"]) / 2 and (target is None or target in silent)


def _first_notes(state: PipelineState, previous: dict[str, Any]) -> PersonNotes:
    """앞 차례에 반영한 글. 처음이면 분석을 부탁할 때 함께 적은 목적."""
    if previous:
        return read_notes(previous.get("notes"))
    return PersonNotes(goal=clean_note(state.user_question or state.user_intent))


def _raise_to_caution(report: dict[str, Any], why: str) -> None:
    """'통과'를 '주의'로 올리고 까닭을 적는다. 이미 '주의'면 까닭만 더하고, 더 무거운 판정이면 그대로 둔다."""
    verdict = report.get("verdict") or {}
    if verdict.get("level") in ("pass", "caution") and why not in (verdict.get("reasons") or []):
        reasons = [*(verdict.get("reasons") or []), why]
        report["verdict"] = {**verdict, "level": "caution", "label": VERDICT_LABEL["caution"], "reasons": reasons}


def _convert_to_previous(run: Checkup) -> dict[str, Any]:
    """지금까지 정한 것을, 앞 차례의 진단을 읽는 함수에 줄 모양으로."""
    now = remember_target_answers({**run.report, "decided": run.decided}, run.previous)
    return {**now, "answers": run.answers}


def _has_same_answers(previous: dict[str, Any], answers: dict[str, Any], target: str | None) -> bool:
    """주제를 기다리던 진단에서 답이 하나도 바뀌지 않았는지."""
    settled = (previous.get("plan") or {}).get("target")
    return bool(previous.get("waiting_topic")) and target in (None, settled) and (
        {**answers, "target": settled} == {**(previous.get("answers") or {}), "target": settled})  # fmt: skip


def _as_judged(previous: dict[str, Any]) -> dict[str, Any]:
    """저장해 둔 진단에서 판정만 꺼낸다 — 화면과 다음 단계에 줄 것은 다시 적는다."""
    return copy.deepcopy({k: previous[k] for k in _JUDGED if k in previous})


def _still_fits(previous: dict[str, Any], target: str | None) -> Topic | None:
    """앞에서 고른 주제를 그대로 쓸 수 있는지. 맞힐 열이 바뀌었으면 주제도 다시 고른다."""
    topic = previous.get("topic")
    return topic if topic and topic.get("target") == target else None


def _note_topic_mismatch(topic: Topic, target: str) -> dict[str, Any]:
    """고른 주제와 확정된 열이 어긋났다 — 주제를 고르는 사이에 답이나 글 때문에 맞힐 열이 바뀌었다."""
    own = topic["by"] == "person"
    why = "이 제목이 그대로 맞는지 봐 주세요." if own else "그 열에 맞는 주제를 다시 골라 주세요."
    return {"title": topic["title"], "why": f"맞힐 값이 ‘{target}’ 열로 정해졌어요. {why}", "can_keep": own, "own": own}


def _without_answers(state: PipelineState, settled: str | None) -> PipelineState:
    """settled: 앞 표에서 정해져 ``target_column`` 에 적힌 열. 사람이 올릴 때 고른 열이 아니면 함께 비운다."""
    responses = dict(state.gate_responses or {})
    seen = responses.get("G1") or {}
    responses["G1"] = {k: v for k, v in seen.items() if k != "user_choice"}
    target = None if state.target_column == settled else state.target_column
    return state.with_update(gate_responses=responses, target_column=target)


def _is_target_chosen_by_ai(state: PipelineState, previous: dict[str, Any]) -> bool:
    """예측할 열을 AI 가 정했거나, 정하기 전에 연결이 끊겼는지. 그런 열을 사람이 고른 열로 읽지 않는다."""
    if "target" in (previous.get("decided") or {}):
        return True
    cut = bool((previous.get("agent") or {}).get("cut"))
    return cut and state.target_column != (previous.get("plan") or {}).get("target")  # 올릴 때 고른 열은 그대로 쓴다


def _is_target_uninvestigated(previous: dict[str, Any], run: Checkup) -> bool:
    """적어 준 글 때문에 AI 가 맞힐 열을 바꾸고 멈춰, 바뀐 열로는 아직 조사하지 못했는지."""
    vote = ((previous.get("decided") or {}).get("target") or {}).get("value")
    return bool(previous.get("before_ai") and vote and run.looked_for and vote != run.looked_for)


def _must_ask_first(report: dict[str, Any], decided: Decisions) -> bool:
    """조사하기 전에 사람의 답부터 받아야 하는지.

    예측할 열은 조사한 뒤에 한 번 더 보고, 나중에 적는 열과 취소·반품 행(드문 몇 행이라 조사를 바꾸지 않는다)은
    조사를 마치고 다른 질문과 한 번에 묻는다.
    """
    later = ("target", "future_cols", "reversals")
    return any(
        q["blocking"] and q["answer"] is None and q["id"] in decided and q["id"] not in later and not waits_till_end(q)
        for q in report["questions"]
    )


def _input_problem(state: PipelineState) -> str | None:
    if not state.file_id:
        return "file_id 누락"
    if state.category not in CATEGORIES and state.category not in ("pending", "auto"):
        return f"유효하지 않은 카테고리: {state.category}"
    return None


def intent_answers(notes: PersonNotes) -> dict[str, str]:
    """팝업에서 고른 의도를 S7 질문의 사람 답으로."""
    return {f"intent_{k}": v for k, v in notes.intent.items()}
