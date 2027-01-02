"""agents.data_diagnosis.data_diagnosis_agent — 1단계 데이터 진단.

파이프라인의 시작점이다. 자료를 고치지 않고, 무엇인지 **파악**한다.

정해진 진단 절차(``pipelines.tabular_ml.diagnosis.substep_list`` 의 세부 단계)를 차례대로 밟는다. 계산으로 정할 수 있는
것은 계산으로 정하고, 글을 읽어야 아는 것(무슨 자료인지, 열의 뜻, 맞힐 열 등)은 AI 에게 짧게 묻고, 그래도 애매한
것은 짐작을 보여 주며 사람에게 묻는다. 주제까지 사람이 고르면 1단계에서 알아낸 모든 것이 다음 단계로 넘어간다.

여기에는 시작하고 잇는 일(``__call__``)과 AI 에게 묻는 방법만 있다. 세부 단계가 하는 일은 ``substep_tasks`` 에 있다.

해야 할 확인은 시간이 걸려도 건너뛰지 않는다. AI 의 답을 받지 못하면 넘겨짚지 않고 그 자리에서 멈춘다.
다시 시작하면 멈춘 자리부터 잇는다.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from functools import partial
from typing import Any

from ada.core.config import settings
from ada.core.logger import get_logger
from ada.core.state import CATEGORIES, PipelineState
from ada.security.pii_masking import mask_text
from agents.base import BaseAgent
from agents.data_diagnosis.diagnosis_session import (
    build_waiting_report,
    change_target,
    is_still_passed,
    open_runner,
    pass_through,
    read_action,
    run_with_action,
    wait_for_person,
)
from agents.data_diagnosis.next_stage_handover import pass_to_next_stage, show_progress
from agents.data_diagnosis.numbered_answers import (
    UnreadableAnswerError,
    ask_shorter,
    asks_by_number,
    count_items,
    fit_example,
    is_cut,
    read_cut_answer,
)
from agents.data_diagnosis.read_once import HEARD, PastAnswers, ReadOnce, split_instruction, split_table
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from agents.data_diagnosis.table_prompts import ENGLISH_NAMES
from agents.data_diagnosis.time_plan import Clock, count_tokens, seconds_to_wait
from pipelines.tabular_ml.diagnosis.column_rename import build_rename, make_ascii_name
from tools.saved_ai_answers import answer_key, load_answer, save_answer

log = get_logger("data_diagnosis")

_NAMES_AT_ONCE = 40  # 한 번에 영어로 옮기는 열 이름 수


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


class DataDiagnosisAgent(BaseAgent):
    """자료가 무엇인지 파악하고, 애매한 것은 사람에게 묻고, 분석할 수 있는지 판정한다."""

    model_name = "claude-sonnet-4-6"
    uses_db_session = True  # Job 의 타깃 저장, 진단 사례 저장
    gate_code = "G1"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._read: dict[str, ReadOnce] = {}  # 규칙 글마다 읽힌 표 설명. 같은 것을 두 번 읽히지 않는다
        self.past_answers = PastAnswers()
        self._clock = Clock()
        self._answer_tokens = 0  # 지금 묻는 답의 가장 긴 길이
        self._sent: set[str] = set()  # 이번 차례에 AI 에게 보낸 글 — 다시 보낸 것은 시간에 세지 않는다

    def _answer_limit_sec(self) -> float:
        """멈춘 답을 끝없이 기다리지 않는다 — 이만큼 지나면 끊고 다시 묻는다."""
        return seconds_to_wait(self._answer_tokens)

    async def __call__(self, state: PipelineState) -> PipelineState:
        async with self.log_agent_run(state):
            self._sent = set()
            problem = _input_problem(state)
            if problem:
                return state.with_update(error=problem, next_agent="error_recovery")
            previous = saved_diagnosis(state)
            action = read_action(((state.gate_responses or {}).get(self.gate_code) or {}).get("user_choice"))
            if action is None and is_still_passed(state, previous):  # 뒤 단계를 이어 가는 길 — 표를 열지 않고 지나간다
                return pass_through(state, previous)
            try:
                runner = await asyncio.to_thread(open_runner, self, state, partial(show_progress, str(state.job_id)))
            except Exception as e:  # noqa: BLE001 — 파일 저장소 오류 등 자료 탓이 아닌 실패
                self.logger.warning("diagnosis_open_failed", error=f"{type(e).__name__}: {e}"[:200])
                return state.with_update(error=f"file load failed: {e}", next_agent="error_recovery")
            if action is None and previous.get("passed"):
                change_target(runner, state, previous)
            notice = await run_with_action(runner, action)
            self._run_payload_extra["diagnosis"] = {"steps_done": len(runner.records.done), "asks": len(runner.asks)}
            if runner.finished:
                return await pass_to_next_stage(self, state, runner)
            return wait_for_person(state, build_waiting_report(runner, previous, notice))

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
            text = await self._ask_or_recall(system, prompt, max_tokens=max_tokens, earlier=earlier)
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

    async def _ask_or_recall(
        self, system: str, prompt: str, *, max_tokens: int, earlier: Sequence[tuple[str, str]]
    ) -> str:
        """모델에 묻는다. 글자 그대로 같은 것을 물은 적이 있으면 저장해 둔 답을 쓴다."""
        model = settings.ollama_model_analysis if settings.use_ollama_for_analysis else self.model_name
        key = answer_key(model, self.persona, system, list(earlier), prompt, max_tokens)
        saved = await asyncio.to_thread(load_answer, key)
        if saved:
            self._last_input_tokens = self._last_output_tokens = 0
            return saved
        text = await self._call_llm(
            system_prompt=system,
            user_prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            json_mode=True,
            track_progress=False,
            **({"earlier": tuple(earlier)} if earlier else {}),
        )
        await asyncio.to_thread(save_answer, key, text)
        return text

    async def _ask_model(self, rules: str, question: str, max_tokens: int) -> dict[str, Any]:
        """JSON 으로 답하는 짧은 질문 하나. 잠깐의 오류는 한 번만 다시 해 본다.

        답이 길어 잘렸거나 모양이 깨졌으면 빈 답으로 넘기지 않고, 답의 모양을 일러 주며 자리를 두 배로 늘려 다시 묻는다.
        그래도 읽을 수 없으면 UnreadableAnswerError 를 올린다.
        """
        whole = (rules, question, max_tokens)
        if (known := self.past_answers.find_answer(*whole)) is not None:
            return known
        listed = split_table(question)[1]
        count = count_items(listed)
        question = question[: len(question) - len(listed)] + fit_example(listed, count)
        count = count if asks_by_number(rules, listed) else 0
        question = mask_text(question)
        for attempt in (1, 2):
            try:
                earlier, asked = await self._table_read(rules, question)
                text = await self._ask_once(rules, asked, max_tokens=max_tokens, earlier=earlier)
                if not is_cut(text):
                    said = self._parse_json_object(text)
                else:  # 처음이면 답의 모양을 일러 주고 다시 묻는다. 또 잘리면 다 적은 것만 읽는다
                    said = read_cut_answer(text, count) if attempt == 2 else None
                if said is None:
                    max_tokens *= 2
                    question += ask_shorter(count)
                    raise UnreadableAnswerError(f"{len(text)}자")
                said = flatten_numbered_answers(said)
                self.past_answers.keep_answer(said, *whole)
                return said
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    raise
                log.info("ai_asked_again", error=type(e).__name__)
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


def _input_problem(state: PipelineState) -> str | None:
    if not state.file_id:
        return "file_id 누락"
    if state.category not in CATEGORIES and state.category not in ("pending", "auto"):
        return f"유효하지 않은 카테고리: {state.category}"
    return None
