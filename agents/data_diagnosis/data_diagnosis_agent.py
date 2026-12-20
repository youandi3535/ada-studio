"""agents.data_diagnosis.data_diagnosis_agent — 1단계 데이터 진단 에이전트.

파이프라인의 시작점이자 1단계의 유일한 에이전트다.

1. 기본 검진(계산)으로 8단계를 빠짐없이 훑는다 — ``pipelines.tabular_ml.diagnosis``
   계산만으로 정할 수 없는 것(어느 표인지·예측할 열·복제 등)은 **스스로 정한다** — ``own_decisions``
2. 그 결과를 읽고 **스스로 조사한다** — 어떤 자료인지, 어느 열이 의심스러운지 가설을 세우고
   도구(``agents.data_diagnosis.diagnosis_tools``)로 확인한다. 비슷한 과거 사례도 찾는다.
3. 조사하며 생긴 의심도 스스로 정하고 다시 판정한다. 통과·주의면 멈추지 않고 다음 단계로 간다.
   스스로 정할 수 없고 안전하게 넘어갈 방법도 없는 것이 남았을 때만 멈추고 사람에게 묻는다.

판정 기준은 코드에 고정돼 있다. 에이전트는 위험을 더 찾아낼 수만 있고 기준을 낮출 수는 없다.
1번에서 이미 자격 미달이면 조사하지 않고 이유와 함께 바로 거절한다. 조사는 거절을 풀 수 없다.
거꾸로 에이전트가 정한 답 때문에 멈추거나 거절되면, 그 답은 쓰지 않고 사람에게 묻는다.
2번을 마치지 못하거나 3번 도중에 연결이 끊기면 보류다. 계산 결과만으로는 다음 단계로 넘어가지 않고,
AI 가 정할 것을 사람에게 떠넘기지도 않는다 — 다시 진단하면 남은 것부터 이어서 정한다.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from functools import partial
from typing import Any

from ada.core.state import CATEGORIES, PipelineState
from ada.security.pii_masking import Masker, find_pii_columns, mask_text
from agents.data_diagnosis.ai_report import (
    build_agent_part,
    join_agent_parts,
    looked_into,
    read_late_columns,
    trusted_report,
    understanding_text,
)
from agents.data_diagnosis.diagnosis_tools import DiagnosisTools
from agents.data_diagnosis.investigation_prompt import (
    GOAL,
    RANGE_RULES,
    finish_for,
    write_briefing,
    write_range_question,
)
from agents.data_diagnosis.own_decisions import Decisions, choose_table, decide, next_questions, settle_target
from agents.data_diagnosis.person_answers import (
    forget_guess,
    merge_answers,
    remember_target_answers,
    show_carried,
    still_decided,
)
from agents.data_diagnosis.progress_display import (
    announce_next_screen,
    publish_steps,
    step_for_decisions,
    step_for_screen,
)
from agents.data_diagnosis.saved_diagnosis import (
    case_summary,
    fingerprint,
    next_round,
    saved_diagnosis,
    unreadable_report,
    validation_summary,
    with_diagnosis,
)
from agents.tool_use_loop import Investigation, ToolUsingAgent
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.column_names import using_meanings
from pipelines.tabular_ml.diagnosis.data_profile_and_card import (
    build_profile_and_card,
    contribute_dataset_and_domain,
    sanitize_for_serialization,
)
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose
from tools.file_store import load_raw_table
from tools.table_reader import TableReadError

CATEGORY = "tabular_ml"
MAX_TURNS = 8  # 답이 새 질문을 부를 때 이어서 정하는 횟수
Judge = Callable[..., dict[str, Any]]


class DataDiagnosisAgent(ToolUsingAgent):
    """자료를 조사하고, 애매한 것을 스스로 정하고, 분석할 수 있는지 판정한다."""

    model_name = "claude-sonnet-4-6"
    uses_db_session = True  # Job 의 타깃 저장, 과거 사례 검색·저장
    gate_code = "G1"
    max_steps = 10

    async def __call__(self, state: PipelineState) -> PipelineState:
        async with self.log_agent_run(state):
            problem = _input_problem(state)
            if problem:
                return state.with_update(error=problem, next_agent="error_recovery")
            previous = saved_diagnosis(state)
            answers, target, target_changed = merge_answers(state, previous)
            settled = (previous.get("plan") or {}).get("target")
            asked_for = fingerprint(state.file_id, answers, target or settled)
            if previous.get("passed") == asked_for and state.data_profile and looked_into(previous.get("agent")):
                # 이미 통과한 진단 — 그대로 지나간다. 자료에 없는 열이 타깃으로 들어와 있으면 확정한 타깃으로 되돌린다
                return state.with_update(target_column=settled, current_gate=None, re_loop_count=0)

            try:
                df, info, table_by_ai = await self._open_table(state, answers, previous)
            except TableReadError as e:
                return self._stop(state, {**unreadable_report(str(e)), "round": next_round(previous)})
            except Exception as e:  # noqa: BLE001 — 파일 저장소 오류 등 자료 탓이 아닌 실패
                return state.with_update(error=f"file load failed: {e}", next_agent="error_recovery")

            waited = bool(previous.get("waiting_table"))  # 앞 차례에는 어느 표인지만 물었다
            moved = bool(previous) and not waited and previous.get("sheet") != info.get("sheet")
            if moved:  # 다른 표는 다른 자료다 — 앞 표의 답을 쓰지 않는다
                answers, target, target_changed = {"sheet": info.get("sheet")}, None, False
            elif (
                target is None
                and settled in (previous.get("target_options") or [])
                and not _left_to_ai(state, previous)
            ):
                target = settled  # 올릴 때 고른 타깃은, 뒤늦게 연결된 AI 가 바꾸지 못한다
            pii = await asyncio.to_thread(find_pii_columns, df)
            agent_part = None if moved else previous.get("agent")
            if agent_part:  # 앞 차례에 연결이 끊겨 정하지 못한 것은 이번에 이어서 정한다
                agent_part = {k: v for k, v in agent_part.items() if k != "cut"}
            looked_for = None if moved else previous.get("looked_for")  # AI 가 조사할 때의 예측할 열
            if target and looked_for and target != looked_for and looked_into(agent_part):
                target_changed = True  # 앞 차례에 바꿨지만 답 때문에 멈춰, 새 열로는 아직 조사하지 못했다
            unfinished = not looked_into(agent_part)
            decided = {} if moved else still_decided(
                previous, answers, target_changed=target_changed, look_again=unfinished
            )  # fmt: skip
            if table_by_ai and "sheet" not in answers:
                decided["sheet"] = table_by_ai
            memo: dict[Any, dict[str, Any]] = {}  # 이번 실행 안에서 같은 점검을 두 번 계산하지 않는다
            purpose = state.user_question or state.user_intent or ""
            today = (previous.get("plan") or {}).get("today", "")  # 며칠 뒤에 답해도 처음 진단한 날을 기준으로 본다
            judge = partial(self._judge, df, info, answers, pii=pii, memo=memo, purpose=purpose, today=today)
            report = await asyncio.to_thread(judge, target, agent_part, decided)
            settled_already = report["stopped_by_answer"] or report["verdict"]["level"] == "reject"
            if settled_already and (unfinished or target_changed):
                # 자격 미달이거나 사람의 답으로 이미 멈췄다 — 몇 분 걸리는 조사를 해도 결과가 바뀌지 않는다
                report.update(agent=agent_part, looked_for=looked_for, decided=decided)
                return self._stop(state, remember_target_answers(report, previous), info, previous)

            steps: list[dict[str, Any]] = []  # 이번에 정하고 조사한 과정 — 화면에 차례대로 보인다
            if unfinished or target_changed:
                report["agent"] = agent_part
                report, decided, _ = await self._settle(
                    state, judge, report, target, agent_part, decided, steps, before=True
                )
                if _must_ask_first(report, decided):  # 답에 따라 조사할 표가 달라지는데 AI 도 정하지 못했다
                    report.update(agent=agent_part, looked_for=looked_for, decided=decided, before_ai=True)
                    return self._stop(state, remember_target_answers(report, previous), info, previous)
                earlier = agent_part if target_changed and not unfinished else None
                masker = Masker(report["pii"])  # 개인정보가 아니라고 정한 열은 빠져 있다
                chosen = target or (decided.get("target") or {}).get("value")
                looked = await self._investigate(state, df, info, report, masker, chosen, earlier, memo, steps)
                agent_part = join_agent_parts(agent_part, looked)  # 이번에 못 마쳤으면 상태도 '못 마침'이 되어 보류된다
                report = await asyncio.to_thread(judge, target, agent_part, decided)
                chosen_now = settle_target(decided, report, agent_part["report"])
                if chosen_now:
                    report, chosen_now = await asyncio.to_thread(
                        _judge_with, judge, report, target, agent_part, decided, chosen_now
                    )
                    decided = {**decided, **chosen_now}
                if looked_into(looked):
                    looked_for = report["plan"]["target"]
            report["agent"] = agent_part
            if looked_into(agent_part):
                report, decided, cut = await self._settle(
                    state, judge, report, target, agent_part, decided, steps, before=False
                )
                if cut:
                    agent_part["cut"] = True
                    report = await asyncio.to_thread(judge, target, agent_part, decided)
                    report["agent"] = agent_part
                agent_part["steps"] = [*(s for s in agent_part["steps"] if s not in steps), *steps]

            report.update(agent=agent_part, looked_for=looked_for, decided=decided)
            remember_target_answers(report, previous)
            if not target and not looked_into(agent_part) and not (decided.get("target") or {}).get("value"):
                forget_guess(report)  # AI 가 아직 조사하지 못했다 — 이름으로 짐작했을 뿐인 열을 보이지 않는다
            carried = target_changed and show_carried(report)
            if carried or report["verdict"]["level"] in ("hold", "reject"):
                return self._stop(state, report, info, previous)
            report.update(sheet=info.get("sheet"), gate=self.gate_code, round=next_round(previous))
            return await self._pass(state, df, info, report, Masker(report["pii"]))

    # ------------------------------------------------------------------
    # 사람에게 묻기 전에 스스로 정하기
    # ------------------------------------------------------------------
    async def _settle(
        self,
        state: PipelineState,
        judge: Judge,
        report: dict[str, Any],
        target: str | None,
        agent_part: dict[str, Any] | None,
        decided: Decisions,
        steps: list[dict[str, Any]],
        *,
        before: bool,
    ) -> tuple[dict[str, Any], Decisions, bool]:
        """질문을 차례대로 AI 가 정하고 다시 판정한다. (판정, 정한 것, 도중에 연결이 끊겼는지)."""
        asked = state.user_question or state.user_intent or ""
        cut = False
        for _ in range(MAX_TURNS):  # 앞의 답이 뒤의 질문을 바꾼다
            known = bool(target or (decided.get("target") or {}).get("value"))
            questions = next_questions(report, decided, before=before, target_set=known)
            if not questions:
                break
            try:
                new = await decide(self._ask_model, report, questions, Masker(report["pii"]), asked)
            except Exception as e:  # noqa: BLE001 — 남은 질문은 정하지 않은 채로 두고 보류한다
                self.logger.warning("diagnosis_decisions_failed", error=f"{type(e).__name__}: {e}"[:200])
                cut = True
                break
            report, new = await asyncio.to_thread(_judge_with, judge, report, target, agent_part, decided, new)
            report["agent"] = agent_part
            decided = {**decided, **new}
            steps.append(step_for_decisions(questions, report, new))
            publish_steps(state.job_id, steps, self.max_steps)
            if before and _must_ask_first(report, decided):  # 사람의 답이 뒤의 질문을 바꾼다
                break
        return report, decided, cut

    async def _open_table(
        self, state: PipelineState, answers: dict[str, Any], previous: dict[str, Any]
    ) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
        """분석할 표를 연다. 파일에 표가 여럿이면 AI 가 먼저 고른다. (표, 읽은 기록, AI 가 고른 표)."""
        by_ai = (previous.get("decided") or {}).get("sheet")
        sheet = answers.get("sheet") or (by_ai or {}).get("value")
        df, info = await asyncio.to_thread(load_raw_table, state, sheet)
        if sheet is None and (info.get("table_question") or {}).get("must"):
            by_ai = await self._pick_table(info, state.user_question or state.user_intent or "")
            if by_ai["value"] not in (None, info["sheet"]):
                df, info = await asyncio.to_thread(load_raw_table, state, by_ai["value"])
        return df, info, by_ai

    async def _pick_table(self, info: dict[str, Any], asked: str) -> dict[str, Any]:
        """파일에 표가 여럿일 때 어느 표를 볼지."""
        try:
            return await choose_table(self._ask_model, info, asked)
        except Exception as e:  # noqa: BLE001 — 연결이 안 되면 사람에게 묻는다
            self.logger.warning("diagnosis_decisions_failed", error=f"{type(e).__name__}: {e}"[:200])
            return {"value": None, "why": "AI 에게 연결하지 못해 고르지 못했습니다."}

    async def _ask_model(self, rules: str, question: str, max_tokens: int) -> dict[str, Any]:
        """JSON 으로 답하는 짧은 질문 하나. 잠깐의 오류는 한 번만 다시 해 본다."""
        for attempt in (1, 2):
            try:
                text = await self._call_llm(
                    system_prompt=rules, user_prompt=mask_text(question), max_tokens=max_tokens, temperature=0.0,
                    json_mode=True, track_progress=False,
                )  # fmt: skip
                return self._parse_json_object(text) or {}
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise
        return {}

    # ------------------------------------------------------------------
    # 조사 — 에이전트가 스스로 하는 부분
    # ------------------------------------------------------------------
    async def _investigate(
        self,
        state: PipelineState,
        df: Any,
        info: dict[str, Any],
        report: dict[str, Any],
        masker: Masker,
        chosen: str | None,
        earlier: dict[str, Any] | None,
        memo: dict[Any, dict[str, Any]],
        steps: list[dict[str, Any]],
    ) -> dict[str, Any]:
        with using_meanings(report["plan"].get("meanings")):
            kit = await asyncio.to_thread(DiagnosisTools, df, info, report, masker, self._search_past_cases, memo)
        try:
            with using_meanings(report["plan"].get("meanings")):  # 사람이 알려 준 뜻으로 열 이름을 읽는다
                return await self._look_around(state, report, masker, chosen, earlier, kit, steps)
        except Exception as e:  # noqa: BLE001 — 조사가 어떻게 끝나든 계산으로 한 진단은 남아야 한다
            self.logger.warning("diagnosis_investigation_failed", error=f"{type(e).__name__}: {e}"[:200])
            return build_agent_part("failed", steps, {}, kit, report)

    async def _look_around(
        self,
        state: PipelineState,
        report: dict[str, Any],
        masker: Masker,
        chosen: str | None,
        earlier: dict[str, Any] | None,
        kit: DiagnosisTools,
        steps: list[dict[str, Any]],
    ) -> dict[str, Any]:
        def show(record: dict[str, Any]) -> None:
            steps.append(step_for_screen(record))
            publish_steps(state.job_id, steps, self.max_steps)

        def check(answer: dict[str, Any]) -> list[str]:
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
            if answer.get("target") and str(answer["target"]) not in report["target_options"]:
                problems.append(f"target 은 다음 중에서 고르거나 null: {report['target_options'][:40]}")
            meanings = answer.get("column_meanings")
            if not isinstance(meanings, dict) or not set(map(str, meanings)) <= names:
                problems.append("column_meanings 는 실제 열 이름을 키로 쓴 객체여야 합니다")
            if not answer.get("summary"):
                problems.append("summary 가 비어 있습니다")
            return problems

        asked = state.user_question or state.user_intent or ""
        goal = GOAL
        if chosen in report["target_options"]:
            goal += f"\n예측할 열은 이미 '{chosen}' (으)로 정해졌습니다. target 에는 이 열을 적습니다."
        if earlier:
            goal += "\n예측할 열이 바뀌어 다시 하는 조사입니다. 새 타깃에서 정답이 새는 열이 있는지 중심으로 봅니다."
        found: Investigation = await self.investigate(
            goal=goal,
            briefing=write_briefing(report, masker, asked),
            tools=kit.tools(),
            finish=finish_for(report),
            check=check,
            on_step=show,
            max_steps=6 if earlier else None,
            clean=mask_text,
        )
        if found.status != "offline" and found.result:
            found.result["possible_range"] = await self._ask_ranges(report, found.result)
        self._run_payload_extra["diagnosis"] = {"status": found.status, "steps": len(found.trace), "calls": found.calls}
        return build_agent_part(found.status, steps, found.result, kit, report)

    async def _ask_ranges(self, report: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
        """열의 뜻으로 보아 있을 수 있는 값의 범위. 벗어난 값은 바로 지우지 않고 어떻게 할지 따로 정한다."""
        guesses = answer.get("column_meanings")
        question = write_range_question(
            report, {str(k): str(v) for k, v in guesses.items()} if isinstance(guesses, dict) else {}
        )
        if not question:
            return {}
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
    # 판정과 다음 단계로 넘기기
    # ------------------------------------------------------------------
    @staticmethod
    def _judge(
        df: Any,
        info: dict[str, Any],
        answers: dict[str, Any],
        target: str | None,
        agent: dict[str, Any] | None,
        decided: Decisions,
        *,
        pii: dict[str, str],
        memo: dict[Any, dict[str, Any]],
        purpose: str = "",
        today: str = "",
    ) -> dict[str, Any]:
        agent = agent or {}
        said = agent.get("report") or {}
        return diagnose(
            df,
            info,
            answers=answers,
            decided=decided,
            target=target,
            suggested=said.get("target"),
            pii=pii,
            extra_questions=agent.get("questions") or (),
            extra_cautions=agent.get("cautions") or (),
            understanding=understanding_text(said),
            purpose=purpose,
            analysis=said.get("analysis") or "",
            # 조사 전의 1차 판정에는 묻지 않는다
            agent_done=looked_into(agent) and not agent.get("cut") if agent else True,
            today=today,
            memo=memo,
            unsure=said.get("unsure_columns") or (),
            guesses=said.get("column_meanings") or {},
            ask_when=looked_into(agent),
        )

    def _stop(
        self,
        state: PipelineState,
        report: dict[str, Any],
        info: dict[str, Any] | None = None,
        previous: dict[str, Any] | None = None,
    ) -> PipelineState:
        """사람의 확인을 기다린다."""
        if previous is not None:
            report.update(sheet=(info or {}).get("sheet"), gate=self.gate_code, round=next_round(previous))
        responses = dict(state.gate_responses or {})
        responses[self.gate_code] = {"proposals": [], "awaiting_decision": True, "auto_resolved": False}
        return with_diagnosis(state, report).with_update(
            category=CATEGORY,
            gate_responses=responses,
            current_gate=self.gate_code,
            re_loop_count=0,
            validation=validation_summary(report),
        )

    async def _pass(
        self,
        state: PipelineState,
        df: Any,
        info: dict[str, Any],
        report: dict[str, Any],
        masker: Masker,
    ) -> PipelineState:
        """확정된 해석으로 표를 정리하고, 다음 단계가 쓸 요약을 만든다."""
        plan = report["plan"]
        target = plan["target"]
        report["passed"] = fingerprint(state.file_id, report["answers"], target)
        responses = dict(state.gate_responses or {})
        # 답은 진단 결과에 옮겨 적었다. 여기 남겨 두면 나중에 2단계에서 바꾼 타깃을 옛 답이 되돌려 놓는다
        seen = responses.get(self.gate_code) or {}
        responses[self.gate_code] = {k: v for k, v in seen.items() if k != "user_choice"}
        new = with_diagnosis(state, report).with_update(
            category=CATEGORY,
            gate_responses=responses,
            target_column=target,
            task=report["target"]["type"],
            validation=validation_summary(report),
            current_gate=None,
            re_loop_count=0,
            error=None,
            next_agent="gate_direction",
        )
        agent_report = trusted_report(report)
        domain = {
            "domain": agent_report.get("domain", ""),
            "dataset_summary": agent_report.get("summary", ""),
            "column_meanings": {**(agent_report.get("column_meanings") or {}), **(plan.get("meanings") or {})},
            # 에이전트가 다른 열을 권했다면 그 근거는 확정된 타깃의 설명이 아니다
            "target_insight": agent_report.get("target_reason", "") if agent_report.get("target") == target else "",
        }

        def build() -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
            table = apply_plan(df, info, plan)
            profile, card = build_profile_and_card(table, new, domain)
            profile["sample_rows"] = masker.rows(profile.get("sample_rows") or [])
            return table, profile, card

        table, profile, card = await asyncio.to_thread(build)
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
            await KBRAG(self.session).remember_dataset(state.file_id, case_summary(report))
            await self.session.flush()
        except Exception as e:  # noqa: BLE001
            self.logger.warning("diagnosis_save_failed", error=str(e)[:200])


def _judge_with(
    judge: Judge,
    report: dict[str, Any],
    target: str | None,
    agent_part: dict[str, Any] | None,
    decided: Decisions,
    new: Decisions,
) -> tuple[dict[str, Any], Decisions]:
    """새로 정한 답으로 다시 판정한다. AI 의 답만으로 멈추거나 거절되면, 그렇게 만든 답은 사람에게 넘긴다."""

    def stuck(now: dict[str, Any]) -> bool:
        return now["stopped_by_answer"] or now["verdict"]["level"] == "reject"

    now = judge(target, agent_part, {**decided, **new})
    if not stuck(now) or stuck(report):
        return now, new
    kept: Decisions = {}
    for qid, said in new.items():
        now = judge(target, agent_part, {**decided, **kept, qid: said})
        kept[qid] = {**said, "value": None} if stuck(now) else said
    return judge(target, agent_part, {**decided, **kept}), kept


def _left_to_ai(state: PipelineState, previous: dict[str, Any]) -> bool:
    """예측할 열을 AI 가 정했거나, 정하기 전에 연결이 끊겼는지. 그런 열을 사람이 고른 열로 읽지 않는다."""
    if "target" in (previous.get("decided") or {}):
        return True
    cut = bool((previous.get("agent") or {}).get("cut"))
    return cut and state.target_column != (previous.get("plan") or {}).get("target")  # 올릴 때 고른 열은 그대로 쓴다


def _must_ask_first(report: dict[str, Any], decided: Decisions) -> bool:
    """조사하기 전에 사람의 답부터 받아야 하는지. 예측할 열은 조사한 뒤에 한 번 더 보므로 기다린다."""
    return any(
        q["blocking"] and q["answer"] is None and q["id"] in decided and q["id"] != "target"
        for q in report["questions"]
    )


def _input_problem(state: PipelineState) -> str | None:
    if not state.file_id:
        return "file_id 누락"
    if state.category not in CATEGORIES and state.category not in ("pending", "auto"):
        return f"유효하지 않은 카테고리: {state.category}"
    return None
