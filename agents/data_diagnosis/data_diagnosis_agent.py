"""agents.data_diagnosis.data_diagnosis_agent — 1단계 데이터 진단 에이전트.

파이프라인의 시작점이자 1단계의 유일한 에이전트다.

1. 기본 검진(계산)으로 8단계를 빠짐없이 훑는다 — ``pipelines.tabular_ml.diagnosis``
   여기서 이미 알 수 있는 질문(시트·예측할 열·복제 등)은 조사를 시작하기 전에 사람에게 묻는다.
2. 그 결과를 읽고 **스스로 조사한다** — 어떤 자료인지, 무엇을 예측할지, 어느 열이 의심스러운지 가설을 세우고
   도구(``agents.data_diagnosis.diagnosis_tools``)로 확인한다. 계산으로 알 수 없는 것은 사람에게 묻고(묻는 즉시
   화면에 뜬다), 비슷한 과거 사례도 찾는다.
3. 사람의 답을 받아 다시 판정한다. 통과·주의면 다음 단계로, 보류·거절이면 이유와 고칠 방법을 보여 주고 멈춘다.

판정 기준은 코드에 고정돼 있다. 에이전트는 위험을 더 찾아낼 수만 있고 기준을 낮출 수는 없다.
1번에서 이미 자격 미달이면 조사하지 않고 이유와 함께 바로 거절한다. 조사는 거절을 풀 수 없다.
2번을 마치지 못하면(LLM 연결 안 됨·중간에 끊김) 보류다. 계산 결과만으로는 다음 단계로 넘어가지 않는다.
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
from agents.data_diagnosis.investigation_prompt import GOAL, finish_for, write_briefing
from agents.data_diagnosis.person_answers import forget_guess, merge_answers, remember_target_answers, show_carried
from agents.data_diagnosis.progress_display import (
    announce_next_screen,
    publish_questions,
    publish_steps,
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
from pipelines.tabular_ml.diagnosis.data_profile_and_card import (
    build_profile_and_card,
    contribute_dataset_and_domain,
    sanitize_for_serialization,
)
from pipelines.tabular_ml.diagnosis.diagnose_table import VERDICT_LABEL, diagnose
from pipelines.tabular_ml.diagnosis.diagnosis_report import questions_before_ai
from tools.file_store import load_raw_table
from tools.table_reader import TableReadError

CATEGORY = "tabular_ml"


class DataDiagnosisAgent(ToolUsingAgent):
    """자료를 조사하고, 사람에게 묻고, 분석할 수 있는지 판정한다."""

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
                df, info = await asyncio.to_thread(load_raw_table, state, answers.get("sheet"))
            except TableReadError as e:
                return self._stop(state, {**unreadable_report(str(e)), "round": next_round(previous)})
            except Exception as e:  # noqa: BLE001 — 파일 저장소 오류 등 자료 탓이 아닌 실패
                return state.with_update(error=f"file load failed: {e}", next_agent="error_recovery")

            waited = bool(previous.get("waiting_table"))  # 앞 차례에는 어느 표인지만 물었다
            moved = bool(previous) and not waited and previous.get("sheet") != info.get("sheet")
            if moved:  # 다른 표는 다른 자료다 — 앞 표의 답을 쓰지 않는다
                answers, target, target_changed = {"sheet": info.get("sheet")}, None, False
            elif target is None and settled in (previous.get("target_options") or []):
                target = settled  # 화면에 보여 주고 넘어간 타깃은, 뒤늦게 연결된 AI 가 바꾸지 못한다
            pii = await asyncio.to_thread(find_pii_columns, df)
            agent_part = None if moved else previous.get("agent")
            looked_for = None if moved else previous.get("looked_for")  # AI 가 조사할 때의 예측할 열
            if target and looked_for and target != looked_for and looked_into(agent_part):
                target_changed = True  # 앞 차례에 바꿨지만 답 때문에 멈춰, 새 열로는 아직 조사하지 못했다
            memo: dict[Any, dict[str, Any]] = {}  # 이번 실행 안에서 같은 점검을 두 번 계산하지 않는다
            purpose = state.user_question or state.user_intent or ""
            today = (previous.get("plan") or {}).get("today", "")  # 며칠 뒤에 답해도 처음 진단한 날을 기준으로 본다
            judge = partial(self._judge, df, info, answers, pii=pii, memo=memo, purpose=purpose, today=today)
            report = await asyncio.to_thread(judge, target, agent_part)
            masker = Masker(report["pii"])  # 사람이 '개인정보가 아니다'라고 답한 열은 빠져 있다
            unfinished = not looked_into(agent_part)
            target_asked = not moved and bool(previous.get("target_asked"))
            settled_already = report["stopped_by_answer"] or report["verdict"]["level"] == "reject"
            if settled_already and (unfinished or target_changed):
                # 자격 미달이거나 사람의 답으로 이미 멈췄다 — 몇 분 걸리는 조사를 해도 결과가 바뀌지 않는다
                report.update(
                    agent=agent_part, sheet=info.get("sheet"), gate=self.gate_code, round=next_round(previous)
                )
                report.update(target_asked=target_asked, looked_for=looked_for)
                return self._stop(state, remember_target_answers(report, previous))
            if agent_part is None:
                # 계산만으로 아는 질문은 몇 분 걸리는 조사 전에 바로 묻는다
                usable = target in report["target_options"]
                ask_target = not usable if target else not target_asked
                ask_first = questions_before_ai(report, ask_target, target_set=usable)
                if ask_first:
                    target_asked = target_asked or ask_target
                    return self._ask_before_ai(state, report, ask_first, previous, info, bool(target), target_asked)
            if unfinished or target_changed:
                earlier = agent_part if target_changed and not unfinished else None

                by_person = target

                def live(kit: DiagnosisTools) -> None:
                    """조사하며 생긴 질문을 바로 띄운다."""
                    so_far = join_agent_parts(earlier, build_agent_part("done", [], {}, kit, report))
                    now = judge(by_person, so_far)
                    if not by_person:  # 예측할 열을 AI 가 고르는 중이면 그 열에 달린 질문은 아직 정해지지 않았다
                        now["questions"] = [q for q in now["questions"] if not q["by_target"]]
                    publish_questions(state.job_id, now, next_round(previous))

                chosen = None if moved else answers.get("target") or state.target_column  # 이름으로 짐작한 열은 뺀다
                looked = await self._investigate(state, df, info, report, masker, chosen, earlier, memo, live)
                agent_part = join_agent_parts(agent_part, looked)  # 이번에 못 마쳤으면 상태도 '못 마침'이 되어 보류된다
                # 사람이 고른 타깃이 항상 먼저다. 에이전트의 제안은 아직 정해지지 않았을 때만 쓴다
                target = target or agent_part["report"].get("target")
                report = await asyncio.to_thread(judge, target, agent_part)
                if looked_into(looked):
                    looked_for = report["plan"]["target"]

            report.update(agent=agent_part, sheet=info.get("sheet"), gate=self.gate_code, round=next_round(previous))
            report.update(target_asked=target_asked, looked_for=looked_for)
            remember_target_answers(report, previous)
            if target_asked and not target and not looked_into(agent_part):
                forget_guess(report)  # AI 에게 맡겼는데 아직 조사하지 못했다
            # 처음이거나, 1단계에서 시트·예측할 열을 바꿔 새로 찾은 것이 있으면 사람에게 보여 준다
            first_look = unfinished and looked_into(agent_part)  # AI 가 이제야 조사를 마쳤다 — 새 질문·주의가 있다
            chosen_here = target_changed and state.target_column != target and report["verdict"]["level"] != "pass"
            carried = target_changed and show_carried(report)
            stay = not previous or moved or waited or first_look or chosen_here or carried
            if stay or report["verdict"]["level"] in ("hold", "reject"):
                return self._stop(state, report)
            return await self._pass(state, df, info, report, masker)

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
        live: Callable[[DiagnosisTools], None],
    ) -> dict[str, Any]:
        kit = await asyncio.to_thread(DiagnosisTools, df, info, report, masker, self._search_past_cases, memo)
        steps: list[dict[str, Any]] = []

        def show_questions() -> None:
            try:
                live(kit)
            except Exception as e:  # noqa: BLE001 — 먼저 띄우지 못해도 조사가 끝나면 다시 묻는다
                self.logger.warning("diagnosis_early_questions_failed", error=f"{type(e).__name__}: {e}"[:200])

        kit.on_question = show_questions
        await asyncio.to_thread(show_questions)
        try:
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
        self._run_payload_extra["diagnosis"] = {"status": found.status, "steps": len(found.trace), "calls": found.calls}
        return build_agent_part(found.status, steps, found.result, kit, report)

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
        *,
        pii: dict[str, str],
        memo: dict[Any, dict[str, Any]],
        purpose: str = "",
        today: str = "",
    ) -> dict[str, Any]:
        agent = agent or {}
        return diagnose(
            df,
            info,
            answers=answers,
            target=target or (agent.get("report") or {}).get("target"),
            pii=pii,
            extra_questions=agent.get("questions") or (),
            extra_cautions=agent.get("cautions") or (),
            understanding=understanding_text(agent.get("report") or {}),
            purpose=purpose,
            analysis=(agent.get("report") or {}).get("analysis") or "",
            agent_done=looked_into(agent) if agent else True,  # 조사 전의 1차 판정에는 묻지 않는다
            today=today,
            memo=memo,
        )

    def _ask_before_ai(
        self,
        state: PipelineState,
        report: dict[str, Any],
        questions: list[dict[str, Any]],
        previous: dict[str, Any],
        info: dict[str, Any],
        target_given: bool,
        target_asked: bool,
    ) -> PipelineState:
        """조사를 시작하기 전에 멈추고 묻는다. 답이 오면 그 답으로 정리한 표를 AI 가 조사한다."""
        report["by_target"] = [q["id"] for q in report["questions"] if q["by_target"]]
        report["questions"] = questions
        report["verdict"] = {
            "level": "hold",
            "label": VERDICT_LABEL["hold"],
            "reasons": [q["title"] for q in questions if q["answer"] is None],
        }
        if not target_given:
            forget_guess(report)
        target_asked = target_asked and any(q["id"] == "target" for q in questions)
        report.update(
            agent=None, before_ai=True, target_asked=target_asked, sheet=info.get("sheet"), gate=self.gate_code,
            round=next_round(previous),
        )  # fmt: skip
        return self._stop(state, remember_target_answers(report, previous))

    def _stop(self, state: PipelineState, report: dict[str, Any]) -> PipelineState:
        """사람의 확인을 기다린다."""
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
            "column_meanings": agent_report.get("column_meanings") or {},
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


def _input_problem(state: PipelineState) -> str | None:
    if not state.file_id:
        return "file_id 누락"
    if state.category not in CATEGORIES and state.category not in ("pending", "auto"):
        return f"유효하지 않은 카테고리: {state.category}"
    return None
