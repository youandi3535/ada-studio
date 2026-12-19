"""agents.data_diagnosis_agent — 1단계 데이터 진단 에이전트.

파이프라인의 시작점이자 1단계의 유일한 에이전트다.

1. 기본 검진(계산)으로 8단계를 빠짐없이 훑는다 — ``pipelines.tabular_ml.diagnosis``
   여기서 이미 알 수 있는 질문(시트·예측할 열·복제 등)은 조사를 시작하기 전에 사람에게 묻는다.
2. 그 결과를 읽고 **스스로 조사한다** — 어떤 자료인지, 무엇을 예측할지, 어느 열이 의심스러운지 가설을 세우고
   도구(``tools.data_diagnosis_tools``)로 확인한다. 계산으로 알 수 없는 것은 사람에게 묻고(묻는 즉시
   화면에 뜬다), 비슷한 과거 사례도 찾는다.
3. 사람의 답을 받아 다시 판정한다. 통과·주의면 다음 단계로, 보류·거절이면 이유와 고칠 방법을 보여 주고 멈춘다.

판정 기준은 코드에 고정돼 있다. 에이전트는 위험을 더 찾아낼 수만 있고 기준을 낮출 수는 없다.
2번을 마치지 못하면(LLM 연결 안 됨·중간에 끊김) 보류다. 계산 결과만으로는 다음 단계로 넘어가지 않는다.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from typing import Any

from ada.core.state import CATEGORIES, PipelineState
from ada.security.pii_masking import Masker, find_pii_columns, mask_text
from agents.tool_use_loop import Investigation, ToolUsingAgent
from pipelines.tabular_ml.diagnosis.analysis_type_checks import OTHER_ANALYSIS
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.data_profile_and_card import (
    build_profile_and_card,
    contribute_dataset_and_domain,
    sanitize_for_serialization,
)
from pipelines.tabular_ml.diagnosis.diagnose_table import UNKNOWN, VERDICT_LABEL, diagnose, questions_before_ai
from tools.data_diagnosis_tools import DiagnosisTools
from tools.file_store import load_raw_table
from tools.table_reader import TableReadError

CATEGORY = "tabular_ml"

_GOAL = """처음 보는 표를 진단해, 머신러닝으로 분석해도 되는 자료인지 판단할 근거를 모읍니다.
1) 무슨 자료이고 한 행이 무엇을 뜻하는지 알아냅니다.
2) 무엇을 예측하는 것이 자연스러운지 정하고 check_target 으로 확인합니다.
3) 예측하는 시점에는 알 수 없는 열(결과가 나온 뒤에 적히는 값)을 빠짐없이 찾습니다. 점수가 낮아도 열의 뜻을 보고
   의심하고, 찾으면 바로 ask_person(doubt="late") 로 묻고 마지막 답의 late_columns 에도 적습니다.
4) 열 하나를 맞히는 분석으로 풀 수 있는지 봅니다. 맞힐 값이 없거나 추천·생존·글 분석이 맞는 자료면
   analysis 에 적고 target 은 null 로 둡니다.
5) 자동 검진이 놓친 문제(뜻이 이상한 값, 섞인 단위, 이름과 내용이 다른 열, 숨은 반복)를 찾습니다.
계산으로 알 수 없고 결과를 바꾸는 것만 ask_person 으로 묻습니다. 답은 조사가 끝난 뒤에 받습니다.
조심할 점은 add_caution 으로 남깁니다."""

_FINISH = {
    "domain": "자료의 분야(짧게)",
    "summary": "무슨 자료인지 한두 문장",
    "row_meaning": "한 행이 뜻하는 것",
    "analysis": "predict(열 하나 맞히기) | cluster(묶기) | anomaly(정답 없이 이상 찾기) | recommend(추천) "
    "| survival(생존 분석) | causal(인과 분석) | text(글의 뜻)",
    "target": "예측할 열 이름. 정할 수 없으면 null",
    "target_reason": "그 열을 고른 근거 한 문장",
    "late_columns": [
        {"column": "결과가 나온 뒤에 적히는 열 이름", "why": "그렇게 본 이유. 그런 열이 없으면 빈 목록 []"}
    ],
    "column_meanings": {"열 이름": "뜻(한국어, 짧게). 열이 많으면 중요한 30개까지만"},
    "unsure_columns": ["뜻을 확신할 수 없는 열 이름"],
    "past_cases": ["참고한 과거 사례 번호"],
}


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
            answers, target, target_changed = _merge_answers(state, previous)
            settled = (previous.get("plan") or {}).get("target")
            asked_for = _fingerprint(state.file_id, answers, target or settled)
            if previous.get("passed") == asked_for and state.data_profile and _looked_into(previous.get("agent")):
                # 이미 통과한 진단 — 그대로 지나간다. 자료에 없는 열이 타깃으로 들어와 있으면 확정한 타깃으로 되돌린다
                return state.with_update(target_column=settled, current_gate=None, re_loop_count=0)

            try:
                df, info = await asyncio.to_thread(load_raw_table, state, answers.get("sheet"))
            except TableReadError as e:
                return self._stop(state, {**_unreadable(str(e)), "round": _round(previous)})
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
            memo: dict[Any, dict[str, Any]] = {}  # 이번 실행 안에서 같은 점검을 두 번 계산하지 않는다
            purpose = state.user_question or state.user_intent or ""
            report = await asyncio.to_thread(self._judge, df, info, answers, target, pii, agent_part, memo, purpose)
            masker = Masker(report["pii"])  # 사람이 '개인정보가 아니다'라고 답한 열은 빠져 있다
            unfinished = not _looked_into(agent_part)
            target_asked = not moved and bool(previous.get("target_asked"))
            if report["stopped_by_answer"] and (unfinished or target_changed):
                # 사람의 답으로 이미 멈췄다 — 몇 분 걸리는 조사를 해도 결과가 바뀌지 않는다
                report.update(agent=agent_part, sheet=info.get("sheet"), gate=self.gate_code, round=_round(previous))
                report["target_asked"] = target_asked
                return self._stop(state, _remember_target_answers(report, previous))
            if agent_part is None and report["verdict"]["level"] != "reject":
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
                    so_far = _joined(earlier, _agent_part("done", [], {}, kit, report))
                    now = self._judge(df, info, answers, by_person, pii, so_far, memo, purpose)
                    if not by_person:  # 예측할 열을 AI 가 고르는 중이면 그 열에 달린 질문은 아직 정해지지 않았다
                        now["questions"] = [q for q in now["questions"] if not q["by_target"]]
                    _publish_questions(state.job_id, now, _round(previous))

                chosen = None if moved else answers.get("target") or state.target_column  # 이름으로 짐작한 열은 뺀다
                looked = await self._investigate(state, df, info, report, masker, chosen, earlier, memo, live)
                agent_part = _joined(agent_part, looked)  # 이번에 못 마쳤으면 상태도 '못 마침'이 되어 보류된다
                # 사람이 고른 타깃이 항상 먼저다. 에이전트의 제안은 아직 정해지지 않았을 때만 쓴다
                target = target or agent_part["report"].get("target")
                report = await asyncio.to_thread(self._judge, df, info, answers, target, pii, agent_part, memo, purpose)

            report.update(agent=agent_part, sheet=info.get("sheet"), gate=self.gate_code, round=_round(previous))
            report["target_asked"] = target_asked
            _remember_target_answers(report, previous)
            if target_asked and not target and not _looked_into(agent_part):
                _forget_guess(report)  # AI 에게 맡겼는데 아직 조사하지 못했다
            # 처음이거나, 1단계에서 시트·예측할 열을 바꿔 새로 찾은 것이 있으면 사람에게 보여 준다
            first_look = unfinished and _looked_into(agent_part)  # AI 가 이제야 조사를 마쳤다 — 새 질문·주의가 있다
            chosen_here = target_changed and state.target_column != target and report["verdict"]["level"] != "pass"
            carried = target_changed and _show_carried(report)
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
            return _agent_part("failed", steps, {}, kit, report)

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
            steps.append(_step_for_screen(record))
            _publish_steps(state.job_id, steps)

        def check(answer: dict[str, Any]) -> list[str]:
            problems = []
            names = set(kit.facts)
            if not kit.looked:
                problems.append(
                    "도구로 확인한 것이 없습니다. 열을 살펴보고 정답이 새는 열이 있는지 확인한 뒤에 마치세요"
                )
            late = answer.get("late_columns")
            readable = isinstance(late, list) and all(set(_late_columns([x])) & names for x in late)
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
        goal = _GOAL
        if chosen in report["target_options"]:
            goal += f"\n예측할 열은 이미 '{chosen}' (으)로 정해졌습니다. target 에는 이 열을 적습니다."
        if earlier:
            goal += "\n예측할 열이 바뀌어 다시 하는 조사입니다. 새 타깃에서 정답이 새는 열이 있는지 중심으로 봅니다."
        found: Investigation = await self.investigate(
            goal=goal,
            briefing=_briefing(report, masker, asked, kit),
            tools=kit.tools(),
            finish=_FINISH,
            check=check,
            on_step=show,
            max_steps=6 if earlier else None,
            clean=mask_text,
        )
        self._run_payload_extra["diagnosis"] = {"status": found.status, "steps": len(found.trace), "calls": found.calls}
        return _agent_part(found.status, steps, found.result, kit, report)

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
        pii: dict[str, str],
        agent: dict[str, Any] | None,
        memo: dict[Any, dict[str, Any]],
        purpose: str = "",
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
            understanding=_understanding(agent.get("report") or {}),
            purpose=purpose,
            analysis=(agent.get("report") or {}).get("analysis") or "",
            agent_done=_looked_into(agent) if agent else True,  # 조사 전의 1차 판정에는 묻지 않는다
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
            _forget_guess(report)
        target_asked = target_asked and any(q["id"] == "target" for q in questions)
        report.update(
            agent=None, before_ai=True, target_asked=target_asked, sheet=info.get("sheet"), gate=self.gate_code,
            round=_round(previous),
        )  # fmt: skip
        return self._stop(state, _remember_target_answers(report, previous))

    def _stop(self, state: PipelineState, report: dict[str, Any]) -> PipelineState:
        """사람의 확인을 기다린다."""
        responses = dict(state.gate_responses or {})
        responses[self.gate_code] = {"proposals": [], "awaiting_decision": True, "auto_resolved": False}
        return _with_diagnosis(state, report).with_update(
            category=CATEGORY,
            gate_responses=responses,
            current_gate=self.gate_code,
            re_loop_count=0,
            validation=_validation(report),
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
        report["passed"] = _fingerprint(state.file_id, report["answers"], target)
        responses = dict(state.gate_responses or {})
        # 답은 진단 결과에 옮겨 적었다. 여기 남겨 두면 나중에 2단계에서 바꾼 타깃을 옛 답이 되돌려 놓는다
        seen = responses.get(self.gate_code) or {}
        responses[self.gate_code] = {k: v for k, v in seen.items() if k != "user_choice"}
        new = _with_diagnosis(state, report).with_update(
            category=CATEGORY,
            gate_responses=responses,
            target_column=target,
            task=report["target"]["type"],
            validation=_validation(report),
            current_gate=None,
            re_loop_count=0,
            error=None,
            next_agent="gate_direction",
        )
        agent_report = _trusted_report(report)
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
            profile["id_like_columns"] = [c for c in plan["id_columns"] if c in table.columns]
            profile["sample_rows"] = masker.rows(profile.get("sample_rows") or [])
            return table, profile, card

        table, profile, card = await asyncio.to_thread(build)
        new = new.with_update(data_profile=sanitize_for_serialization(profile), data_card=card)
        new = contribute_dataset_and_domain(self, new, table, card, profile, domain, masker)
        self._run_payload_extra["data_profile"] = {"rows": profile.get("rows"), "cols": profile.get("cols")}
        await self._save_to_db(new, report)
        if (new.gate_responses.get("G2") or {}).get("user_choice") is None:
            _announce_next_screen(new)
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
            await KBRAG(self.session).remember_dataset(state.file_id, _case_summary(report))
            await self.session.flush()
        except Exception as e:  # noqa: BLE001
            self.logger.warning("diagnosis_save_failed", error=str(e)[:200])


# ---------------------------------------------------------------------------
# 상태 읽고 쓰기
# ---------------------------------------------------------------------------
def saved_diagnosis(state: Any) -> dict[str, Any]:
    tabular = (getattr(state, "category_extras", None) or {}).get("tabular") or {}
    return tabular.get("diagnosis") or {}


def _looked_into(agent: dict[str, Any] | None) -> bool:
    """에이전트가 조사를 했는지. 연결이 안 됐거나 답을 내지 못한 조사는 진단으로 치지 않는다."""
    return (agent or {}).get("status") in ("done", "out_of_steps")


def _round(previous: dict[str, Any]) -> int:
    """몇 번째 판정인지 — 화면이 방금 보낸 답의 결과인지 구분하는 데 쓴다."""
    return int(previous.get("round") or 0) + 1


def _with_diagnosis(state: PipelineState, report: dict[str, Any]) -> PipelineState:
    extras = dict(state.category_extras or {})
    extras["tabular"] = {**(extras.get("tabular") or {}), "diagnosis": sanitize_for_serialization(report)}
    return state.with_update(category_extras=extras)


def _input_problem(state: PipelineState) -> str | None:
    if not state.file_id:
        return "file_id 누락"
    if state.category not in CATEGORIES and state.category not in ("pending", "auto"):
        return f"유효하지 않은 카테고리: {state.category}"
    return None


def _merge_answers(state: PipelineState, previous: dict[str, Any]) -> tuple[dict[str, Any], str | None, bool]:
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


def _remember_target_answers(report: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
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


def _forget_guess(report: dict[str, Any]) -> None:
    """이름으로 짐작했을 뿐인 예측할 열을 지운다. 그 열을 두고 묻거나 찾은 것도 함께 지운다."""
    gone = {q["title"] for q in report["questions"] if q["by_target"]}
    report["plan"].update(target=None, target_rule=None)
    report.update(target=None, inputs=[], assumptions=[])
    report["questions"] = [q for q in report["questions"] if not q["by_target"]]
    report["findings"] = [f for f in report["findings"] if f["step"] != 7]
    report["verdict"]["reasons"] = [x for x in report["verdict"]["reasons"] if x not in gone]
    report["answers"] = {q["id"]: q["answer"] for q in report["questions"] if q["answer"] is not None}


def _show_carried(report: dict[str, Any]) -> bool:
    """앞 타깃에서 뺀 열은 새 타깃에서도 일단 빼 두고, 그대로 뺄지 사람에게 다시 보인다."""
    for q in report["questions"]:
        if q["id"] == "future_cols" and q["answer"]:
            q["confirm"] = True
            q["why"] = (
                "예측할 열을 바꾸기 전에 뺀 열을 골라 두었습니다. 새로 예측할 값보다 먼저 아는 열이면 풀어 주세요."
            )
            return True
    return False


def _texts(value: Any) -> list[str]:
    """LLM 이 목록 대신 다른 모양을 줘도 글자 목록으로 읽는다."""
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _late_columns(value: Any) -> dict[str, str]:
    """{열: 이유}. LLM 이 이름만 적어도 읽는다."""
    out = {}
    for item in value if isinstance(value, list) else []:
        column = item.get("column") if isinstance(item, dict) else item
        if isinstance(column, str):
            out[column] = str(item.get("why") or "")[:240] if isinstance(item, dict) else ""
    return out


def _agent_part(
    status: str, steps: list[dict[str, Any]], answer: dict[str, Any], kit: DiagnosisTools, report: dict[str, Any]
) -> dict[str, Any]:
    """에이전트의 마지막 답을 정해진 모양으로 옮긴다. 자료에 없는 열과 모양이 다른 값은 버린다."""
    meanings = answer.get("column_meanings")
    meanings = meanings if isinstance(meanings, dict) else {}
    target = answer.get("target")
    if status == "out_of_steps" and not answer.get("summary"):
        status = "failed"  # 차례를 다 쓰고도 무슨 자료인지 답하지 못했다 — 진단으로 치지 않는다
    if status in ("done", "out_of_steps") and not kit.looked:
        status = "failed"  # 자료를 한 번도 들여다보지 않은 답이다
    asked = {q["column"] for q in kit.questions if q["doubt"] == "late"}
    late = [
        {"column": c, "doubt": "late", "why": why}
        for c, why in _late_columns(answer.get("late_columns")).items()
        if c in kit.facts and c not in asked
    ]
    return {
        "status": status,
        "steps": steps,
        "report": {
            "domain": str(answer.get("domain") or "")[:80],
            "summary": str(answer.get("summary") or "")[:400],
            "row_meaning": str(answer.get("row_meaning") or "")[:200],
            "analysis": _analysis(answer.get("analysis")),
            "target": target if isinstance(target, str) and target in report["target_options"] else None,
            "target_reason": str(answer.get("target_reason") or "")[:300],
            "column_meanings": {str(k): str(v)[:120] for k, v in meanings.items() if str(k) in kit.facts},
            "unsure_columns": [c for c in _texts(answer.get("unsure_columns")) if c in kit.facts],
        },
        "questions": [*(q for q in kit.questions if q["column"] not in {x["column"] for x in late}), *late],
        "cautions": kit.notes,
        "past_cases": [c for c in _texts(answer.get("past_cases")) if c in kit.cited],
    }


def _analysis(value: Any) -> str:
    """에이전트가 적은 분석 종류. 'recommend(추천)' 처럼 설명을 붙여 적어도 읽는다."""
    word = str(value or "").strip().lower().split("(")[0].strip()
    return word if word in OTHER_ANALYSIS else "predict" if word == "predict" else ""


def _joined(old: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """타깃이 바뀌어 다시 조사해도 앞 조사에서 묻고 적어 둔 것은 남긴다 — 사람이 뺀 열이 되살아나지 않게."""
    if not old:
        return new
    asked = {q["column"] for q in new["questions"]}
    noted = {c["text"] for c in new["cautions"]}
    before, after = old.get("report") or {}, new["report"]
    return {
        **new,
        "questions": [q for q in old.get("questions") or [] if q["column"] not in asked] + new["questions"],
        "cautions": [c for c in old.get("cautions") or [] if c["text"] not in noted] + new["cautions"],
        "past_cases": list(dict.fromkeys([*(old.get("past_cases") or []), *new["past_cases"]])),
        "report": {
            **{k: after[k] or before.get(k) for k in ("domain", "summary", "row_meaning")},
            "analysis": after["analysis"],
            "target": after["target"],
            "target_reason": after["target_reason"],
            "column_meanings": {**(before.get("column_meanings") or {}), **after["column_meanings"]},
            "unsure_columns": list(dict.fromkeys([*(before.get("unsure_columns") or []), *after["unsure_columns"]])),
        },
    }


def _understanding(agent_report: dict[str, Any]) -> str:
    """사람이 맞는지 확인할 AI 의 설명."""
    summary, row = agent_report.get("summary"), agent_report.get("row_meaning")
    return f"{summary} 한 행의 뜻: {row or '알아내지 못함'}" if summary else ""


def _trusted_report(report: dict[str, Any]) -> dict[str, Any]:
    """뒤 단계에 넘길 AI 의 설명. 사람이 틀렸다고 하면 넘기지 않는다."""
    if report["answers"].get("understanding") == "wrong":
        return {}
    return (report.get("agent") or {}).get("report") or {}


def _fingerprint(file_id: str, answers: dict[str, Any], target: str | None) -> str:
    body = json.dumps([file_id, {**answers, "target": target}], ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def _validation(report: dict[str, Any]) -> dict[str, Any]:
    level = report["verdict"]["level"]
    return {
        "is_valid": level in ("pass", "caution"),
        "errors": list(report["verdict"]["reasons"]),
        "warnings": [f["text"] for f in report["findings"] if f["level"] in ("caution", "strong")],
        "verdict": level,
    }


def _unreadable(reason: str) -> dict[str, Any]:
    """표로 읽을 수 없는 파일 — 오류가 아니라 '거절'이라는 진단 결과다."""
    return {
        "verdict": {"level": "reject", "label": "거절", "reasons": [reason]},
        "table": {}, "columns": [], "target": None, "target_options": [], "inputs": [], "questions": [], "answers": {},
        "assumptions": [], "plan": {}, "agent": None, "gate": "G1",
        "findings": [{"step": 1, "code": "unreadable", "level": "reject", "text": reason, "columns": [],
                      "fix": "엑셀에서 CSV(UTF-8)로 다시 저장해 올려 주세요."}],
    }  # fmt: skip


def _case_summary(report: dict[str, Any]) -> str:
    """다음 진단이 참고할 한 덩어리 글. 실제 값은 넣지 않고 열 이름과 결정만 남긴다."""
    agent = _trusted_report(report)
    plan, target = report["plan"], report["target"] or {}
    answered = [q for q in report["questions"] if q["answer"] is not None and q["id"] != "target"]
    decisions = [f"{q['title']} → {_label(q)}" for q in answered]
    parts = [
        f"분야: {agent.get('domain') or '미확인'}. {agent.get('summary') or ''}",
        f"열: {', '.join(c['name'] for c in report['columns'][:25])}",
        f"예측: {target.get('name')} ({target.get('type')}), {report['table'].get('rows')}행",
        f"뺀 열: {', '.join(plan.get('exclude') or []) or '없음'}",
        f"사람의 결정: {' / '.join(decisions[:8]) or '없음'}",
    ]
    return "\n".join(parts)[:1000]


def _label(q: dict[str, Any]) -> str:
    if q["by_target"] and not q["column"]:  # 정답의 뜻을 묻는 질문은 선택지 글에 실제 값이 들어 있다
        return str(q["answer"]) or "없음"
    labels = {o["value"]: o["label"] for o in q["options"]}
    picked = q["answer"] if isinstance(q["answer"], list) else [q["answer"]]
    return ", ".join(str(labels.get(v, v)) for v in picked) or "없음"


# ---------------------------------------------------------------------------
# 에이전트에게 줄 자료 · 화면에 보일 자료
# ---------------------------------------------------------------------------
def _briefing(report: dict[str, Any], masker: Masker, asked: str, kit: DiagnosisTools) -> str:
    """기본 검진 요약. 개인정보 값은 들어가지 않는다."""
    lines = []
    for c in report["columns"][:80]:
        bits = [c["kind"], c["role"], f"종류 {c['n_unique']}", f"빈 값 {c['missing']:.0%}"]
        if c.get("pii"):
            bits.append(f"개인정보({c['pii']})")
        if c.get("stats"):
            bits.append(f"{c['stats']['min']:g}~{c['stats']['max']:g}")
        elif c.get("top"):
            bits.append("예: " + ", ".join(str(masker.value(c["name"], v, limit=20)) for v, _ in c["top"][:4]))
        lines.append(f"- {c['name']}: {' | '.join(bits)}")
    if len(report["columns"]) > 80:
        lines.append(f"- … 외 {len(report['columns']) - 80}개 열")
    table, scores = report["table"], (report["target"] or {}).get("scores") or {}
    return "\n".join(
        [
            f"사용자가 적은 목적: {asked[:300] or '없음'}",
            f"크기: {table['rows']:,}행 x {table['cols']}열",
            "열:",
            *lines,
            "자동 검진에서 찾은 것:",
            *(f"- [{f['level']}] {f['text']}" for f in report["findings"] if f["code"] not in ("label_variants",)),
            "사람에게 이미 묻기로 한 것: " + (" / ".join(q["title"] for q in report["questions"]) or "없음"),
            f"예측할 값으로 쓸 수 있는 열: {report['target_options'][:40]}",
            f"이름으로 짐작한 예측 대상: {(report['target'] or {}).get('name') or '정하지 못함'}",
            f"그 대상을 혼자서 맞히는 정도(0~1): {dict(list(scores.items())[:8]) or '아직 계산하지 않음'}",
        ]
    )


_TOOL_LABEL = {
    "look_at_columns": "열 살펴보기",
    "show_rows": "실제 행 보기",
    "compare": "두 열 비교",
    "look_at_repeats": "반복 확인",
    "check_target": "예측 대상 점검",
    "check_leak": "정답이 새는지 확인",
    "test_formula": "계산식인지 확인",
    "search_past_cases": "과거 사례 찾기",
    "ask_person": "사람에게 질문",
    "add_caution": "주의 사항 기록",
}


def _step_for_screen(record: dict[str, Any]) -> dict[str, Any]:
    def args(a: dict[str, Any]) -> str:
        keys = ("names", "column", "name", "a", "b", "target", "query", "columns")
        shown = [v for k, v in a["args"].items() if k in keys]
        return ", ".join(str(x) for v in shown for x in (v if isinstance(v, list) else [v]))[:120]

    return {
        "step": record["step"],
        "thought": record["thought"],
        "actions": [
            {"label": _TOOL_LABEL.get(a["tool"], a["tool"]), "on": args(a), "ok": "error" not in a}
            for a in record["actions"]
        ],
        "finished": bool(record.get("finished")),
    }


def _publish_steps(job_id: str, steps: list[dict[str, Any]]) -> None:
    try:
        from orchestrator.runner import AGENT_PHASE_MAP, publish_progress, publish_stage_partial

        publish_stage_partial(job_id, {"diagnosis_steps": steps})
        low, high = AGENT_PHASE_MAP["data_diagnosis"]
        share = min(0.9, 0.2 + 0.7 * len(steps) / DataDiagnosisAgent.max_steps)
        publish_progress(job_id, "data_diagnosis", "자료를 조사하는 중", progress=int(low + (high - low) * share))
    except Exception:  # noqa: BLE001 — 화면 표시는 진단에 영향을 주지 않는다
        pass


def _publish_questions(job_id: str, report: dict[str, Any], number: int) -> None:
    """조사하는 동안 사람이 먼저 답할 질문을 화면에 띄운다. number 는 이 조사의 회차 — 화면이 지난 질문과 구분한다."""
    ready = [q for q in report["questions"] if q["blocking"] and q["answer"] is None and q["id"] != "target"]
    if report["verdict"]["level"] == "reject" or not ready:
        return
    try:
        from orchestrator.runner import publish_stage_partial

        waiting = {"round": number, "items": sanitize_for_serialization(ready)}
        publish_stage_partial(job_id, {"diagnosis_questions": waiting})
    except Exception:  # noqa: BLE001 — 화면 표시는 진단에 영향을 주지 않는다
        pass


def _announce_next_screen(state: PipelineState) -> None:
    """2단계 화면을 먼저 띄울 수 있게 요약을 저장한다(후보를 만드는 동안 사람이 읽는다)."""
    try:
        from orchestrator.runner import get_redis

        dp = state.data_profile or {}
        keys = ("rows", "cols", "columns", "target_dtype", "class_distribution", "domain_analysis", "date_col")
        payload = {
            "gate": "G2", "proposals": [], "g2_pending": True, "category": state.category,
            "target_column": state.target_column, "data_profile": {k: dp.get(k) for k in keys},
            "diagnosis": saved_diagnosis(state), "requested_outputs": [], "output_paths": {},
        }  # fmt: skip
        r = get_redis()
        r.set(f"ada:gate_data:{state.job_id}", json.dumps(payload, ensure_ascii=False, default=str), ex=86400)
        r.set(f"ada:category:{state.job_id}", state.category, ex=86400)
    except Exception:  # noqa: BLE001
        pass
