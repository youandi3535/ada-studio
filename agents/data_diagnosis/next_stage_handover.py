"""1단계를 마치고 2단계로 넘기기 — 확정한 해석으로 표를 읽고, 다음 단계들이 쓸 것을 모두 상태에 싣는다."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from ada.core.logger import get_logger
from ada.core.stage_records import add_stage_record
from ada.core.state import PipelineState
from ada.security.pii_masking import Masker
from agents.data_diagnosis.ai_report import trusted_report
from agents.data_diagnosis.saved_diagnosis import (
    case_summary,
    make_passed_mark,
    saved_diagnosis,
    validation_summary,
    with_diagnosis,
)
from agents.data_diagnosis.substep_runner import SubstepRunner, build_screen_view
from agents.data_diagnosis.substep_tasks import build_next_stage_input
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.column_rename import convert_to_new_name
from pipelines.tabular_ml.diagnosis.data_description import build_stage_record
from pipelines.tabular_ml.diagnosis.data_profile_and_card import (
    build_profile_and_card,
    contribute_dataset_and_domain,
    sanitize_for_serialization,
)
from tools.file_store import get_store

log = get_logger("data_diagnosis.handover")
CATEGORY = "tabular_ml"


async def pass_to_next_stage(agent: Any, state: PipelineState, runner: SubstepRunner) -> PipelineState:
    """모든 세부 단계가 끝났다 — 정한 것과 과정을 모두 넘긴다."""
    work = runner.open_final_work()
    report = build_next_stage_input(work)
    plan, target = report["plan"], report["plan"]["target"]
    df, info = work.get_table()
    report.update(
        gate=agent.gate_code,
        round=int(saved_diagnosis(state).get("round") or 0) + 1,
        records=runner.records.make_fingerprint(),
        passed=make_passed_mark(state.file_id, runner.records.make_fingerprint(), target),
        view=build_screen_view(runner),  # 2단계에서 1단계로 돌아와도 지나온 단계를 모두 보고 고칠 수 있다
    )
    responses = dict(state.gate_responses or {})
    # 답은 기록에 옮겨 적었다. 여기 남겨 두면 뒤 단계를 이어 갈 때 같은 행동을 또 적용하려 든다
    responses[agent.gate_code] = {k: v for k, v in (responses.get(agent.gate_code) or {}).items() if k != "user_choice"}
    new = with_diagnosis(state, report).with_update(
        category=CATEGORY,
        gate_responses=responses,
        target_column=convert_to_new_name(plan, target),
        task=report["target"]["type"],
        validation=validation_summary(report),
        user_intent=report["topic"]["title"],
        user_question=work.get_person_notes().text or state.user_question,
        current_gate=None,
        re_loop_count=0,
        error=None,
        next_agent="gate_direction",
    )
    new = add_stage_record(get_store(), new, 1, sanitize_for_serialization(build_stage_record(report)))
    masker = Masker({convert_to_new_name(plan, c): kind for c, kind in report["pii"].items()})
    domain = _describe_domain(report, plan, target)
    table, profile, card = await asyncio.to_thread(_build_profile, df, info, new, plan, domain, masker)
    new = new.with_update(data_profile=sanitize_for_serialization(profile), data_card=card)
    new = contribute_dataset_and_domain(agent, new, table, card, profile, domain, masker)
    agent._run_payload_extra["data_profile"] = {"rows": profile.get("rows"), "cols": profile.get("cols")}
    await _save_to_db(agent, new, report)
    if (new.gate_responses.get("G2") or {}).get("user_choice") is None:
        announce_next_screen(new)
    return new


def _describe_domain(report: dict[str, Any], plan: dict[str, Any], target: str) -> dict[str, Any]:
    said = trusted_report(report)
    meanings = {**(said.get("column_meanings") or {}), **(plan.get("meanings") or {})}
    return {
        "domain": said.get("domain", ""),
        "dataset_summary": said.get("summary", ""),
        "column_meanings": {convert_to_new_name(plan, c): m for c, m in meanings.items()},
        "target_insight": said.get("target_reason", "") if said.get("target") == target else "",
        "domain_confirmed": bool(said.get("domain_confirmed")),
    }


def _build_profile(
    df: Any, info: dict[str, Any], state: PipelineState, plan: dict[str, Any], domain: dict[str, Any], masker: Masker
) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
    table = apply_plan(df, info, plan)
    profile, card = build_profile_and_card(table, state, domain)
    profile["sample_rows"] = masker.rows(profile.get("sample_rows") or [])
    if plan.get("group_column"):  # 같은 대상이 학습·평가 양쪽에 섞이지 않게 나눌 때 쓸 대상
        profile["group_column"] = convert_to_new_name(plan, plan["group_column"])
        profile["group_purpose"] = plan.get("group_purpose")
    if plan.get("intent"):  # 사람이 고른 의도(예측하는 때·기간·성공 기준) — 평가 기준을 정할 때 쓴다
        profile["intent"] = dict(plan["intent"])
    return table, profile, card


async def _save_to_db(agent: Any, state: PipelineState, report: dict[str, Any]) -> None:
    """Job 에 타깃을 남기고, 다음 진단이 참고할 사례를 기억해 둔다. 실패해도 분석은 이어 간다."""
    if agent.session is None:
        return
    try:
        import uuid

        from ada.db.models import Job
        from ada.memory.rag import KBRAG

        job = await agent.session.get(Job, uuid.UUID(str(state.job_id)))
        if job is not None:
            job.category, job.target_column = state.category, state.target_column
            job.user_intent = state.user_intent  # 사람이 정한 주제
        await KBRAG(agent.session).remember_dataset(state.file_id, case_summary(report))
        await agent.session.flush()
    except Exception as e:  # noqa: BLE001
        agent.logger.warning("diagnosis_save_failed", error=str(e)[:200])


def announce_next_screen(state: PipelineState) -> None:
    """2단계 화면을 먼저 띄울 수 있게 요약을 저장한다(후보를 만드는 동안 사람이 읽는다)."""
    try:
        from ada.core.job_progress import get_redis

        dp = state.data_profile or {}
        keys = ("rows", "cols", "columns", "target_dtype", "class_distribution", "domain_analysis", "date_col")
        payload = {
            "gate": "G2", "proposals": [], "g2_pending": True, "category": state.category,
            "target_column": state.target_column, "user_intent": state.user_intent,
            "data_profile": {k: dp.get(k) for k in keys},
            "diagnosis": saved_diagnosis(state), "requested_outputs": [], "output_paths": {},
        }  # fmt: skip
        r = get_redis()
        r.set(f"ada:gate_data:{state.job_id}", json.dumps(payload, ensure_ascii=False, default=str), ex=86400)
        r.set(f"ada:category:{state.job_id}", state.category, ex=86400)
    except Exception as e:  # noqa: BLE001 — 미리 보이는 것뿐이라, 실패해도 2단계는 그대로 이어진다
        log.warning("next_screen_not_announced", error=type(e).__name__)


def show_progress(job_id: str, view: dict[str, Any]) -> None:
    """지금까지 한 것을 화면에 보낸다. 실패해도 진단은 이어 간다."""
    try:
        from ada.core.job_progress import AGENT_PHASE_MAP, publish_progress, publish_stage_partial

        publish_stage_partial(job_id, {"diagnosis_view": view})
        done = sum(s["status"] == "done" for s in view["steps"]) / len(view["steps"])
        now = next((s["name"] for s in view["steps"] if s["status"] != "done"), "")
        low, high = AGENT_PHASE_MAP["data_diagnosis"]
        publish_progress(job_id, "data_diagnosis", now, progress=int(low + (high - low) * done))
    except Exception as e:  # noqa: BLE001
        log.warning("diagnosis_view_not_shown", error=type(e).__name__)
