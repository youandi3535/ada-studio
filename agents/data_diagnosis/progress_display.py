"""조사하는 과정과 질문을 화면에 띄우기. 실패해도 진단에는 영향을 주지 않는다."""

from __future__ import annotations

import json
from typing import Any

from ada.core.state import PipelineState
from agents.data_diagnosis.diagnosis_tools import TOOL_LABEL
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from pipelines.tabular_ml.diagnosis.data_profile_and_card import sanitize_for_serialization


def step_for_screen(record: dict[str, Any]) -> dict[str, Any]:
    def args(a: dict[str, Any]) -> str:
        keys = ("names", "column", "name", "a", "b", "target", "query", "columns")
        shown = [v for k, v in a["args"].items() if k in keys]
        return ", ".join(str(x) for v in shown for x in (v if isinstance(v, list) else [v]))[:120]

    return {
        "step": record["step"],
        "thought": record["thought"],
        "actions": [
            {"label": TOOL_LABEL.get(a["tool"], a["tool"]), "on": args(a), "ok": "error" not in a}
            for a in record["actions"]
        ],
        "finished": bool(record.get("finished")),
    }


def publish_steps(job_id: str, steps: list[dict[str, Any]], max_steps: int) -> None:
    try:
        from orchestrator.runner import AGENT_PHASE_MAP, publish_progress, publish_stage_partial

        publish_stage_partial(job_id, {"diagnosis_steps": steps})
        low, high = AGENT_PHASE_MAP["data_diagnosis"]
        share = min(0.9, 0.2 + 0.7 * len(steps) / max_steps)
        publish_progress(job_id, "data_diagnosis", "자료를 조사하는 중", progress=int(low + (high - low) * share))
    except Exception:  # noqa: BLE001 — 화면 표시는 진단에 영향을 주지 않는다
        pass


def publish_questions(job_id: str, report: dict[str, Any], number: int) -> None:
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


def announce_next_screen(state: PipelineState) -> None:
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
