"""정하고 조사하는 과정을 화면에 띄우기. 실패해도 진단에는 영향을 주지 않는다."""

from __future__ import annotations

import json
from typing import Any

from ada.core.state import PipelineState
from agents.data_diagnosis.diagnosis_tools import TOOL_LABEL
from agents.data_diagnosis.saved_diagnosis import answer_label, saved_diagnosis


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


def step_for_decisions(
    questions: list[dict[str, Any]], report: dict[str, Any], decided: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """AI 가 스스로 정한 한 차례 — 무엇을 어떻게 정했는지."""
    now = {q["id"]: q for q in [*questions, *report["questions"]]}
    done = [f"{now[k]['title']} → {answer_label(now[k], d['value'])}" for k, d in decided.items()
            if k in now and d["value"] is not None]  # fmt: skip
    left = [now[k]["title"] for k, d in decided.items() if k in now and d["value"] is None]
    parts = [" / ".join(done[:6]) + (f" 외 {len(done) - 6}개" if len(done) > 6 else "")] if done else []
    if left:
        parts.append("스스로 정하지 못한 것: " + " / ".join(left[:4]))
    head = "스스로 정했습니다. " if done else ""
    return {"step": 0, "thought": head + " · ".join(parts), "actions": [], "finished": False}


def publish_steps(job_id: str, steps: list[dict[str, Any]], max_steps: int) -> None:
    try:
        from orchestrator.runner import AGENT_PHASE_MAP, publish_progress, publish_stage_partial

        publish_stage_partial(job_id, {"diagnosis_steps": steps})
        low, high = AGENT_PHASE_MAP["data_diagnosis"]
        share = min(0.9, 0.2 + 0.7 * len(steps) / max_steps)
        publish_progress(job_id, "data_diagnosis", "자료를 조사하는 중", progress=int(low + (high - low) * share))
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
