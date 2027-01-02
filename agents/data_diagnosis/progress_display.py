"""정하고 조사하는 과정을 화면에 띄우기. 실패해도 진단에는 영향을 주지 않는다."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from ada.core.logger import get_logger
from ada.core.state import PipelineState
from agents.data_diagnosis.diagnosis_tools import TOOL_LABEL
from agents.data_diagnosis.live_scenes import TARGET, Scene, replace_internal_words
from agents.data_diagnosis.saved_diagnosis import answer_label, saved_diagnosis

log = get_logger("data_diagnosis.screen")


def step_for_screen(record: dict[str, Any]) -> dict[str, Any]:
    def format_arguments(a: dict[str, Any]) -> str:
        keys = ("names", "column", "name", "a", "b", "target", "query", "columns")
        shown = [v for k, v in a["args"].items() if k in keys]
        return ", ".join(str(x) for v in shown for x in (v if isinstance(v, list) else [v]))[:120]

    return {
        "step": record["step"],
        "thought": replace_internal_words(record["thought"]),
        "actions": [
            {"label": TOOL_LABEL.get(a["tool"], a["tool"]), "on": format_arguments(a), "ok": "error" not in a}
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


class LiveScreen:
    """진단하는 동안 화면에 보이는 장면들. 같은 번호의 장면은 새 것으로 바뀌고, 지난 장면은 남아 다시 볼 수 있다."""

    def __init__(self, job_id: str, scenes: list[Scene] | None = None) -> None:
        self.job_id = job_id
        self.scenes = [s for s in scenes or [] if s["id"] != "verdict"]  # 판정은 이번에 다시 한다
        if self.scenes:
            self._publish_scene()

    def has_scene(self, sid: str) -> bool:
        return any(s["id"] == sid for s in self.scenes)

    def clear_scenes(self) -> None:
        self.scenes = []

    def drop_target(self) -> None:
        """맞힐 값이 바뀌었다 — 앞의 값으로 본 장면은 더 맞지 않는다."""
        self.scenes = [s for s in self.scenes if s["at"] < TARGET]

    def say_progress(self, doing: str) -> None:
        """장면은 그대로 두고 지금 하는 일만 알린다."""
        self._publish_scene(doing)

    def show_scene(self, make: Callable[[], Scene | None], share: float) -> None:
        """장면을 만들어 내보낸다. 그리다 실패해도 진단은 이어 간다. share: 1단계를 얼마나 했는지(0~1)."""
        try:
            new = make()
            if new is None:
                return
            # 저장할 수 없는 값(빈 값·무한대)이 섞이면 화면 전체가 멈춘다
            new = json.loads(json.dumps(new, ensure_ascii=False, allow_nan=False).encode("utf-8", "replace"))
        except Exception as e:  # noqa: BLE001
            log.warning("live_scene_failed", error=f"{type(e).__name__}: {e}"[:200])
            return
        at = next((i for i, s in enumerate(self.scenes) if s["id"] == new["id"]), None)
        if at is None:
            self.scenes.append(new)
        else:
            self.scenes[at] = new
        self._publish_scene(new["doing"], share)

    def _publish_scene(self, doing: str = "", share: float | None = None) -> None:
        try:
            from orchestrator.runner import AGENT_PHASE_MAP, publish_progress, publish_stage_partial

            publish_stage_partial(self.job_id, {"diagnosis_scenes": self.scenes, "diagnosis_doing": doing})
            if share is not None:
                low, high = AGENT_PHASE_MAP["data_diagnosis"]
                publish_progress(self.job_id, "data_diagnosis", doing, progress=int(low + (high - low) * share))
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
            "target_column": state.target_column, "user_intent": state.user_intent,
            "data_profile": {k: dp.get(k) for k in keys},
            "diagnosis": saved_diagnosis(state), "requested_outputs": [], "output_paths": {},
        }  # fmt: skip
        r = get_redis()
        r.set(f"ada:gate_data:{state.job_id}", json.dumps(payload, ensure_ascii=False, default=str), ex=86400)
        r.set(f"ada:category:{state.job_id}", state.category, ex=86400)
    except Exception:  # noqa: BLE001
        pass
