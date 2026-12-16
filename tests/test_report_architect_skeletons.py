"""보고서 Skeleton 허용 목록은 실제 등록부와 같아야 한다(어긋나면 매번 불필요한 LLM 호출)."""

from __future__ import annotations

from ada.core.state import PipelineState


def test_allowed_skeletons_follow_registry():
    from agents.report_architect import ALLOWED_SKELETONS
    from outputs.architect.skeletons import SKELETON_REGISTRY

    assert set(ALLOWED_SKELETONS) == set(SKELETON_REGISTRY)


async def test_single_skeleton_skips_llm(monkeypatch):
    """등록된 Skeleton 이 1종이면 LLM 재선정을 부르지 않는다."""
    from agents.report_architect import ReportArchitectAgent

    calls: list[str] = []

    async def _llm_pick(self, ctx, heuristic):
        calls.append(heuristic)
        return heuristic

    monkeypatch.setattr(ReportArchitectAgent, "_llm_pick_skeleton", _llm_pick)
    agent = ReportArchitectAgent()
    agent.log_agent_run = lambda state: _NoRunLog()
    state = PipelineState(job_id="00000000-0000-0000-0000-0000000000bb", file_id="f.csv", category="tabular_ml")
    await agent(state)
    assert calls == []


class _NoRunLog:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *exc):
        return False
