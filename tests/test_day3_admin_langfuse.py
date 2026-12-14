"""Langfuse 연동 — verify_connection·BaseAgent 추적 통합."""

from __future__ import annotations


# ----- 1) verify_connection — 키 없으면 connected=False -------------------------
def test_langfuse_verify_no_keys():
    from ada.core.langfuse_client import verify_connection

    r = verify_connection()
    assert r["connected"] is False
    assert "reason" in r


# ----- 2) verify_connection — Mock 으로 connected=True 반환 ---------------------
def test_langfuse_verify_mocked_client(monkeypatch):
    from ada.core import langfuse_client as lc

    class FakeClient:
        def auth_check(self):
            return True

    monkeypatch.setattr(lc, "get_langfuse_client", lambda: FakeClient())
    r = lc.verify_connection()
    assert r["connected"] is True
    assert r["reason"] == "ok"


# =============================================================================
# ADR-007 L3 — Langfuse 깊이 통합 검증
# =============================================================================


def test_base_agent_call_llm_api_imports_track_llm():
    """L3.1 — _call_llm_api 소스에 track_llm 통합 패턴 존재."""
    import inspect

    from agents.base import BaseAgent

    source = inspect.getsource(BaseAgent._call_llm_api)
    assert "from ada.core.langfuse_client import track_llm" in source
    assert "with track_llm(" in source
    assert "span.update(" in source


def test_base_agent_has_current_job_id_field():
    """L3.2 — _current_job_id 인스턴스 변수 존재 + default None."""
    from agents.base import BaseAgent

    class DummyAgent(BaseAgent):
        uses_llm = False

        async def __call__(self, state):  # type: ignore[override]
            pass

    agent = DummyAgent(session=None)
    assert hasattr(agent, "_current_job_id")
    assert agent._current_job_id is None


def test_log_agent_run_sets_current_job_id():
    """L3.2 — log_agent_run 진입 시 _current_job_id 가 state.job_id 로 세팅."""
    import asyncio

    from ada.core.state import PipelineState
    from agents.base import BaseAgent

    captured = []

    class TestAgent(BaseAgent):
        uses_llm = False

        async def __call__(self, state):  # type: ignore[override]
            async with self.log_agent_run(state):
                captured.append(self._current_job_id)

    agent = TestAgent(session=None)
    state = PipelineState(job_id="job-track-test", file_id="f", category="tabular_ml")
    asyncio.run(agent(state))
    assert captured == ["job-track-test"]


def test_api_main_lifespan_calls_langfuse_flush(monkeypatch):
    """L3.3 — api/main.py 의 lifespan shutdown 에 flush 호출 코드 존재."""
    from pathlib import Path

    _repo = Path(__file__).resolve().parent.parent
    src = (_repo / "api" / "main.py").read_text(encoding="utf-8")
    assert "from ada.core.langfuse_client import flush" in src
    assert "flush(timeout_sec=" in src
