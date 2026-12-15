"""작업 완료 처리 순서: 상태 확정 → 산출물·모델 저장 → 자기학습 기억(KB) 증류.

증류가 그래프 안에서 돌면 job 상태가 'running' 이고 models 행도 없어 KB 가 늘 비었다.
"""

from __future__ import annotations

import pytest

from ada.core.state import PipelineState

JOB_ID = "00000000-0000-0000-0000-0000000000aa"


class _TerminalGraph:
    """ainvoke 가 곧바로 완료 상태(게이트·오류 없음)를 돌려주는 가짜 그래프."""

    async def ainvoke(self, state, config=None):
        return {"job_id": JOB_ID, "current_gate": None, "trained_models": [{"model_name": "LR"}]}


@pytest.fixture()
def call_order(monkeypatch):
    import orchestrator.checkpoint as checkpoint
    import orchestrator.graph as graph
    import orchestrator.runner as runner

    order: list[str] = []

    async def _record(name, *a, **k):
        order.append(name)

    monkeypatch.setattr(graph, "build_graph", lambda checkpointer=None: _TerminalGraph())
    monkeypatch.setattr(checkpoint, "load_checkpoint", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(checkpoint, "save_checkpoint", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(runner, "publish_progress", lambda *a, **k: None)

    async def _set_terminal(job_id, status, error=None):
        order.append(f"status:{status}")

    monkeypatch.setattr(runner, "_set_job_terminal", _set_terminal)
    monkeypatch.setattr(runner, "_persist_outputs_to_db", lambda *a, **k: _record("outputs"))
    monkeypatch.setattr(runner, "_persist_models_to_db", lambda *a, **k: _record("models"))
    monkeypatch.setattr(runner, "_distill_after_terminal", lambda *a, **k: _record("distill"))
    return order


async def test_distill_runs_after_status_and_models_saved(call_order):
    """완료 경로에서 증류는 상태 'completed' 확정과 모델 저장 뒤에 한 번 실행된다."""
    import orchestrator.runner as runner

    state = PipelineState(job_id=JOB_ID, file_id="f.csv", category="tabular_ml")
    result = await runner._invoke(job_id=JOB_ID, state=state, resume=False)

    assert result["status"] == "completed"
    assert call_order[-4:] == ["status:completed", "outputs", "models", "distill"]


async def test_distill_failure_does_not_raise(monkeypatch):
    """증류가 실패해도 예외가 밖으로 나오지 않는다(완료 처리를 되돌리지 않음)."""
    import agents.self_learning as self_learning
    import orchestrator.runner as runner

    async def _boom(session, job_id):
        raise RuntimeError("db down")

    monkeypatch.setattr(self_learning, "distill_job_to_memory", _boom)
    await runner._distill_after_terminal(JOB_ID)  # 예외 없이 끝나야 함


async def test_self_learning_node_only_passes_through():
    """그래프 노드는 이름 유지를 위한 통과 노드: 다음 노드를 END 로만 정한다."""
    from agents.self_learning import SelfLearningAgent

    agent = SelfLearningAgent()
    agent.log_agent_run = _no_run_log  # DB 실행 기록 없이
    state = PipelineState(job_id=JOB_ID, file_id="f.csv", category="tabular_ml")
    out = await agent(state)
    assert out.next_agent == "END"


class _NoRunLog:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *exc):
        return False


def _no_run_log(state):
    return _NoRunLog()
