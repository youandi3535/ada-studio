"""그래프 오류 라우팅 — 자동 수정 노드 없이 오류는 END 로 끝나고 runner 종료 지점이 failed 로 기록한다."""

from __future__ import annotations

import pytest

from orchestrator import graph

# (조건부 연결 출발 노드, 라우터)
ROUTERS = [
    ("data_diagnosis", graph.route_after_data_diagnosis),
    ("feature_engineer", graph.route_after_feature_engineer),
    ("metrics_aggregator", graph.route_after_metrics),
    ("gate_best_model", graph.route_after_gate_best_model),
    ("eval_agent", graph.route_after_eval),
    ("gate_outputs", graph.route_after_gate_outputs),
    ("report_composer", graph.route_after_report_composer),
    ("self_learning_dispatch", graph.route_after_self_learning),
]


@pytest.mark.parametrize(("node", "router"), ROUTERS, ids=[n for n, _ in ROUTERS])
def test_router_sends_error_to_end(pipeline_state_min, node, router):
    state = pipeline_state_min.with_update(error="ValueError: boom", next_agent="error_recovery")
    assert router(state) == "END"


def test_diagnosis_never_ends_without_error(pipeline_state_min):
    # 오류 없이 END 로 가면 runner 가 잡을 completed 로 잘못 표시한다.
    for nxt in (None, "gate_direction", "error_recovery", "something_else"):
        state = pipeline_state_min.with_update(error=None, next_agent=nxt)
        assert graph.route_after_data_diagnosis(state) == "gate_direction"


def _passthrough_factory(error_at: str | None = None):
    """에이전트 대신 쓰는 통과 노드. error_at 클래스에서만 오류를 세운다."""

    def _factory(agent):
        name = type(agent).__name__
        nxt = "gate_direction" if name == "DataDiagnosisAgent" else None

        def _node(state):
            if name == error_at:
                return {"error": "ValueError: boom", "next_agent": "error_recovery"}
            return {"next_agent": nxt}

        return _node

    return _factory


def test_compiled_graph_has_no_autofix_nodes():
    pytest.importorskip("langgraph")
    nodes = set(graph.build_graph().get_graph().nodes)
    assert "auto_error_handler" not in nodes
    assert "error_recovery" not in nodes


@pytest.mark.parametrize("error_at", ["DataDiagnosisAgent"])
def test_error_ends_graph_run(monkeypatch, pipeline_state_min, error_at):
    """노드가 오류를 세우면 그래프는 다음 노드 없이 끝나고 오류가 최종 상태에 남는다(runner 가 failed 로 기록)."""
    pytest.importorskip("langgraph")
    from langgraph.checkpoint.memory import MemorySaver

    monkeypatch.setattr(graph, "safe_node", _passthrough_factory(error_at))
    monkeypatch.setattr(graph, "safe_gate_node", _passthrough_factory(error_at))
    g = graph.build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": f"err-{error_at}"}}
    g.invoke(pipeline_state_min, config=cfg)
    snap = g.get_state(cfg)
    values = snap.values if isinstance(snap.values, dict) else snap.values.model_dump()
    assert tuple(snap.next) == ()
    assert values["error"] == "ValueError: boom"


def test_resume_from_old_full_state_with_removed_fields(monkeypatch):
    """배포 전 게이트에서 멈춘 작업 — Redis full_state 에 지운 필드가 남아 있어도 재개 경로가 새 그래프로 이어진다.

    runner._resume 은 체크포인트 위치 대신 full_state 에서 PipelineState 필드만 골라 fresh invocation 한다.
    """
    pytest.importorskip("langgraph")
    from langgraph.checkpoint.memory import MemorySaver

    from ada.core.state import PipelineState

    monkeypatch.setattr(graph, "safe_node", _passthrough_factory())
    monkeypatch.setattr(graph, "safe_gate_node", _passthrough_factory())

    old_full_state = {
        "job_id": "00000000-0000-0000-0000-000000000009",
        "file_id": "f.csv",
        "category": "tabular_ml",
        "target_column": "y",
        "gate_responses": {"G2": {"user_choice": {"option": "A"}}},
        # 이번 변경으로 지운 필드 — 옛 full_state 에는 남아 있다
        "auto_fix_attempts": 1,
        "max_auto_fix_attempts": 2,
        "error_classified_as": "unknown",
        "error_fingerprint": "abc",
    }
    fields = getattr(PipelineState, "model_fields", None) or PipelineState.__fields__
    fresh = PipelineState(**{k: v for k, v in old_full_state.items() if k in fields and v is not None})
    assert not hasattr(fresh, "auto_fix_attempts")

    g = graph.build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": fresh.job_id}}
    g.invoke(fresh, config=cfg)
    assert tuple(g.get_state(cfg).next) == ("gate_direction",)  # 1단계 뒤 인터럽트 — 통과했으면 runner 가 이어 간다
    g.invoke(None, config=cfg)
    snap = g.get_state(cfg)
    assert tuple(snap.next) == ("eda_agent",)  # gate_direction 뒤 인터럽트 — 오류 없이 다음 단계 대기
