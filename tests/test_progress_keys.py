"""진행률 키 = 그래프 노드 이름: 모든 노드가 진행률 구간표에 있어야 진행 막대가 움직인다."""

from __future__ import annotations

import orchestrator.graph as graph
from ada.core.job_progress import AGENT_PHASE_MAP

# 구간표에는 없는 노드(진행률을 따로 내지 않음)와, 노드가 아닌 특수 키
_NODES_WITHOUT_PHASE = {"report_architect"}
_SPECIAL_PHASE_KEYS = {"error_recovery"}


def _registered_agents(monkeypatch) -> dict[str, object]:
    """build_graph 가 노드로 등록하는 에이전트를 노드 이름별로 모은다."""
    agents: dict[str, object] = {}

    def _capture(agent):
        agents[agent.progress_key] = agent
        return agent

    monkeypatch.setattr(graph, "safe_node", _capture)
    monkeypatch.setattr(graph, "safe_gate_node", _capture)
    graph.build_graph()
    return agents


def test_every_node_agent_gets_its_node_name_as_progress_key(monkeypatch):
    agents = _registered_agents(monkeypatch)
    assert len(agents) == 22
    missing = sorted(set(agents) - set(AGENT_PHASE_MAP) - _NODES_WITHOUT_PHASE)
    assert missing == [], f"진행률 구간표에 없는 노드: {missing}"


def test_phase_map_has_no_key_without_node(monkeypatch):
    agents = _registered_agents(monkeypatch)
    orphan = sorted(set(AGENT_PHASE_MAP) - set(agents) - _SPECIAL_PHASE_KEYS)
    assert orphan == [], f"노드가 없는 구간표 키: {orphan}"


def test_previously_silent_nodes_now_publish(monkeypatch):
    """예전에 클래스 이름 추측으로 키가 어긋나던 노드들."""
    agents = _registered_agents(monkeypatch)
    for node in (
        "gate_direction",
        "eda_agent",
        "gate_methodology",
        "gate_model_strategy",
        "gate_best_model",
        "eval_agent",
        "gate_outputs",
        "self_learning_dispatch",
    ):
        assert agents[node].progress_key in AGENT_PHASE_MAP
