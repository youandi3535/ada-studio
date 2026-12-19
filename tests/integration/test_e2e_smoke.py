"""E2E 스모크 — 모듈 임포트 무결성 + Titanic tabular_ml."""

from __future__ import annotations

import pytest


@pytest.mark.integration
def test_smoke_imports():
    """모든 모듈 임포트 무결성 — Day20 KP7 자동 회귀 게이트."""
    from agents.pipeline_node_registry import ALL_AGENT_CLASSES
    from orchestrator.graph import build_graph
    from orchestrator.runner import celery_app
    from outputs import GENERATORS
    from pipelines.factory import PipelineFactory

    assert len(ALL_AGENT_CLASSES) == 23
    assert PipelineFactory.supported_categories() == ["tabular_ml"]
    assert set(GENERATORS) == {"OUT-01"}
    assert celery_app.conf.task_routes["ada.pipeline.run"]["queue"] == "pipeline"
