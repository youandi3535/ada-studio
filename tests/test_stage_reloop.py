"""4단계(기준선 미달) 자동 재시도 제거 — 기준선 미달이면 바로 G5 팝업, 판정은 첫 통과에서만."""

from __future__ import annotations

import asyncio
import contextlib

import pytest

from ada.core.state import PipelineState
from agents.base import BaseAgent, reloop_seed
from agents.metrics_aggregator import MetricsAggregatorAgent
from orchestrator import graph


@pytest.fixture
def no_run_log(monkeypatch):
    @contextlib.asynccontextmanager
    async def _noop(self, state):
        yield

    monkeypatch.setattr(BaseAgent, "log_agent_run", _noop)


def _model(name: str, f1: float, version: str = "v1") -> dict:
    return {"model_name": name, "metrics": {"val_f1": f1}, "minio_path": f"s3://m/{name}_{version}.pkl"}


def _run_metrics(state: PipelineState) -> PipelineState:
    state = state.with_update(category_extras={"tabular": {"baseline_model_names": ["DummyClassifier"]}})
    return asyncio.run(MetricsAggregatorAgent()(state))


def test_metrics_router_never_goes_back(pipeline_state_min):
    for nxt in (None, "gate_best_model", "preprocessing_strategist"):
        assert graph.route_after_metrics(pipeline_state_min.with_update(next_agent=nxt)) == "gate_best_model"


def test_below_baseline_goes_to_best_model_gate_with_flag(pipeline_state_min, no_run_log, monkeypatch):
    published = []
    monkeypatch.setattr("agents._progress.safe_publish_stage_partial", lambda *a, **k: published.append(a))
    state = pipeline_state_min.with_update(trained_models=[_model("DummyClassifier", 0.60), _model("RF", 0.50)])
    out = _run_metrics(state)
    assert out.next_agent == "gate_best_model"
    assert out.baseline_not_beaten is True
    assert out.best_model["model_name"] == "RF"
    assert published == []  # 4단계 재시도 배너를 내지 않는다


def test_above_baseline_clears_flag(pipeline_state_min, no_run_log):
    state = pipeline_state_min.with_update(trained_models=[_model("DummyClassifier", 0.40), _model("RF", 0.70)])
    out = _run_metrics(state)
    assert out.next_agent == "gate_best_model"
    assert out.baseline_not_beaten is False


def test_no_baseline_judgement_during_stage5_reloop(pipeline_state_min, no_run_log):
    # 재시도 중에는 G5 팝업이 뜨지 않으므로 판정하지 않는다(사용자가 못 본 플래그가 남지 않게).
    state = pipeline_state_min.with_update(
        re_loop_count=1, trained_models=[_model("DummyClassifier", 0.60), _model("RF", 0.50)]
    )
    out = _run_metrics(state)
    assert out.baseline_not_beaten is False
    assert out.next_agent == "gate_best_model"


def test_reloop_seed_uses_stage5_counter_only(pipeline_state_min):
    assert reloop_seed(pipeline_state_min) == 42
    assert reloop_seed(pipeline_state_min.with_update(re_loop_count=2)) == 56


def test_old_state_with_removed_counter_is_ignored():
    s = PipelineState(
        job_id="j", file_id="f", category="tabular_ml", target_column="t", user_intent="u", baseline_re_loop_count=2
    )
    assert not hasattr(s, "baseline_re_loop_count")
