"""마리 수처럼 값이 몇 가지뿐인 숫자를 크기로 맞히기로 했을 때, 2단계부터 설명까지 끊기지 않는지 이어서 돌린다."""

from __future__ import annotations

import asyncio
import contextlib
import json

import numpy as np
import pandas as pd
import pytest

from ada.core.state import PipelineState
from agents.base import BaseAgent
from orchestrator import graph


@pytest.fixture
def alone(monkeypatch, tmp_path):
    """DB·LLM·진행 알림 없이 계산만."""
    import agents._progress as progress

    @contextlib.asynccontextmanager
    async def quiet(self, state):
        yield

    async def no_answer(self, **_):
        raise ConnectionError("no model in tests")

    monkeypatch.chdir(tmp_path)  # 학습 도구가 지금 폴더에 기록을 남긴다
    monkeypatch.setattr(BaseAgent, "log_agent_run", quiet)
    monkeypatch.setattr(BaseAgent, "_call_llm", no_answer)
    monkeypatch.setattr(progress, "safe_publish_stage_partial", lambda *a, **k: None)
    # 저장 형식은 이 시험의 관심이 아니다 — parquet 도구가 없는 컴퓨터에서도 돌게 한다
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, buf, **_: self.to_pickle(buf))
    monkeypatch.setattr(pd, "read_parquet", lambda buf, **_: pd.read_pickle(buf))


def _nests(n: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    width = rng.normal(26, 2, n).round(1)
    males = rng.poisson(np.exp((width - 25.5) / 3))
    males[0] = 15  # 한 번만 나온 값
    return pd.DataFrame({"width": width, "colour": rng.choice(["light", "dark", "medium"], n), "males": males})


async def _to_the_end(state: PipelineState) -> list[tuple[str, PipelineState]]:
    from agents.eda_agent import EDAAgent
    from agents.eval_agent import EvalAgent
    from agents.explainability import ExplainabilityAgent
    from agents.feature_engineer import FeatureEngineerAgent
    from agents.gates.model_comparison_reporter import ModelComparisonReporterAgent
    from agents.hyperparameter_tuner import HyperparameterTunerAgent
    from agents.metrics_aggregator import MetricsAggregatorAgent
    from agents.model_selection import ModelSelectionAgent
    from agents.preprocessing_strategist import PreprocessingStrategistAgent
    from agents.training_executor import TrainingExecutorAgent
    from agents.training_monitor import TrainingMonitorAgent

    steps = [
        EDAAgent(), PreprocessingStrategistAgent(), FeatureEngineerAgent(), ModelSelectionAgent(),
        HyperparameterTunerAgent(n_trials=1, timeout_per_model_sec=5), TrainingExecutorAgent(),
        TrainingMonitorAgent(), MetricsAggregatorAgent(), ModelComparisonReporterAgent(), EvalAgent(),
        ExplainabilityAgent(),
    ]  # fmt: skip
    seen = []
    for step in steps:
        if isinstance(step, ModelComparisonReporterAgent):
            cards = await step._propose(state)
            state = step._apply_choice(state, {"adopted_rank": 1}, cards)
        else:
            state = await step(state)
        seen.append((type(step).__name__, state))
        assert not state.error, (type(step).__name__, state.error)
    return seen


def test_a_count_target_reaches_the_explanation(alone):
    import agents.handlers.tabular  # noqa: F401
    from tools.file_store import get_store

    path = get_store().root / "uploads" / "nests" / "data.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    _nests().to_csv(path, index=False)
    state = PipelineState(
        job_id="00000000-0000-0000-0000-0000000000c7", file_id="nests", category="tabular_ml", task="regression",
        target_column="males", user_intent="수컷 수 예측",
    )  # fmt: skip
    seen = dict(asyncio.run(_to_the_end(state)))
    done = seen["MetricsAggregatorAgent"]
    assert graph.route_after_metrics(done) == "gate_best_model"
    assert done.best_model["objective_metric"] == "val_r2"
    for m in done.trained_models:
        assert "val_r2" in m["metrics"] and "val_f1" not in m["metrics"] and "val_mape" not in m["metrics"], m
    chosen = seen["ModelComparisonReporterAgent"].best_model
    assert chosen["model_name"] == done.best_model["model_name"] and abs(chosen["objective_value"]) < 100
    said = json.dumps(seen["EvalAgent"].eval_result, ensure_ascii=False, default=str)
    assert "val_f1" not in said, said[:500]
    looked = json.dumps(seen["EDAAgent"].eda_summary, ensure_ascii=False, default=str)
    assert "불균형" not in looked, looked[:500]
