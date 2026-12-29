"""정답 열(target) 확인 시험 — 정답 열이 없거나 값이 한 가지면 학습하지 않고 멈춘다."""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from ada.core.state import PipelineState


def _state(target: str | None) -> PipelineState:
    return PipelineState(
        job_id="00000000-0000-0000-0000-000000000042",
        file_id="uploads/test/data.csv",
        category="tabular_ml",
        target_column=target,
        model_candidates=["RandomForest"],
    )


@pytest.mark.parametrize("target", [None, "", "missing"])
def test_split_xy_raises_without_target(target):
    from agents.training_executor import split_xy

    df = pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 0]})
    with pytest.raises(ValueError):
        split_xy(df, target)


def test_split_xy_keeps_dataframe_and_numpy():
    from agents.training_executor import split_xy

    df = pd.DataFrame({"a": [1.0, None, 3.0], "flag": [True, False, True], "name": list("xyz"), "y": [0, 1, 0]})
    X, y = split_xy(df, "y")
    assert isinstance(X, pd.DataFrame)
    assert list(X.columns) == ["a", "flag"]
    assert isinstance(y, np.ndarray)
    assert y.tolist() == [0, 1, 0]


@pytest.mark.parametrize(
    ("target", "values"),
    [(None, [0, 1] * 10), ("missing", [0, 1] * 10), ("y", [1] * 20), ("y", [1] * 19 + [None])],
)
def test_training_executor_stops(monkeypatch, target, values):
    from agents import training_executor
    from agents.handlers import table_and_chart_io
    from agents.training_executor import TrainingExecutorAgent

    df = pd.DataFrame({"a": range(20), "y": values})
    monkeypatch.setattr(table_and_chart_io, "load_dataframe_from_state", lambda state: df)
    # 수정 전 코드가 학습까지 진행해도 외부(진행 알림·LLM 윤색)를 부르지 않게 막는다.
    monkeypatch.setattr(training_executor, "_safe_publish_stage_partial", lambda *a, **k: None)
    monkeypatch.setattr(TrainingExecutorAgent, "_spawn_insight_polish", lambda self, *a, **k: None)

    new_state = asyncio.run(TrainingExecutorAgent()(_state(target)))

    assert new_state.next_agent == "error_recovery"
    assert new_state.error
    assert not new_state.trained_models


def test_a_count_is_learned_as_an_amount_when_stage_one_said_so(monkeypatch):
    """마리 수처럼 값이 몇 가지뿐이고 한 번만 나온 값이 있어도, 숫자로 정했으면 숫자로 배운다."""
    from agents import training_executor
    from agents.handlers import table_and_chart_io
    from agents.training_executor import TrainingExecutorAgent

    rng = np.random.default_rng(1)
    size = rng.normal(26, 2, 200)
    count = rng.poisson(np.exp((size - 25) / 3))
    count[0] = 17  # 한 번만 나온 값 — 종류로 보면 나눌 수 없다
    df = pd.DataFrame({"size": size, "y": count})
    monkeypatch.setattr(table_and_chart_io, "load_dataframe_from_state", lambda state, **_: df)
    monkeypatch.setattr(training_executor, "_safe_publish_stage_partial", lambda *a, **k: None)
    monkeypatch.setattr(TrainingExecutorAgent, "_spawn_insight_polish", lambda self, *a, **k: None)

    out = asyncio.run(TrainingExecutorAgent()(_state("y").with_update(task="regression")))

    assert not out.error and len(out.trained_models) == 1
    assert "val_r2" in out.trained_models[0]["metrics"] and "val_f1" not in out.trained_models[0]["metrics"]


def test_group_means_of_an_amount_make_one_column():
    from agents.handlers.tabular.preprocessor import _te_apply

    rng = np.random.default_rng(2)
    df = pd.DataFrame({"place": rng.choice(list("abcdef"), 300), "y": rng.poisson(3, 300)})
    out, made = _te_apply(df, {"columns": ["place"], "params": {}}, _state("y").with_update(task="regression"))
    assert list(out.columns) == ["y", "place__te"] and out["place__te"].between(1.5, 5).all()
    assert set(made["target_encoder"]["encoders_by_col"]["place"]["mapping"]) == set("abcdef")
