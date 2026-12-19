"""tests/test_pipeline_training.py — 실제 모델 학습 파이프라인 end-to-end 검증.

train → predict → evaluate 체인을 소규모 합성 데이터로 검증한다.
미설치 의존성은 pytest.importorskip 으로 자동 스킵.
MLflow 호출은 _start_mlflow_run 패치로 차단.
"""

from __future__ import annotations

import numpy as np
import pytest

# allow_writing_files=False: 테스트가 작업 폴더에 catboost_info/ 를 만들지 않게 한다.
_CATBOOST_PARAMS = {"iterations": 10, "random_seed": 42, "allow_writing_files": False}

# ── 공통 픽스처 ──────────────────────────────────────────────────────────────


@pytest.fixture()
def clf_data():
    """이진 분류 합성 데이터 (100 × 5)."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    return X, y


@pytest.fixture()
def reg_data():
    """회귀 합성 데이터 (100 × 5)."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 5)).astype(np.float32)
    y = (X[:, 0] * 2 + rng.standard_normal(100)).astype(np.float32)
    return X, y


@pytest.fixture(autouse=True)
def _no_mlflow(monkeypatch):
    """BasePipeline._start_mlflow_run 을 no-op 으로 패치해 외부 서버 호출 차단."""
    from pipelines.base import BasePipeline

    class _Noop:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(BasePipeline, "_start_mlflow_run", lambda self, **kw: _Noop())


# ── 1. Tabular ML ─────────────────────────────────────────────────────────────


class TestTabularMLPipeline:
    """TabularMLPipeline — RandomForest·XGBoost·LightGBM·CatBoost × clf/reg."""

    @pytest.fixture()
    def pipe(self):
        from pipelines.tabular_ml.pipeline import TabularMLPipeline

        return TabularMLPipeline()

    # --- RandomForest: sklearn 필수 의존이므로 항상 실행 ---

    def test_rf_classification_train_predict_evaluate(self, pipe, clf_data):
        X, y = clf_data
        model = pipe.train(X[:80], y[:80], "RandomForest", {"n_estimators": 10, "random_state": 42})
        preds = pipe.predict(model, X[80:])
        assert preds.shape == (20,)
        metrics = pipe.evaluate(model, X[80:], y[80:], "classification")
        assert "val_accuracy" in metrics and "val_f1" in metrics
        assert 0.0 <= metrics["val_accuracy"] <= 1.0

    def test_rf_regression_train_predict_evaluate(self, pipe, reg_data):
        X, y = reg_data
        model = pipe.train(X[:80], y[:80], "RandomForest", {"n_estimators": 10, "random_state": 42})
        preds = pipe.predict(model, X[80:])
        assert preds.shape == (20,)
        metrics = pipe.evaluate(model, X[80:], y[80:], "regression")
        assert "val_rmse" in metrics and "val_r2" in metrics
        assert metrics["val_rmse"] >= 0.0

    def test_rf_train_with_cv(self, pipe, clf_data):
        X, y = clf_data
        result = pipe.train_with_cv(X, y, "RandomForest", {"n_estimators": 5, "random_state": 42}, n_splits=3)
        assert len(result["fold_scores"]) == 3
        assert "mean" in result and "std" in result
        assert 0.0 <= result["mean"] <= 1.0

    # --- XGBoost ---

    def test_xgboost_classification(self, pipe, clf_data):
        pytest.importorskip("xgboost")
        X, y = clf_data
        model = pipe.train(X[:80], y[:80], "XGBoost", {"n_estimators": 10, "random_state": 42})
        metrics = pipe.evaluate(model, X[80:], y[80:], "classification")
        assert 0.0 <= metrics["val_accuracy"] <= 1.0

    def test_xgboost_regression(self, pipe, reg_data):
        pytest.importorskip("xgboost")
        X, y = reg_data
        model = pipe.train(X[:80], y[:80], "XGBoost", {"n_estimators": 10, "random_state": 42})
        metrics = pipe.evaluate(model, X[80:], y[80:], "regression")
        assert metrics["val_rmse"] >= 0.0

    # --- LightGBM ---

    def test_lightgbm_classification(self, pipe, clf_data):
        pytest.importorskip("lightgbm")
        X, y = clf_data
        model = pipe.train(X[:80], y[:80], "LightGBM", {"n_estimators": 10, "random_state": 42, "verbose": -1})
        metrics = pipe.evaluate(model, X[80:], y[80:], "classification")
        assert 0.0 <= metrics["val_accuracy"] <= 1.0

    def test_lightgbm_regression(self, pipe, reg_data):
        pytest.importorskip("lightgbm")
        X, y = reg_data
        model = pipe.train(X[:80], y[:80], "LightGBM", {"n_estimators": 10, "random_state": 42, "verbose": -1})
        metrics = pipe.evaluate(model, X[80:], y[80:], "regression")
        assert metrics["val_rmse"] >= 0.0

    # --- CatBoost ---

    def test_catboost_classification(self, pipe, clf_data):
        pytest.importorskip("catboost")
        X, y = clf_data
        model = pipe.train(X[:80], y[:80], "CatBoost", _CATBOOST_PARAMS)
        metrics = pipe.evaluate(model, X[80:], y[80:], "classification")
        assert 0.0 <= metrics["val_accuracy"] <= 1.0

    def test_catboost_regression(self, pipe, reg_data):
        pytest.importorskip("catboost")
        X, y = reg_data
        model = pipe.train(X[:80], y[:80], "CatBoost", _CATBOOST_PARAMS)
        metrics = pipe.evaluate(model, X[80:], y[80:], "regression")
        assert metrics["val_rmse"] >= 0.0

    def test_unknown_model_raises(self, pipe, clf_data):
        X, y = clf_data
        with pytest.raises(ValueError, match="Unknown model"):
            pipe.train(X, y, "GhostModel", {})


# ── 교차검증 입력 형태 ─────────────────────────────────────────────────────────


def _cv_inputs(kind: str):
    import pandas as pd

    rng = np.random.default_rng(0)
    X = rng.standard_normal((90, 3))
    y = (X[:, 0] > 0).astype(int)
    if kind == "numpy":
        return X, y
    index = rng.permutation(90) * 3 + 5  # 섞이고 비연속인 인덱스
    frame = pd.DataFrame(X, columns=["a", "b", "c"], index=index)
    frame["flag"] = X[:, 1] > 0
    if kind == "dataframe":
        return frame, y
    return frame, pd.Series(y, index=index)


@pytest.mark.parametrize("kind", ["numpy", "dataframe", "dataframe_series"])
def test_train_with_cv_accepts_input(kind):
    from pipelines.tabular_ml.pipeline import TabularMLPipeline

    X, y = _cv_inputs(kind)
    params = {"n_estimators": 5, "random_state": 42}
    result = TabularMLPipeline().train_with_cv(X, y, "RandomForest", params, n_splits=3)
    assert len(result["fold_scores"]) == 3


@pytest.mark.parametrize("kind", ["numpy", "dataframe", "dataframe_series"])
def test_evaluate_with_cv_accepts_input(kind):
    from pipelines.tabular_ml.pipeline import TabularMLPipeline

    X, y = _cv_inputs(kind)
    params = {"n_estimators": 5, "random_state": 42}
    result = TabularMLPipeline().evaluate_with_cv(X, y, "RandomForest", params, n_splits=3)
    assert result["n_splits"] == 3


def test_train_with_cv_regression_series():
    import pandas as pd

    from pipelines.tabular_ml.pipeline import TabularMLPipeline

    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.standard_normal((60, 2)), index=np.arange(60) + 1000)
    y = pd.Series(X[0] * 2 + rng.standard_normal(60) * 0.1, index=X.index)
    result = TabularMLPipeline().train_with_cv(X, y, "RandomForest", {"n_estimators": 5}, n_splits=3, task="regression")
    assert len(result["fold_scores"]) == 3
