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


# ── 2. Tabular DL ─────────────────────────────────────────────────────────────


# ── 3. TimeSeries ─────────────────────────────────────────────────────────────


# ── 4. Anomaly ────────────────────────────────────────────────────────────────


