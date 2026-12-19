"""tests.handlers.tabular.test_pipeline — 모델 만들기·탐색 공간·평가 지표."""

from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# pipeline._build_model — baseline 학습 가능
# ---------------------------------------------------------------------------


class TestPipelineBuildBaselines:
    @pytest.fixture
    def clf_data(self):
        rng = np.random.RandomState(42)
        X = rng.normal(size=(100, 4))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        return X, y

    @pytest.fixture
    def reg_data(self):
        rng = np.random.RandomState(42)
        X = rng.normal(size=(100, 4))
        y = X[:, 0] * 2 + X[:, 1] + rng.normal(0, 0.1, size=100)
        return X, y

    def test_build_dummy_classifier(self, clf_data):
        from pipelines.tabular_ml.pipeline import _build_model

        X, y = clf_data
        m = _build_model("Dummy", "classification", {})
        m.fit(X, y)
        pred = m.predict(X)
        assert pred.shape[0] == len(y)

    def test_build_dummy_regressor(self, reg_data):
        from pipelines.tabular_ml.pipeline import _build_model

        X, y = reg_data
        m = _build_model("Dummy", "regression", {})
        m.fit(X, y)
        pred = m.predict(X)
        # DummyRegressor(strategy="mean") → 모든 예측이 y.mean()
        assert np.allclose(pred, y.mean())

    def test_build_logistic_regression(self, clf_data):
        from pipelines.tabular_ml.pipeline import _build_model

        X, y = clf_data
        m = _build_model("LogisticRegression", "classification", {})
        m.fit(X, y)
        # LR 은 데이터 신호 학습 → Dummy 보다 잘 맞아야 함
        from sklearn.metrics import accuracy_score

        assert accuracy_score(y, m.predict(X)) > 0.7

    def test_build_ridge(self, reg_data):
        from pipelines.tabular_ml.pipeline import _build_model

        X, y = reg_data
        m = _build_model("Ridge", "regression", {})
        m.fit(X, y)
        from sklearn.metrics import r2_score

        # Ridge 은 진짜 선형 신호 → R² 가 높아야 함
        assert r2_score(y, m.predict(X)) > 0.8

    def test_supported_models_includes_baselines(self):
        from pipelines.tabular_ml.pipeline import TabularMLPipeline

        sm = TabularMLPipeline.SUPPORTED_MODELS
        for name in ("Dummy", "LogisticRegression", "Ridge"):
            assert name in sm, f"{name} 가 SUPPORTED_MODELS 에 누락"

    def test_is_baseline_model_helper(self):
        from pipelines.tabular_ml.pipeline import is_baseline_model

        assert is_baseline_model("Dummy")
        assert is_baseline_model("LogisticRegression")
        assert is_baseline_model("Ridge")
        assert not is_baseline_model("XGBoost")
        assert not is_baseline_model("RandomForest")


# ---------------------------------------------------------------------------
# search_space — baseline 은 HPO 빈 dict
# ---------------------------------------------------------------------------


class TestSearchSpaceBaselines:
    def test_baseline_returns_empty_dict(self):
        from pipelines.tabular_ml.search_space import get_search_space

        # trial 은 None 으로 호출 가능해야 함 — baseline 분기가 먼저 catch
        for name in ("Dummy", "LogisticRegression", "Ridge"):
            assert get_search_space(name, trial=None) == {}, f"{name} 은 HPO 불필요"

    def test_non_baseline_still_works(self):
        """기존 모델은 trial 사용 — 회귀 방지."""

        class _FakeTrial:
            def suggest_int(self, name, lo, hi):
                return lo

            def suggest_float(self, name, lo, hi, log=False):
                return lo

            def suggest_categorical(self, name, choices):
                return choices[0]

        from pipelines.tabular_ml.search_space import get_search_space

        space = get_search_space("RandomForest", trial=_FakeTrial())
        assert "n_estimators" in space


# ---------------------------------------------------------------------------
# 다중 지표 보강 (PR AUC / MCC / log_loss / Brier / 잔차 / val_r2 임계)
# ---------------------------------------------------------------------------


class TestExtendedMetrics:
    """pipeline.evaluate() 가 다중 지표를 반환하는지 + evaluator val_r2 게이트 검증."""

    @pytest.fixture
    def binary_clf(self):
        rng = np.random.RandomState(42)
        X = rng.normal(size=(200, 4))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        return X, y

    @pytest.fixture
    def multi_clf(self):
        from sklearn.datasets import load_iris

        d = load_iris(as_frame=False)
        return d.data, d.target

    @pytest.fixture
    def reg_data(self):
        rng = np.random.RandomState(42)
        X = rng.normal(size=(200, 4))
        y = X[:, 0] * 2 + X[:, 1] + rng.normal(0, 0.1, size=200)
        return X, y

    def _fit_eval(self, X, y, model_name, task):
        from pipelines.tabular_ml.pipeline import TabularMLPipeline

        pipe = TabularMLPipeline()
        params = {"random_state": 42} if model_name in ("Ridge",) else {"n_estimators": 30, "random_state": 42}
        model = pipe.train(X, y, model_name, params)
        return pipe.evaluate(model, X, y, task)

    def test_binary_includes_pr_auc(self, binary_clf):
        X, y = binary_clf
        m = self._fit_eval(X, y, "RandomForest", "classification")
        assert "val_pr_auc" in m
        assert 0 <= m["val_pr_auc"] <= 1.0

    def test_binary_includes_mcc(self, binary_clf):
        X, y = binary_clf
        m = self._fit_eval(X, y, "RandomForest", "classification")
        assert "val_mcc" in m
        # MCC 범위: -1 ~ +1
        assert -1.0 <= m["val_mcc"] <= 1.0

    def test_binary_includes_log_loss(self, binary_clf):
        X, y = binary_clf
        m = self._fit_eval(X, y, "RandomForest", "classification")
        assert "val_log_loss" in m
        assert m["val_log_loss"] >= 0

    def test_binary_includes_brier(self, binary_clf):
        X, y = binary_clf
        m = self._fit_eval(X, y, "RandomForest", "classification")
        assert "val_brier" in m
        # Brier score 범위: 0 ~ 1
        assert 0 <= m["val_brier"] <= 1.0

    def test_binary_includes_optimal_threshold(self, binary_clf):
        X, y = binary_clf
        m = self._fit_eval(X, y, "RandomForest", "classification")
        assert "val_optimal_threshold" in m
        assert 0 <= m["val_optimal_threshold"] <= 1.0
        assert "val_f1_at_optimal_threshold" in m

    def test_multiclass_includes_per_class_f1(self, multi_clf):
        X, y = multi_clf
        m = self._fit_eval(X, y, "RandomForest", "classification")
        assert "val_f1_per_class" in m
        per_class = m["val_f1_per_class"]
        assert isinstance(per_class, dict)
        assert len(per_class) == 3  # Iris 3 클래스

    def test_dummy_has_lower_mcc_than_strong_model(self, binary_clf):
        """Dummy MCC 는 0 근처, 강모델은 더 높아야 함."""
        X, y = binary_clf
        dummy = self._fit_eval(X, y, "Dummy", "classification")
        rf = self._fit_eval(X, y, "RandomForest", "classification")
        # Dummy 의 MCC 는 stratified random 이라 ~0, RF 는 신호 학습 후 > 0
        assert rf["val_mcc"] > dummy["val_mcc"]

    def test_regression_includes_residual_stats(self, reg_data):
        X, y = reg_data
        m = self._fit_eval(X, y, "Ridge", "regression")
        assert "val_residual_mean" in m
        assert "val_residual_median" in m
        assert "val_residual_std" in m
        assert "val_residual_abs_max" in m
        assert m["val_residual_std"] >= 0

    def test_evaluator_val_r2_threshold_added(self):
        """C4 해소 — THRESHOLDS_BY_CAT['tabular_ml'] 에 val_r2 임계 등록."""
        from agents.handlers.tabular.evaluator import THRESHOLDS_BY_CAT

        assert "val_r2" in THRESHOLDS_BY_CAT["tabular_ml"]
        assert THRESHOLDS_BY_CAT["tabular_ml"]["val_r2"] == 0.30

    def test_evaluator_fails_when_val_r2_below_threshold(self):
        """회귀 게이트 — val_r2 가 0.30 미만이면 passed=False."""
        from ada.core.state import PipelineState
        from agents.handlers.tabular.evaluator import evaluate

        state = PipelineState(
            job_id="t",
            file_id="m",
            category="tabular_ml",
            target_column="y",
            best_model={"model_name": "Ridge", "metrics": {"val_r2": 0.10}},
        )
        result = evaluate(state)
        assert result["passed"] is False
        assert any("val_r2" in v for v in result["threshold_violations"])

    def test_evaluator_passes_when_val_r2_above_threshold(self):
        """회귀 게이트 — val_r2 >= 0.30 면 passed=True."""
        from ada.core.state import PipelineState
        from agents.handlers.tabular.evaluator import evaluate

        state = PipelineState(
            job_id="t",
            file_id="m",
            category="tabular_ml",
            target_column="y",
            best_model={"model_name": "Ridge", "metrics": {"val_r2": 0.55}},
        )
        result = evaluate(state)
        assert result["passed"] is True
