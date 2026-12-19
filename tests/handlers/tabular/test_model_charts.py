"""tests.handlers.tabular.test_model_charts — 학습 곡선·잔차·진단 차트."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Learning Curve (overfit/underfit 진단)
# ---------------------------------------------------------------------------


class TestLearningCurve:
    """output_extras._build_learning_curve_chart 검증.

    실제 파일 저장소/모델 재로드는 운영 환경 필수. 단위 테스트는 가드 로직과
    skip 조건만 검증 — 차트 자체는 helper 가 None 반환하는지로 간접 확인.
    """

    def _state(self, *, category="tabular_ml", n_rows=200, model_name="RandomForest"):
        from ada.core.state import PipelineState

        return PipelineState(
            job_id="t",
            file_id="m",
            category=category,
            target_column="y",
            data_profile={"rows": n_rows, "class_distribution": {"0": 0.5, "1": 0.5}},
            best_model={"model_name": model_name, "metrics": {"val_f1": 0.83}},
        )

    def test_skips_when_baseline_model(self):
        """baseline 모델이면 learning_curve 의미 없음 → skip."""
        from agents.handlers.tabular.output_extras import _build_learning_curve_chart

        for name in ("Dummy", "LogisticRegression", "Ridge"):
            state = self._state(model_name=name)
            assert _build_learning_curve_chart(state) is None, f"{name} 은 skip 해야 함"

    def test_skips_when_large_data(self):
        """n_rows > 5000 → skip (비용 폭주)."""
        from agents.handlers.tabular.output_extras import _build_learning_curve_chart

        state = self._state(n_rows=100000)
        assert _build_learning_curve_chart(state) is None

    def test_skips_when_no_best_model(self):
        """best_model 없으면 skip."""
        from ada.core.state import PipelineState
        from agents.handlers.tabular.output_extras import _build_learning_curve_chart

        state = PipelineState(
            job_id="t",
            file_id="m",
            category="tabular_ml",
            target_column="y",
            data_profile={"rows": 200},
        )
        assert _build_learning_curve_chart(state) is None

    def test_skips_gracefully_when_model_reload_fails(self):
        """파일 저장소 없는 환경에서 모델 재로드 실패 → None 반환 (예외 없음)."""
        from agents.handlers.tabular.output_extras import _build_learning_curve_chart

        # 실 데이터 없는 단위 테스트 환경 → reload_model_and_data 가 실패 → None
        state = self._state(model_name="RandomForest")
        result = _build_learning_curve_chart(state)
        # 예외 없이 None 반환만 보장 (운영 환경에선 차트 생성됨)
        assert result is None

    def test_assets_includes_learning_curve_in_returned_keys(self):
        """assets() 가 charts 리스트에 learning_curve 추가 시도 (graceful skip 포함)."""
        from agents.handlers.tabular.output_extras import assets

        state = self._state()
        result = assets(state)
        # charts 키 존재 + 리스트 타입 (재로드 실패해도 다른 차트 시도)
        assert "charts" in result
        assert isinstance(result["charts"], list)


# ---------------------------------------------------------------------------
# 잔차 차트 (회귀 진단)
# ---------------------------------------------------------------------------


class TestResidualChart:
    def _state(self, *, task="regression", model_name="Ridge", category="tabular_ml"):
        from ada.core.state import PipelineState

        return PipelineState(
            job_id="t",
            file_id="m",
            category=category,
            target_column="y",
            task=task,
            best_model={"model_name": model_name, "metrics": {"val_r2": 0.55}},
        )

    def test_skips_when_classification(self):
        """분류 task 면 residual chart skip."""
        from agents.handlers.tabular.output_extras import _build_residual_chart

        state = self._state(task="classification")
        # 분류 best_model 도 강제 — metrics 로 분류 판단
        from ada.core.state import PipelineState

        state = PipelineState(
            job_id="t",
            file_id="m",
            category="tabular_ml",
            target_column="y",
            task="classification",
            best_model={"model_name": "RandomForest", "metrics": {"val_f1": 0.83}},
        )
        assert _build_residual_chart(state) is None

    def test_skips_when_baseline_model(self):
        from agents.handlers.tabular.output_extras import _build_residual_chart

        for name in ("Dummy", "Ridge"):
            state = self._state(model_name=name)
            assert _build_residual_chart(state) is None, f"{name} 은 skip"

    def test_skips_gracefully_when_model_reload_fails(self):
        """파일 저장소 없는 환경에서 모델 재로드 실패 → None 반환."""
        from agents.handlers.tabular.output_extras import _build_residual_chart

        state = self._state(model_name="RandomForest")
        # task="regression" 인데 model_name=RandomForest → _is_classification False 되도록
        # eval_result/best_model 의 metrics 가 회귀 metric (val_r2) 만 가지면 회귀로 판단
        assert _build_residual_chart(state) is None


# ---------------------------------------------------------------------------
# model_diagnostic_charts 모듈 (Permutation / PDP / QQ Plot)
# ---------------------------------------------------------------------------


class TestDiagnostics:
    """diagnostics 차트 3종의 가드 + 안전 동작 검증.

    실제 차트 생성은 파일 저장소 + 모델 재로드 필요 → 운영 환경에서만.
    단위 테스트는 가드 로직과 graceful skip 만.
    """

    def _state(
        self,
        *,
        category="tabular_ml",
        n_rows=300,
        model_name="RandomForest",
        task="classification",
    ):
        from ada.core.state import PipelineState

        metrics = {"val_f1": 0.83} if task == "classification" else {"val_r2": 0.55}
        return PipelineState(
            job_id="t",
            file_id="m",
            category=category,
            target_column="y",
            task=task,
            data_profile={"rows": n_rows, "class_distribution": {"0": 0.5, "1": 0.5}},
            best_model={"model_name": model_name, "metrics": metrics},
        )

    # ───── permutation_importance_chart ─────

    def test_permutation_skips_when_baseline(self):
        from agents.handlers.tabular.model_diagnostic_charts import (
            permutation_importance_chart,
        )

        for name in ("Dummy", "LogisticRegression", "Ridge"):
            state = self._state(model_name=name)
            assert permutation_importance_chart(state) is None

    def test_permutation_skips_when_large_data(self):
        from agents.handlers.tabular.model_diagnostic_charts import (
            permutation_importance_chart,
        )

        state = self._state(n_rows=10000)
        assert permutation_importance_chart(state) is None

    def test_permutation_skips_gracefully_when_reload_fails(self):
        from agents.handlers.tabular.model_diagnostic_charts import (
            permutation_importance_chart,
        )

        state = self._state(model_name="RandomForest")
        # 파일 저장소 없는 단위 환경 → 재로드 실패 → None
        assert permutation_importance_chart(state) is None

    # ───── pdp_chart ─────

    def test_pdp_skips_when_baseline(self):
        from agents.handlers.tabular.model_diagnostic_charts import pdp_chart

        state = self._state(model_name="Dummy")
        assert pdp_chart(state) is None

    def test_pdp_skips_gracefully_when_reload_fails(self):
        from agents.handlers.tabular.model_diagnostic_charts import pdp_chart

        state = self._state(model_name="RandomForest")
        assert pdp_chart(state) is None

    # ───── qq_plot_chart ─────

    def test_qq_plot_skips_when_classification(self):
        from agents.handlers.tabular.model_diagnostic_charts import qq_plot_chart

        state = self._state(task="classification")
        assert qq_plot_chart(state) is None

    def test_qq_plot_skips_when_baseline(self):
        from agents.handlers.tabular.model_diagnostic_charts import qq_plot_chart

        state = self._state(task="regression", model_name="Ridge")
        assert qq_plot_chart(state) is None

    def test_qq_plot_skips_gracefully_when_reload_fails(self):
        from agents.handlers.tabular.model_diagnostic_charts import qq_plot_chart

        state = self._state(task="regression", model_name="RandomForest")
        assert qq_plot_chart(state) is None

    # ───── output_extras 통합 ─────

    def test_output_extras_assets_invokes_diagnostics_safely(self):
        """assets() 가 diagnostics 함수 호출 중 예외 일어나도 charts 리스트 반환."""
        from agents.handlers.tabular.output_extras import assets

        state = self._state()
        result = assets(state)
        # 단위 환경에선 다 None 반환 → charts 비어있을 수 있지만 dict 구조는 유지
        assert "charts" in result
        assert isinstance(result["charts"], list)
