"""5단계 재시도 뒤 G5 재진입 — 사용자가 고른 모델을 이번 회차 학습 결과에서 다시 고른다."""

from __future__ import annotations

from ada.core.state import PipelineState
from agents.gates.model_comparison_reporter import ModelComparisonReporterAgent


def _model(name: str, f1: float, version: str = "v1") -> dict:
    return {"model_name": name, "metrics": {"val_f1": f1}, "minio_path": f"s3://m/{name}_{version}.pkl"}


_PROPOSALS = [
    {"id": 1, "title": "RF", "metrics": {"val_f1": 0.50}, "minio_path": "s3://m/RF_v1.pkl"},
    {"id": 2, "title": "XGB", "metrics": {"val_f1": 0.48}, "minio_path": "s3://m/XGB_v1.pkl"},
]


def _reloop_state(pipeline_state_min, best_name: str) -> PipelineState:
    trained = [_model("DummyClassifier", 0.3, "v2"), _model("RF", 0.70, "v2"), _model("XGB", 0.72, "v2")]
    best = dict(next(m for m in trained if m["model_name"] == best_name))
    best.update(is_best=True, objective_metric="val_f1", objective_value=best["metrics"]["val_f1"])
    return pipeline_state_min.with_update(re_loop_count=1, trained_models=trained, best_model=best)


def test_first_pass_choice_uses_proposal(pipeline_state_min):
    out = ModelComparisonReporterAgent()._apply_choice(pipeline_state_min, {"adopted_rank": 1}, _PROPOSALS)
    assert out.best_model["minio_path"] == "s3://m/RF_v1.pkl"


def test_reloop_keeps_new_result_of_chosen_model(pipeline_state_min):
    state = _reloop_state(pipeline_state_min, "RF")
    out = ModelComparisonReporterAgent()._apply_choice(state, {"adopted_rank": 1}, _PROPOSALS)
    assert out.best_model["minio_path"] == "s3://m/RF_v2.pkl"
    assert out.best_model["metrics"]["val_f1"] == 0.70


def test_reloop_picks_chosen_model_from_new_results(pipeline_state_min):
    # metrics 는 XGB 를 골랐지만 사용자는 1차에서 RF 를 골랐다 → 이번 회차 RF 로.
    state = _reloop_state(pipeline_state_min, "XGB")
    out = ModelComparisonReporterAgent()._apply_choice(state, {"adopted_rank": 1}, _PROPOSALS)
    assert out.best_model["model_name"] == "RF"
    assert out.best_model["minio_path"] == "s3://m/RF_v2.pkl"
    assert out.best_model["objective_value"] == 0.70


def test_reloop_without_chosen_model_keeps_metrics_pick(pipeline_state_min):
    state = _reloop_state(pipeline_state_min, "XGB").with_update(
        trained_models=[_model("DummyClassifier", 0.3, "v2"), _model("XGB", 0.72, "v2")]
    )
    out = ModelComparisonReporterAgent()._apply_choice(state, {"adopted_rank": 1}, _PROPOSALS)
    assert out.best_model["model_name"] == "XGB"
    assert out.best_model["minio_path"] == "s3://m/XGB_v2.pkl"
