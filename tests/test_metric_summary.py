"""ada.core.metric_summary — 대표 지표 고르기와 방향 판정."""

from __future__ import annotations

from ada.core.metric_summary import metric_direction, normalize_metrics, pick_primary_metric


def test_direction_by_name() -> None:
    assert metric_direction("val_rmse") == "lower_better"
    assert metric_direction("Log_Loss") == "lower_better"
    assert metric_direction("roc_auc") == "higher_better"


def test_normalize_keeps_dicts_and_wraps_numbers() -> None:
    out = normalize_metrics({"f1": 1, "auc": {"value": 0.9, "std": 0.01}, "note": "x"})
    assert out == {"f1": {"value": 1.0}, "auc": {"value": 0.9, "std": 0.01}, "note": {"value": "x"}}


def test_primary_follows_category_preference_then_first() -> None:
    metrics = normalize_metrics({"accuracy": 0.8, "auc": 0.85})
    assert pick_primary_metric(metrics, "tabular_ml") == {"name": "auc", "value": 0.85, "direction": "higher_better"}
    assert pick_primary_metric(normalize_metrics({"val_mae": 2.0}), "tabular_ml")["direction"] == "lower_better"
    assert pick_primary_metric({}, "tabular_ml") == {}
