"""ada.core.metric_summary — best_model 지표를 보고서용 대표 지표로 정리한다.

eval_agent(평가 단계)와 outputs.context.builder(보고서 문맥)가 같은 규칙을 쓴다.
"""

from __future__ import annotations

from typing import Any

__all__ = ["metric_direction", "normalize_metrics", "pick_primary_metric"]

#: 이 글자가 이름에 들어가면 낮을수록 좋은 지표로 본다.
_LOWER_IS_BETTER_TOKENS: tuple[str, ...] = ("rmse", "mae", "mape", "smape", "loss")

#: 카테고리별 대표 지표 우선순위.
_PREFERRED_PRIMARY: dict[str, list[str]] = {
    "tabular_ml": ["auc", "roc_auc", "f1", "accuracy", "rmse", "mae"],
}


def metric_direction(name: str) -> str:
    """지표 이름으로 방향을 정한다: "lower_better" 또는 "higher_better"."""
    lowered = name.lower()
    if any(token in lowered for token in _LOWER_IS_BETTER_TOKENS):
        return "lower_better"
    return "higher_better"


def normalize_metrics(metrics_raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{이름: 값} 을 {이름: {"value": 값, ...}} 꼴로 맞춘다."""
    normalized: dict[str, dict[str, Any]] = {}
    for name, value in metrics_raw.items():
        if isinstance(value, (int, float)):
            normalized[str(name)] = {"value": float(value)}
        elif isinstance(value, dict):
            normalized[str(name)] = {**value}
        else:
            normalized[str(name)] = {"value": value}
    return normalized


def pick_primary_metric(metrics: dict[str, dict[str, Any]], category: str) -> dict[str, Any]:
    """카테고리 우선순위로 대표 지표를 고른다. 후보가 없으면 첫 지표, 지표가 없으면 {}."""
    preferred = _PREFERRED_PRIMARY.get(category, [])
    name = next((p for p in preferred if p in metrics), None)
    if not name and metrics:
        name = next(iter(metrics))
    if not name:
        return {}
    return {"name": name, "value": metrics[name].get("value"), "direction": metric_direction(name)}
