"""pipelines.factory — 카테고리별 파이프라인 팩토리 (Day04 §4).

정형 머신러닝(tabular_ml) 1 카테고리만 지원.
"""
from __future__ import annotations

from typing import Type

from pipelines.base import BasePipeline


def _lazy_tabular_ml() -> Type[BasePipeline]:
    from pipelines.tabular_ml import TabularMLPipeline
    return TabularMLPipeline


PIPELINE_REGISTRY = {
    "tabular_ml": _lazy_tabular_ml,
}


class PipelineFactory:
    @staticmethod
    def create(category: str) -> BasePipeline:
        if category not in PIPELINE_REGISTRY:
            raise ValueError(
                f"Unknown category: {category}. "
                f"Allowed: {list(PIPELINE_REGISTRY)}"
            )
        cls = PIPELINE_REGISTRY[category]()
        return cls()

    @staticmethod
    def supported_categories() -> list[str]:
        return list(PIPELINE_REGISTRY.keys())
