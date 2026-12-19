"""agents.handlers.tabular.proposer — G2/G3 fallback.

Day 11+:
    archetype 분류 결과를 G1/G2 제안에 반영.
    - extreme_imbalance → G2 에 비용 기반 임계값·클래스 가중치 안 + 신뢰도 경고
    - p_gg_n → G1 에 "차원 축소·피처 선택" 옵션 가산
"""

from __future__ import annotations

from typing import Any


def _archetype_primary(state: Any) -> str | None:
    profile = getattr(state, "data_profile", None) or {}
    return ((profile.get("archetype") or {}).get("primary")) or None


def g1(state: Any) -> list[dict[str, Any]]:
    """G1 — 분석 방향 fallback 제안."""
    base = [
        {"id": 1, "title": "분류/회귀 예측", "rationale": "타겟 컬럼 기반 지도학습", "score": 0.85},
        {"id": 2, "title": "피처 중요도 분석", "rationale": "주요 변수 식별", "score": 0.65},
        {"id": 3, "title": "세그먼트 비교", "rationale": "타겟 분포에 따른 집단 분석", "score": 0.55},
    ]
    primary = _archetype_primary(state)
    if primary == "p_gg_n":
        base.append(
            {
                "id": 4,
                "title": "차원 축소·피처 선택",
                "rationale": "피처가 행보다 많거나 동등 — 정규화 선형 모델 또는 피처 선택 우선",
                "score": 0.75,
            }
        )
    return base


def g2(state: Any) -> list[dict[str, Any]]:
    """G2 — 분석 방법론 fallback 제안.

    decision-aware:
      - extreme_imbalance (>=1000:1) -> 비용 기반 임계값 + 클래스 가중치 안 우선, 신뢰도 경고
    """
    primary = _archetype_primary(state)

    if primary == "extreme_imbalance":
        return [
            {
                "id": 1,
                "title": state.category,
                "rationale": (
                    "클래스 비율 1:1000 이상 — 클래스 가중치 + 비용 기반 임계값 필수. "
                    "SMOTE 는 메모리 폭주 위험으로 제외. 소수 클래스 표본이 적어 결과 신뢰도 낮음."
                ),
                "score": 0.9,
            },
        ]

    base = [
        {"id": 1, "title": state.category, "rationale": "현재 카테고리 유지", "score": 0.9},
    ]
    return base
