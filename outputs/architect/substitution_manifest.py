"""outputs.architect.substitution_manifest — PPT 슬라이드 변형 매니페스트 (tabular_ml).

20슬라이드 골격의 슬라이드 role 별 spec·Tech Stack·verdict 어조·metric family 를 코드화.
카테고리 인자는 호환을 위해 받지만 tabular_ml 하나만 정의돼 있고, 미정의 값은 tabular_ml 로 폴백.

사용 흐름:
    >>> from outputs.architect.substitution_manifest import resolve_slide, resolve_tech_stack
    >>> variant = resolve_slide("shap_global", "tabular_ml")
    >>> stack = resolve_tech_stack("tabular_ml")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ==============================================================
# 1) 카테고리 상수
# ==============================================================

CATEGORY_TABULAR_ML = "tabular_ml"

SUPPORTED_CATEGORIES: tuple[str, ...] = (CATEGORY_TABULAR_ML,)


def _normalize_category(category: str | None) -> str:
    """카테고리 문자열 정규화 — 별칭·짧은 이름을 표준 키로 매핑.

    ml_pitch 의 사용자 입력은 ``tabular_ml`` 외에 ``ml`` / ``tabular`` 등 변종 가능.
    매니페스트 lookup 실패 시 ``tabular_ml`` 폴백.
    """
    if not category:
        return CATEGORY_TABULAR_ML
    c = category.strip().lower()
    aliases = {
        "ml": CATEGORY_TABULAR_ML,
        "tabular": CATEGORY_TABULAR_ML,
        "tabular_ml": CATEGORY_TABULAR_ML,
    }
    return aliases.get(c, CATEGORY_TABULAR_ML)


# ==============================================================
# 2) Tech Stack 프리셋 (S6 슬라이드)
# ==============================================================


@dataclass(frozen=True)
class TechStackItem:
    """Tech Stack 한 항목 — 도구 이름 + 역할 1줄.

    S6 슬라이드의 2단 위계 (소제목 + 설명) 의 입력.
    """

    name: str
    role: str  # 한국어 1줄 — "전처리·결측·인코딩 일괄" 등


TECH_STACK_BY_CATEGORY: dict[str, list[TechStackItem]] = {
    CATEGORY_TABULAR_ML: [
        TechStackItem("scikit-learn", "전처리 · 결측 · 인코딩 · 스케일링 일괄"),
        TechStackItem("CatBoost / LightGBM", "GBM 모델 — 범주형 자동 인코딩"),
        TechStackItem("SHAP", "전역 · 지역 변수 기여도 해석"),
        TechStackItem("MLflow", "실험 추적 · 메트릭 · 모델 레지스트리"),
    ],
}


# ==============================================================
# 3) 슬라이드 변형 (역할별 카테고리 매핑)
# ==============================================================


@dataclass(frozen=True)
class SlideVariant:
    """슬라이드 한 카테고리 변형 — title / layout / 시각 spec.

    Carrier 가 본 spec 을 기반으로 슬라이드 렌더. 실제 데이터는 ``ctx`` 에서 채움.
    """

    title_ko: str
    layout: str = "one_message"  # "chart_callout" / "method_flow" / "tech_stack" 등
    visual_type: str | None = None
    visual_spec: dict[str, Any] = field(default_factory=dict)
    # 슬라이드별 필수 ctx 필드 — 미충족 시 fallback 변형 트리거
    required_ctx_fields: tuple[str, ...] = ()
    # 자동 추론 도메인 해석을 노출할지 (True 이면 [auto-inferred] 라벨 부착)
    accepts_auto_domain: bool = True


# 슬라이드 역할(role) — 골격 슬라이드 ID 가 아니라 *의미 단위* 기준.
# 동일 role 은 카테고리별로 다른 SlideVariant 를 가짐.
SLIDE_SUBSTITUTIONS: dict[str, dict[str, SlideVariant]] = {
    # === EDA 4종 (S8 ~ S11) ===
    "eda_main_1": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="EDA · 주요 변수 1",
            layout="chart_callout",
            visual_type="chart_annotated_bar",
            required_ctx_fields=("eda.charts",),
        ),
    },
    "eda_main_2": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="EDA · 주요 변수 2",
            layout="chart_callout",
            visual_type="chart_annotated_bar",
        ),
    },
    "eda_main_3": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="EDA · 주요 변수 3",
            layout="chart_callout",
            visual_type="chart_annotated_bar",
        ),
    },
    "eda_extra": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="변수 간 상관 · 데이터 품질",
            layout="chart_callout",
            visual_type="chart_corr_heatmap",
        ),
    },
    # === Model Performance (S12) ===
    "model_perf": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="모델 성능 · 4-Metric 균형",
            layout="chart_callout",
            visual_type="chart_grouped_baseline",
            required_ctx_fields=("evaluation.primary_metric", "evaluation.metrics"),
        ),
    },
    # === SHAP Global (S13) ===
    "shap_global": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="SHAP Global Importance · Top 5",
            layout="chart_callout",
            visual_type="chart_annotated_bar",
            required_ctx_fields=("interpretation.global_importance",),
        ),
    },
    # === SHAP Cases (S14) ===
    "shap_cases": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="개별 예측 사례 · 3건",
            layout="one_message",
            required_ctx_fields=("interpretation.local_examples",),
        ),
    },
    # === Error CM (S15) ===
    "error_cm": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="Confusion Matrix · 오류 분석",
            layout="chart_callout",
            visual_type="diagram_confusion_matrix",
            required_ctx_fields=("evaluation.confusion_matrix",),
        ),
    },
    # === Segment (S16) ===
    "segment": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="세그먼트별 성능 비교",
            layout="one_message",
        ),
    },
    # === Policy Insight (S17) ===
    "policy_insight": {
        CATEGORY_TABULAR_ML: SlideVariant(
            title_ko="도입 정책 · 운영 룰",
            layout="one_message",
        ),
    },
}


# ==============================================================
# 4) verdict 별 어조 템플릿 (S2 · S17 · S19 분기)
# ==============================================================


@dataclass(frozen=True)
class VerdictTone:
    """verdict 별 슬라이드 어조 — title prefix · so_what 골격 · 색조."""

    s2_so_what_template: str  # {chosen} {metric_value} 등 format 변수
    s17_section_label: str
    s19_phase_pattern: str  # Phase 의 명명 패턴
    accent: str  # primary | warning | danger — 색조 힌트


VERDICT_TONES: dict[str, VerdictTone] = {
    "adopt": VerdictTone(
        s2_so_what_template=(
            "{chosen} 모델로 {use_case} 를 {metric_value} {metric_name} 으로 예측 — {horizon} 내 도입 권장"
        ),
        s17_section_label="도입 정책 · 운영 룰",
        s19_phase_pattern="Phase 1 (30일) 파일럿 → Phase 2 (90일) 전사 확장",
        accent="primary",
    ),
    "iterate": VerdictTone(
        s2_so_what_template=("{chosen} 모델 성능 {metric_value} {metric_name} — 부족 영역 보강 후 재학습 권장"),
        s17_section_label="보강 우선순위 · 재시도 조건",
        s19_phase_pattern="Phase 1 데이터 보강 → Phase 2 재학습 → Phase 3 재평가",
        accent="warning",
    ),
    "reject": VerdictTone(
        s2_so_what_template=("{chosen} 모델 성능 {metric_value} {metric_name} — 현 모델 도입 불가, 대안 모색 필요"),
        s17_section_label="폐기 사유 · 대안 권고",
        s19_phase_pattern="Phase 1 문제 재정의 → Phase 2 대안 모델 탐색 → Phase 3 검증",
        accent="danger",
    ),
}


# ==============================================================
# 5) 카테고리별 primary metric 타입 (typed schema assert 에 사용)
# ==============================================================

# 카테고리 → 허용 metric family 목록.
# evaluation.primary_metric.name 이 여기 속하지 않으면 fallback 슬라이드 변형 트리거.
METRIC_FAMILY_BY_CATEGORY: dict[str, frozenset[str]] = {
    CATEGORY_TABULAR_ML: frozenset(
        {
            "accuracy",
            "f1",
            "precision",
            "recall",
            "roc_auc",
            "pr_auc",
            "log_loss",
            "mae",
            "mse",
            "rmse",
            "r2",
            "mape",  # regression 도 허용
        }
    ),
}


# ==============================================================
# 6) 공개 API
# ==============================================================


def resolve_tech_stack(category: str | None) -> list[TechStackItem]:
    """카테고리 → Tech Stack 아이템 리스트.

    매니페스트 미정의 카테고리는 ``tabular_ml`` 폴백.
    실제 ctx 의 ``model_selection.chosen`` 등이 있으면 호출 측에서 override 가능.
    """
    cat = _normalize_category(category)
    return list(TECH_STACK_BY_CATEGORY.get(cat, TECH_STACK_BY_CATEGORY[CATEGORY_TABULAR_ML]))


def resolve_slide(slide_role: str, category: str | None) -> SlideVariant | None:
    """슬라이드 역할 + 카테고리 → SlideVariant.

    ``slide_role`` 은 골격 슬라이드 ID 가 아니라 *의미 단위* (예: ``shap_global``).
    매니페스트 미정의 역할은 ``None`` 반환 — 호출 측이 골격 디폴트 사용.
    """
    cat = _normalize_category(category)
    role_map = SLIDE_SUBSTITUTIONS.get(slide_role)
    if not role_map:
        return None
    return role_map.get(cat) or role_map.get(CATEGORY_TABULAR_ML)


def resolve_verdict_tone(verdict: str | None) -> VerdictTone:
    """verdict 문자열 → 어조 템플릿. 미정/미지원 verdict 는 ``adopt`` 폴백."""
    v = (verdict or "").strip().lower()
    return VERDICT_TONES.get(v, VERDICT_TONES["adopt"])


def is_metric_compatible(category: str | None, metric_name: str) -> bool:
    """카테고리 ↔ metric 호환성 체크 (typed schema assert).

    호환 X 시 호출 측이 fallback 변형 슬라이드로 스왑하도록 신호.
    """
    cat = _normalize_category(category)
    name = (metric_name or "").strip().lower()
    allowed = METRIC_FAMILY_BY_CATEGORY.get(cat, METRIC_FAMILY_BY_CATEGORY[CATEGORY_TABULAR_ML])
    return name in allowed


def check_required_ctx_fields(variant: SlideVariant, ctx: Any) -> list[str]:
    """SlideVariant 의 필수 ctx 필드 충족 여부 — 미충족 필드 리스트 반환.

    빈 리스트면 모두 충족. 비어있지 않으면 호출 측이 fallback 변형 트리거.

    ``ctx`` 는 ReportContext 인스턴스. 필드 경로는 점 표기 (``eda.charts``).
    """
    missing: list[str] = []
    for path in variant.required_ctx_fields:
        cur: Any = ctx
        ok = True
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                ok = False
                break
        if not ok:
            missing.append(path)
            continue
        # 리스트·dict 의 비어있음 도 미충족으로 간주
        if isinstance(cur, (list, dict)) and len(cur) == 0:
            missing.append(path)
    return missing


__all__ = [
    "CATEGORY_TABULAR_ML",
    "SUPPORTED_CATEGORIES",
    "TechStackItem",
    "SlideVariant",
    "VerdictTone",
    "TECH_STACK_BY_CATEGORY",
    "SLIDE_SUBSTITUTIONS",
    "VERDICT_TONES",
    "METRIC_FAMILY_BY_CATEGORY",
    "resolve_tech_stack",
    "resolve_slide",
    "resolve_verdict_tone",
    "is_metric_compatible",
    "check_required_ctx_fields",
]
