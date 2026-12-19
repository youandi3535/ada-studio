"""tests.integration.test_skeleton_regression — ML Pitch skeleton 회귀 게이트.

ml_pitch ``build()`` 가 *불변식* 을 유지하는지 검증.

검증 매트릭스:
    {tabular_ml} × {empty ctx, rich+adopt, rich+iterate, rich+reject}

불변식:
    1) ``build()`` 가 항상 20 슬라이드 생성 (front 3 + section 1~5 + closing 1)
    2) 필수 slot ID 존재 — cover · agenda · exec_summary · roadmap · closing
    3) 메시지 트리는 root + 5개 서브 root (problem/solution/results/impact/plan)
    4) verdict 분기 — adopt vs iterate vs reject 의 S3 so_what 가 달라야 함
    5) 카테고리 매니페스트 — Tech Stack 슬라이드의 첫 항목이 카테고리 프리셋과 일치
    6) Auto-inferred 라벨 — domain_source=='auto' 일 때만 ``[auto-inferred]`` 마커 부착

"""

from __future__ import annotations

from typing import Any

import pytest

from outputs.architect.plan import ReportPlan, SlideSpec
from outputs.architect.skeletons import ml_pitch
from outputs.architect.substitution_manifest import resolve_tech_stack
from tests.integration._skeleton_ctx_factory import make_empty_ctx, make_rich_ctx

# 카테고리 ↔ skeleton 모듈 매핑
_CATEGORIES: dict[str, Any] = {
    "tabular_ml": ml_pitch,
}

_VERDICTS = ("adopt", "iterate", "reject")


# ==============================================================
# 헬퍼
# ==============================================================


def _all_slides(plan: ReportPlan) -> list[SlideSpec]:
    """ReportPlan 의 모든 슬라이드를 평탄화."""
    return [sl for sec in plan.sections for sl in sec.slides]


def _slide_ids(plan: ReportPlan) -> set[str]:
    return {sl.id for sl in _all_slides(plan)}


def _find_slide(plan: ReportPlan, slide_id: str) -> SlideSpec:
    for sl in _all_slides(plan):
        if sl.id == slide_id:
            return sl
    raise AssertionError(f"slide '{slide_id}' missing from plan")


# ==============================================================
# 1) 슬라이드 개수 불변식
# ==============================================================


@pytest.mark.integration
@pytest.mark.parametrize("category", list(_CATEGORIES))
def test_empty_ctx_yields_20_slides(category: str) -> None:
    """빈 ctx 라도 placeholder 빌더 경로로 20장 생성."""
    ctx = make_empty_ctx(category)
    plan = _CATEGORIES[category].build(ctx, {})
    total = sum(len(sec.slides) for sec in plan.sections)
    assert total == 20, f"{category}: expected 20 slides, got {total}"


@pytest.mark.integration
@pytest.mark.parametrize("category", list(_CATEGORIES))
@pytest.mark.parametrize("verdict", _VERDICTS)
def test_rich_ctx_yields_20_slides(category: str, verdict: str) -> None:
    """풍부 ctx + verdict 3분기 모두 20장 유지."""
    ctx = make_rich_ctx(category, verdict)
    plan = _CATEGORIES[category].build(ctx, {})
    total = sum(len(sec.slides) for sec in plan.sections)
    assert total == 20, f"{category}/{verdict}: expected 20 slides, got {total}"


# ==============================================================
# 2) 필수 slot ID — 모든 카테고리 공통
# ==============================================================


_REQUIRED_SLIDE_IDS = {
    "cover",
    "agenda",
    "exec_summary",
    "hypothesis",
    "p3_alt_limits",
    "i1_kpi",
    "eda_findings",
    "error_analysis",
    "insights_derived",
    "as_is_to_be",
    "i3_roi",
    "risk_mitigation",
    "roadmap",
    "closing",
}

# ml_pitch 는 S5+S6 병합으로 p2_pain 슬롯이 insight_synthesis 로 대체됨.
_CATEGORY_EXTRA_SLOT = {
    "tabular_ml": "insight_synthesis",
}


@pytest.mark.integration
@pytest.mark.parametrize("category", list(_CATEGORIES))
def test_required_slot_ids_present(category: str) -> None:
    """공통 slot ID + 카테고리별 추가 슬롯이 채워져 있어야 함."""
    ctx = make_rich_ctx(category, "adopt")
    plan = _CATEGORIES[category].build(ctx, {})
    ids = _slide_ids(plan)
    required = _REQUIRED_SLIDE_IDS | {_CATEGORY_EXTRA_SLOT[category]}
    missing = required - ids
    assert not missing, f"{category}: missing slot IDs {sorted(missing)}"


# ==============================================================
# 3) 메시지 트리 — root + 5 서브 root
# ==============================================================


_REQUIRED_MESSAGE_NODES = {"root", "problem_root", "solution_root", "results_root", "impact_root", "plan_root"}


@pytest.mark.integration
@pytest.mark.parametrize("category", list(_CATEGORIES))
def test_message_tree_has_root_and_subroots(category: str) -> None:
    ctx = make_rich_ctx(category, "adopt")
    plan = _CATEGORIES[category].build(ctx, {})
    msg_ids = {m.id for m in plan.message_tree}
    missing = _REQUIRED_MESSAGE_NODES - msg_ids
    assert not missing, f"{category}: message_tree missing {sorted(missing)}"


# ==============================================================
# 4) verdict 분기 — S3 so_what / S20 결론
# ==============================================================


@pytest.mark.integration
@pytest.mark.parametrize("category", list(_CATEGORIES))
def test_verdict_changes_exec_summary_so_what(category: str) -> None:
    """3 verdict 가 exec_summary.so_what 에서 서로 달라야 함."""
    so_whats: dict[str, str] = {}
    for v in _VERDICTS:
        ctx = make_rich_ctx(category, v)
        plan = _CATEGORIES[category].build(ctx, {})
        so_whats[v] = _find_slide(plan, "exec_summary").so_what or ""
    # 모두 비어 있지 않고, 모두 서로 달라야 함
    assert all(so_whats.values()), f"{category}: empty so_what in {so_whats}"
    assert len(set(so_whats.values())) == 3, f"{category}: expected 3 distinct so_whats, got {so_whats}"


@pytest.mark.integration
@pytest.mark.parametrize("category", list(_CATEGORIES))
def test_verdict_reject_closing_signals_no_adopt(category: str) -> None:
    """verdict=reject 일 때 closing body 에 '불가' / '폐기' 시그널이 있어야 함."""
    ctx = make_rich_ctx(category, "reject")
    plan = _CATEGORIES[category].build(ctx, {})
    closing = _find_slide(plan, "closing")
    body_joined = " ".join(closing.body_outline)
    assert any(token in body_joined for token in ("불가", "폐기", "거절", "재정의")), (
        f"{category}/reject: closing body lacks reject signal — {body_joined}"
    )


# ==============================================================
# 5) Tech Stack 매니페스트 — 카테고리 프리셋과 일치
# ==============================================================


@pytest.mark.integration
@pytest.mark.parametrize("category", list(_CATEGORIES))
def test_tech_stack_uses_category_manifest_preset(category: str) -> None:
    """Tech Stack 슬라이드 body 의 첫 항목이 카테고리 매니페스트 프리셋과 일치.

    ml_pitch 는 데이터·도구가 S7(방법) 으로 이관되어 Tech Stack 이
    p3_alt_limits 슬라이드에 배치. 그 외 3 카테고리는 p2_pain 에 배치.
    """
    ctx = make_rich_ctx(category, "adopt")
    plan = _CATEGORIES[category].build(ctx, {})
    preset = resolve_tech_stack(category)
    assert preset, f"manifest preset missing for {category}"
    preset_first_name = preset[0].name

    tech_slide_id = "p3_alt_limits" if category == "tabular_ml" else "p2_pain"
    slide = _find_slide(plan, tech_slide_id)
    # ml 은 stack 이 visual_spec.spec(도구 카드)에, 그 외는 body_outline 에 위치 → 둘 다 검사.
    spec = getattr(slide.visual_spec, "spec", None) or {}
    haystack = " ".join(slide.body_outline) + " " + str(spec)
    assert preset_first_name in haystack, (
        f"{category}: tech stack '{preset_first_name}' missing in {tech_slide_id} — {haystack[:200]}"
    )
