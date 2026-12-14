"""dict → dataclass 복원이 X | None 표기에서도 되는지 확인한다.

X | None(types.UnionType)에는 __origin__ 이 없어, 예전 복원 코드는 SlideSpec.visual_spec 을 dict 로 남겼고
그 결과 PPT 의 차트 슬라이드 7곳에서 차트가 빠졌다(타입 표기 현대화 뒤 E2E 에서 발견).
"""

from __future__ import annotations

from outputs.architect.plan import ReportPlan, VisualSpec


def test_optional_visual_spec_is_hydrated():
    plan = ReportPlan.from_dict(
        {"sections": [{"slides": [{"id": "e4_performance", "visual_spec": {"type": "chart_annotated_bar"}}]}]}
    )
    spec = plan.sections[0].slides[0].visual_spec
    assert isinstance(spec, VisualSpec)
    assert spec.type == "chart_annotated_bar"


def test_missing_visual_spec_stays_none():
    plan = ReportPlan.from_dict({"sections": [{"slides": [{"id": "cover"}]}]})
    assert plan.sections[0].slides[0].visual_spec is None
