"""ADA — 결과물 생성기 (PPT 1종).

OUT-01 PPT (.pptx)  ReportPlanPresentationGenerator — ReportArchitect 의 report_plan 을
pptx_designer 로 렌더. plan 이 없거나 렌더 실패 시 V1(outputs/fallback_ppt.py) 로 폴백(경고 로그).
"""

from outputs.fallback_ppt import FallbackPresentationGenerator  # noqa: F401  (V1 — 폴백용)
from outputs.report_plan_ppt import ReportPlanPresentationGenerator  # noqa: F401

GENERATORS = {
    "OUT-01": ReportPlanPresentationGenerator,
}
