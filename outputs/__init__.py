"""ADA — 결과물 생성기 (PPT 1종).

OUT-01 PPT (.pptx)  PresentationGeneratorV2 — ReportArchitect 의 report_plan 을
pptx_designer 로 렌더. plan 이 없거나 렌더 실패 시 V1(outputs/ppt.py) 로 폴백(경고 로그).
"""

from outputs.ppt import PresentationGenerator  # noqa: F401  (V1 — 폴백용)
from outputs.ppt_v2 import PresentationGeneratorV2  # noqa: F401

GENERATORS = {
    "OUT-01": PresentationGeneratorV2,
}

# 카테고리별 PPT 테마 색상
CATEGORY_COLORS = {
    "tabular_ml": "#2563eb",  # 파랑
}
