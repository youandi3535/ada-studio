"""tools.visual — PPT 시각 도구 (CPU 전용, 외부 호출 없음).

모듈:
    svg_tool  : Lucide SVG 아이콘 → PNG, 색상 동적 적용
    font_tool : Pretendard 폰트 경로·이름
"""

from tools.visual.font_tool import (  # noqa: F401
    PRETENDARD_AVAILABLE,
    get_font_name,
)
from tools.visual.svg_tool import (  # noqa: F401
    icon_for_slide,
    svg_to_png_recolored,
)
