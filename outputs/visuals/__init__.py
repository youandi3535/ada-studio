"""outputs.visuals — PPT 슬라이드 비주얼.

모듈:
    visual_dna.py    — 보고서 단위 공유 스타일 (한 번 고정 → 모든 비주얼 따름)
    selector.py      — SlideSpec.visual_spec.type 자동 선정
    render.py        — matplotlib 차트 렌더 (한글 폰트 등록 포함)
"""

from outputs.visuals.selector import select_visual_type  # noqa: F401
from outputs.visuals.visual_dna import VisualDNA, default_dna  # noqa: F401
