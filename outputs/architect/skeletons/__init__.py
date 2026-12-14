"""outputs.architect.skeletons — 보고서 Skeleton.

현재 등록: ML Pitch — tabular_ml 전용 (20장 고정).

공통 규약:
    - 첫 슬라이드 = Cover, 마지막 슬라이드 = Closing (Thank You + Q&A).
    - SlideSpec.so_what 은 Action Title 스타일 (완전 문장 결론).
    - body_outline 은 MECE 3개 기본, 5개 이내.
    - 슬라이드 6 의 title_ko = "현행 방식의 한계" 통일.
"""

from outputs.architect.skeletons.ml_pitch import build as build_ml_pitch  # noqa: F401

# Skeleton 이름 → build 함수 dispatch.
SKELETON_REGISTRY = {
    "ML Pitch": build_ml_pitch,
}

SKELETON_NAMES = tuple(SKELETON_REGISTRY.keys())

# 기본 Skeleton — pick_skeleton 이 미매칭 시 폴백.
DEFAULT_SKELETON = "ML Pitch"
