"""outputs.style.iconography — lucide-icons 매핑.

공통 개념마다 아이콘 이름 하나. 이름을 SVG/PNG 경로로 바꾸는 일은 부르는 쪽이 한다.
"""

from __future__ import annotations

# 일반 아이콘 — 모든 보고서 공통
_COMMON_ICONS: dict[str, str] = {
    "data": "database",
    "code": "code",
    "report": "file-text",
    "kpi": "trending-up",
    "warning": "alert-circle",
    "success": "check-circle-2",
    "user": "users",
    "settings": "settings",
    "calendar": "calendar-days",
    "package": "package",
    "shield": "shield",
}


def lucide_icon_name(concept: str) -> str | None:
    """공통 개념 → lucide 아이콘 이름."""
    return _COMMON_ICONS.get(concept.lower())
