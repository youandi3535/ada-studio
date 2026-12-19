"""tools.tool_definition — 에이전트가 쓰는 도구 하나의 모양 (이름·설명·실행 함수·값 설명)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Tool:
    """에이전트가 고를 수 있는 도구 하나. args = {이름: 설명}."""

    name: str
    description: str
    run: Callable[..., Any]
    args: dict[str, str] = field(default_factory=dict)
