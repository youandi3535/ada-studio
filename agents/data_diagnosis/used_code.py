"""지금 돌고 있는 1단계 프로그램의 지문 — 프로그램을 고친 뒤 이어 갈 때, 옛 프로그램이 받은 AI 의 답을 쓰지 않는다."""

from __future__ import annotations

import hashlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_PLACES = ("agents/data_diagnosis", "pipelines/tabular_ml/diagnosis", "tools")


def _read_code_fingerprint() -> str:
    seen = hashlib.sha256()
    for place in _PLACES:
        for path in sorted((_ROOT / place).glob("*.py")):
            seen.update(path.name.encode() + path.read_bytes())
    return seen.hexdigest()[:16]


CODE = _read_code_fingerprint()
