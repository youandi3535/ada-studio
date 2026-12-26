"""모든 열 이름을 영어 소문자(띄어쓰기 없음)로 — 1단계가 표에 하는 유일한 고침.

모델 도구 가운데는 열 이름이 영어 소문자·밑줄이어야 읽는 것이 있다. 1단계가 끝날 때 원래 이름 → 새 이름을 정해
plan["rename"] 에 남기고, ``apply_plan`` 이 마지막에 바꾼다. 진단은 원래 이름으로 하고, 원래 이름은 화면·보고서에
보일 수 있게 남는다. 영어 이름은 규칙으로 바꾸고(Ticket No → ticket_no), 한글 등은 AI 가 뜻을 보고 붙인 영어 이름을
같은 규칙으로 다듬는다. 쓸 수 없으면 col_번호.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

MAX_NAME = 40
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


_MARKS = (("%", "pct"), ("+", "plus"), ("#", "no"), ("&", "and"), ("@", "at"), ("<=", "le"), (">=", "ge"),
          ("<", "lt"), (">", "gt"), ("=", "eq"))  # fmt: skip


def ascii_name(name: Any) -> str | None:
    """영어·숫자로만 된 이름을 소문자·밑줄로. 한글 등 다른 글자가 있으면 None(뜻을 보고 영어로 옮겨야 한다)."""
    text = str(name).strip()
    if not text or re.search(r"[^\x00-\x7f]", text):
        return None
    text = _CAMEL.sub("_", text) if not text.isupper() else text  # PassengerId → passenger_id, 단 ID·AGE 는 그대로
    for mark, word in _MARKS:  # 기호도 뜻이 있다 — 지우면 'a+b' 와 'a-b' 가 같은 이름이 된다
        text = text.replace(mark, f"_{word}_")
    out = re.sub(r"[^0-9a-z]+", "_", text.lower()).strip("_")
    if not out:
        return None
    out = f"c_{out}" if out[0].isdigit() else out
    return out[:MAX_NAME].rstrip("_")


def build_rename(names: Iterable[Any], english: Mapping[str, Any] | None = None) -> dict[str, str]:
    """원래 이름 → 새 이름. english: AI 가 한글 등의 이름에 붙인 영어(같은 규칙으로 다듬는다). 겹치면 _2, _3."""
    english = english or {}
    out: dict[str, str] = {}
    used: set[str] = set()
    for i, name in enumerate(names, 1):
        key = str(name)
        base = ascii_name(key) or ascii_name(english.get(key) or "") or f"col_{i}"
        new, n = base, 2
        while new in used:
            new, n = f"{base}_{n}", n + 1
        used.add(new)
        out[key] = new
    return out


def renamed(plan: Mapping[str, Any] | None, name: Any) -> Any:
    """plan 의 원래 열 이름을 바뀐 이름으로. 바꾸지 않은 이름·None 은 그대로."""
    if name is None:
        return None
    return ((plan or {}).get("rename") or {}).get(str(name), name)


def original(plan: Mapping[str, Any] | None, name: Any) -> Any:
    """바뀐 이름을 원래 이름으로(1단계를 다시 볼 때)."""
    back = {v: k for k, v in ((plan or {}).get("rename") or {}).items()}
    return back.get(name, name) if name is not None else None
