"""ada.core.intent_tags — user_intent 의 게이트 태그 "(태그: 값)" 붙이기·떼기.

- append_intent_tag: 게이트(G2/G3/G4)가 선택 결과를 user_intent 에 붙인다.
  같은 태그가 이미 있으면 지우고 새 값으로 바꾼다(resume 마다 누적되던 오염 방지).
- strip_intent_tags: PPT 에 보여 줄 때 태그를 떼고 핵심 문장만 남긴다.
"""

from __future__ import annotations

import re

__all__ = ["INTENT_TAGS", "append_intent_tag", "strip_intent_tags"]

#: 게이트가 user_intent 에 붙이는 태그 이름.
INTENT_TAGS: tuple[str, ...] = ("분석 방향", "주제", "방법론", "모델 전략")
_TAG_ALT = "|".join(INTENT_TAGS)
_LEADING_TAG_RE = re.compile(rf"^(?:{_TAG_ALT})\s*:\s*(.+)$")
_TAG_SUFFIX_RE = re.compile(rf"\s*\((?:{_TAG_ALT})\s*:")


def append_intent_tag(base: str | None, tag: str, value: str | None) -> str:
    """``base`` 에 ``(tag: value)`` suffix 를 멱등하게 부착.

    - 동일 tag 의 기존 suffix 는 제거 후 교체 → 누적 방지 + 재선택 반영
    - base 가 비면 ``tag: value`` 형식 (기존 동작 보존)
    - value 가 비면 base 정리만 수행
    """
    base = (base or "").strip()
    value = (value or "").strip()

    # 기존 동일 태그 suffix 제거. 값 내부의 닫는 괄호까지는 비대응 (보수적) —
    # 시스템이 붙이는 suffix 는 본 헬퍼만 거치므로 형식이 일정함.
    pattern = re.compile(r"\s*\(" + re.escape(tag) + r":[^)]*\)")
    base = pattern.sub("", base).strip()
    # base 가 "태그: 값" 단독 형식으로 시작했던 케이스도 정리
    bare = re.compile(r"^" + re.escape(tag) + r":[^(]*$")
    if bare.match(base):
        base = ""

    if not value:
        return base
    if not base:
        return f"{tag}: {value}"
    return f"{base} ({tag}: {value})"


def strip_intent_tags(raw: str | None, *, max_len: int, empty_text: str) -> str:
    """표시용 user_intent: 맨 앞 "태그:" 와 뒤의 "(태그: …)" 들을 떼고 max_len 으로 자른다.

    예: "분석 방향: 생존자 분류 (주제: 승객) (방법론: 앙상블)" → "생존자 분류".
    남는 글이 없으면 empty_text 를 돌려준다.
    """
    s = (raw or "").strip()
    m = _LEADING_TAG_RE.match(s)
    if m:
        s = m.group(1).strip()
    cut = _TAG_SUFFIX_RE.search(s)
    if cut:
        s = s[: cut.start()].strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s or empty_text
