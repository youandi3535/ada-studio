"""열 이름의 뜻 — 이름만으로 무슨 값인지 알 수 없는 열을 찾고, 사람이 알려 준 뜻을 이름 대신 읽는다.

열 이름 자체는 절대 바꾸지 않는다(답·계획·개인정보 가리기가 모두 이름으로 이어져 있다).
이름으로 짐작하는 곳은 모두 ``is_named_like`` 를 거치고, 사람이 뜻을 적은 열은 그 뜻으로 짐작한다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ada.security.pii_masking import mask_text

MAX_MEANING = 60  # 뜻으로 받는 글자 수
_meanings: ContextVar[dict[str, str] | None] = ContextVar("column_meanings", default=None)

_GENERIC = re.compile(  # 자리를 채운 이름: col_3, feature12, 열3, Unnamed: 2
    r"(?i)^(?:(?:col|column|var|variable|attr|attribute|unnamed|열|변수|컬럼|필드)[\s:_.\-]*\d*|"
    r"(?:feat|feature|field|input|param|value|data|item|항목|특성|값)[\s:_.\-]*\d+)$"
)
_LETTER_NUMBER = re.compile(r"^([A-Za-z]{1,2}|[가-힣])[\s_.\-]?\d{1,4}$")  # x0, V17, Q1, 가3
_KNOWN_SHORT = set("y id no co2 o3 so2 no2 pm10 pm25 t3 t4 b12 h1 a1c".split())
FAMILY = 6  # 이름이 번호만 다른 열이 이만큼이면 한 묶음으로 본다
NAMELESS_FAMILY = 41  # 이름이 번호뿐인 열(열1 … 열28)은 저마다 다른 값일 수 있어, 아주 많을 때만 묶는다
_YEAR = re.compile(r"^(?:19|20)\d\d$")
_DONT_KNOW = re.compile(
    r"(?i)^(?:모름|모른다|모릅니다|모르겠.*|몰라요?|없음|알\s*수\s*없.*|unknown|n/?a|none|[?？\-.\s]*)$"
)


@contextmanager
def use_meanings(meanings: dict[str, str] | None) -> Iterator[None]:
    """이 안에서는 사람이 적은 뜻으로 이름을 읽는다."""
    token = _meanings.set(dict(meanings or {}))
    try:
        yield
    finally:
        _meanings.reset(token)


@contextmanager
def ignore_meaning_of(name: str) -> Iterator[None]:
    """이 안에서는 이 열만 뜻 없이 이름 그대로 읽는다."""
    with use_meanings({k: v for k, v in (_meanings.get() or {}).items() if k != name}):
        yield


def get_person_meaning(name: str) -> str | None:
    """사람이 적은 뜻. 없으면 None."""
    return (_meanings.get() or {}).get(name)


def get_readable_name(name: str) -> str:
    """이름으로 짐작할 때 읽을 말 — 사람이 적은 뜻이 있으면 그 뜻."""
    return get_person_meaning(name) or name


def get_known_meanings() -> dict[str, str]:
    """지금 쓰고 있는 {열: 뜻}."""
    return _meanings.get() or {}


def get_display_name(name: str) -> str:
    """사람에게 보일 이름. 뜻을 알면 함께 적는다."""
    meaning = get_person_meaning(name)
    return f"{name}({meaning})" if meaning and meaning != name else name


def show_meanings(text: str) -> str:
    """글 속의 '열 이름' 뒤에 사람이 적은 뜻을 붙인다."""
    known = {n: m for n, m in (_meanings.get() or {}).items() if m != n}
    if not known or "'" not in text:
        return text
    names = "|".join(re.escape(n) for n in sorted(known, key=len, reverse=True))
    return re.sub(rf"'({names})'", lambda m: f"'{get_display_name(m[1])}'", text)


def is_named_like(pattern: re.Pattern[str], name: str) -> bool:
    """이름(사람이 뜻을 적었으면 그 뜻)이 이 모양인지."""
    meaning = get_person_meaning(name)
    return any(pattern.search(word) for word in (_list_ways_to_say(meaning) if meaning else (name,)))


def remove_explanation(meaning: str) -> str:
    """괄호 속 설명과 '입니다' 를 뗀 뜻."""
    short = re.sub(r"\s*[(\[].*?[)\]]", "", meaning).strip()
    return re.sub(r"\s*(?:입니다|이에요|예요|(?<![네책게모타레직])임|이다)\.?$", "", short).strip()


def _list_ways_to_say(meaning: str) -> list[str]:
    """사람은 열 이름처럼 짧게 적지 않는다: '환자의 나이 (세)' → 나이, 'age of patient' → age."""
    ways = [meaning]
    short = remove_explanation(meaning)
    ways.append(short)
    if re.search(r"[가-힣]", short):
        ways.append(short.split(" ")[-1])  # 우리말은 맨 뒤 낱말이 무엇인지를 말한다
    else:
        ways.append(re.split(r"(?i)\s+(?:of|in)\s+", short)[0])
    return [w for w in dict.fromkeys(ways) if w]


def clean_meaning(text: object, limit: int = MAX_MEANING) -> str | None:
    """사람이 적은 글을 한 줄로 다듬는다. 비었거나 '모름'이면 None. 개인정보는 가린다."""
    line = re.sub(r"[\x00-\x1f\x7f`]+", " ", str(text or ""))
    line = mask_text(re.sub(r"\s+", " ", line).strip())[:limit].strip()
    return None if _DONT_KNOW.match(line) else line


_LATITUDE = re.compile(r"(?i)^위도$|(?:^|_)(?:lat|latitude)$")
_LONGITUDE = re.compile(r"(?i)^경도$|(?:^|_)(?:lon|lng|long|longitude)$")


def find_nameless(names: Iterable[str]) -> list[str]:
    """이름만 보고는 무슨 값인지 알 수 없는 열."""
    names = [str(n) for n in names]
    families: dict[str, int] = {}
    for n in names:
        m = _LETTER_NUMBER.match(n)
        if m:
            families[m[1].lower()] = families.get(m[1].lower(), 0) + 1
    out = []
    for n in names:
        axis = n.lower() == "y" and {"x", "z"} <= {x.lower() for x in names}  # 맞힐 값 y 가 아니라 세 방향의 하나
        if n.lower() in _KNOWN_SHORT and not axis:
            continue
        m = _LETTER_NUMBER.match(n)
        placeholder = bool(_GENERIC.match(n)) or bool(m) and families[m[1].lower()] >= 2
        number = bool(re.fullmatch(r"[\d.\-]+", n)) and not _YEAR.match(n)
        if placeholder or number or re.fullmatch(r"[^가-힣]", n):
            out.append(n)
    return out


def find_places(names: Iterable[str]) -> set[str]:
    """있는 곳을 적은 열(x·y, 위도·경도). 다른 열로 맞힐 결과가 아니다.

    열이 몇 개뿐인 표의 y 는 맞힐 값일 때가 많으므로 x 만 뺀다.
    """
    names = [str(n) for n in names]
    low = {n.lower(): n for n in names}
    out = {low["x"], *([low["y"]] if len(names) >= 6 else [])} if {"x", "y"} <= set(low) else set()
    lat, lon = ([n for n in names if p.search(n)] for p in (_LATITUDE, _LONGITUDE))
    return out | ({*lat, *lon} if lat and lon else set())


def find_silent(columns: Iterable[dict[str, Any]]) -> list[str]:
    """이름도 값도 뜻을 말해 주지 않는 열 — '열7' 에 숫자만 들었다. 뜻을 물으면 지어낼 수밖에 없다."""
    facts = {c["name"]: c for c in columns}

    def is_speaking_name(c: dict[str, Any]) -> bool:
        words = [v for v, _ in c.get("top") or [] if re.search(r"[가-힣]{2}|[A-Za-z]{3}", str(v))]
        return c["kind"] == "date" or bool(c.get("pii")) or c["kind"] in ("category", "text") and len(words) >= 2

    return [n for n in find_nameless(facts) if not is_speaking_name(facts[n])]


def group_alike(names: list[str], facts: dict[str, dict[str, Any]]) -> list[list[str]]:
    """이름이 번호만 다르고 값의 종류도 같은 열(sensor_1 … sensor_28, Q1_1 … Q9_5)은 한 묶음으로 본다."""
    nameless = set(find_nameless(names))
    families: dict[tuple[str, str], list[str]] = {}
    for c in names:
        plain = re.sub(r"\d+", "#", c.lower())
        families.setdefault((plain, facts[c]["kind"]) if "#" in plain else (f"\0{c}", ""), []).append(c)
    out: list[list[str]] = []
    for members in families.values():
        enough = NAMELESS_FAMILY if members[0] in nameless else FAMILY
        out += [members] if len(members) >= enough else [[c] for c in members]
    at = {c: i for i, c in enumerate(names)}
    return sorted(out, key=lambda item: at[item[0]])


def get_family_name(item: list[str]) -> str:
    """묶음을 부르는 말."""
    return f"'{item[0]}'" if len(item) == 1 else f"'{item[0]}' … '{item[-1]}' ({len(item)}개가 번호만 다름)"


def is_meaningless_name(name: str) -> bool:
    """이 이름 하나만 놓고 보아도 뜻이 없는지. 하나뿐인 x7 도 뜻이 없다(``find_nameless`` 는 여럿일 때만 묻는다)."""
    return name in find_nameless([name, name])
