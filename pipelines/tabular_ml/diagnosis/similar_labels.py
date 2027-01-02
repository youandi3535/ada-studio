"""한 열 안에서 같은 것을 다르게 적은 듯한 이름의 짝 — '서울'과 '서울시', 한 글자만 틀린 이름.

낱말 목록이 아니라 글자의 모양과 줄 수만 본다. 정말 같은 것인지는 값만으로 알 수 없어 사람에게 묻는다.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import pandas as pd

MOST_KINDS = 300  # 한 글자만 다른 이름은 종류가 이보다 많으면 우연히도 생겨 견주지 않는다
_RARE = 0.01  # 오타는 드물다 — 맞게 적은 이름의 이만큼보다 적어야 한다
_TAIL = 4  # 뒤에 덧붙은 말의 길이('시'·'특별시'·'(주)')
_TIMES = 20


def find_similar_labels(s: pd.Series, limit: int | None = 6) -> list[dict[str, object]]:
    """[{"a": 많이 나온 이름, "b": 덜 나온 이름, "rows": [줄 수, 줄 수]}]. 많이 겹치는 것부터. limit=None 이면 모두."""
    counts = s.dropna().astype(str).str.strip().value_counts()
    words = [
        (w, int(n), _split_korean_letters(w)) for w, n in counts.items() if not re.search(r"\d", w) and len(w) >= 2
    ]
    rows = {w: n for w, n, _ in words}
    pairs = {
        (short, w)
        for w in rows
        for k in range(1, _TAIL + 1)
        if (short := w[:-k].rstrip()) in rows and _is_longer_form(short, w)
    }
    if len(counts) <= MOST_KINDS:
        for i, (a, na, la) in enumerate(words):
            for b, nb, lb in words[i + 1 :]:
                if nb <= max(3, _RARE * na) and na >= _TIMES * nb and _is_one_letter_off(la, lb):
                    pairs.add((a, b))
    looks = _look_alike([str(w) for w in counts.index])
    rows |= {w: int(counts[w]) for pair in looks for w in pair}
    apart = [(a, b) for a, b in pairs if re.match(rf"{re.escape(a)}\s", b)]
    if any(n > 1 for n in Counter(a for a, _ in apart).values()):
        pairs -= set(apart)  # '서울 강남구 · 서울 은평구'는 '서울'을 다르게 적은 것이 아니라 그 안에 든 곳이다
    found = []
    for pair in sorted(pairs | looks):
        a, b = sorted(pair, key=lambda w: -rows[w])
        found.append({"a": a, "b": b, "rows": [rows[a], rows[b]], **({"look": True} if pair in looks else {})})
    found.sort(key=lambda x: -x["rows"][1])
    return found[:limit]


# 눈으로는 같아 보이는 다른 나라 글자(키릴 · 그리스 문자)
_TWINS = str.maketrans("АВЕЗКМНОРСТУХаеорсухΑΒΕΖΗΙΚΜΝΟΡΤΥΧο", "ABE3KMHOPCTYXaeopcyxABEZHIKMNOPTYXo")


def _look_alike(words: list[str]) -> set[tuple[str, str]]:
    """숫자 자리에 닮은 글자를 친 번호('K1O' 와 'K10'). 닮은 글자를 숫자로 바꿨을 때만 같아지는 짝이다."""
    same: dict[str, list[str]] = {}
    for w in words:
        plain = w.translate(_TWINS)
        if re.search(r"\d", w):
            plain = re.sub("[Il]", "1", re.sub("[Oo]", "0", plain))
        same.setdefault(plain, []).append(w)
    return {(ws[0], other) for ws in same.values() for other in ws[1:]}


def _split_korean_letters(word: str) -> str:
    """한글은 자모로 풀어 '내과'와 '내곽'이 한 글자 차이임을 본다."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFKC", word).casefold())


def _is_longer_form(a: str, b: str) -> bool:
    """뒤에 짧은 말을 덧붙인 것인지. 영문은 낱말이 이어지는 것(man·manager)과 헷갈려 보지 않는다."""
    short, long = a, b
    tail = long[len(short) :]
    return 0 < len(tail) <= _TAIL + 1 and bool(re.fullmatch(r"[가-힣()\s.]+", tail))


def _is_one_letter_off(a: str, b: str) -> bool:
    """한 글자를 바꾸거나 빼거나 더하거나, 이웃한 둘을 뒤바꾼 것. 짧은 이름(남·여, 상·하)은 보지 않는다."""
    if min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > 1:
        return False
    alone = r"(?<![a-z])[a-z](?![a-z])"  # A형·B형, 모델 X·Y — 홀로 선 영문자는 종류를 가르는 부호다
    if re.findall(alone, a) != re.findall(alone, b):
        return False
    k = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    if len(a) == len(b):
        return a[k + 1 :] == b[k + 1 :] or (a[k : k + 2] == b[k : k + 2][::-1] and a[k + 2 :] == b[k + 2 :])
    short, long = sorted((a, b), key=len)
    return long[k + 1 :] == short[k:]
