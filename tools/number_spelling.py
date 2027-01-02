"""숫자를 적는 여러 방식을 ``-1234.5`` 한 가지 모양으로 바꾼다.

뜻이 하나뿐인 모양만 바꾼다. 두 가지로 읽히는 것(``1.234``)은 ``points_are_thousands`` 가 가리고,
가릴 수 없으면 사람이나 AI 가 정하게 남긴다.
"""

from __future__ import annotations

import re
from statistics import median

_WIDE = {ord("０") + i: ord("0") + i for i in range(10)} | {
    ord("．"): ".", ord("，"): ",", ord("－"): "-", ord("＋"): "+", ord("％"): "%", ord("−"): "-",
}  # fmt: skip
_WIDE_DIGIT = re.compile("[０-９−]")
MONEY = "[₩$€¥£₹₽₫฿₺₪₦₱₴]"
_MONEY = MONEY
_SIGN_FIRST = re.compile(rf"([-+])\s*({_MONEY})\s*(?=\d)")  # -$1,234
_IN_PARENS = re.compile(rf"\(\s*({_MONEY})\s*(\d[\d,]*(?:\.\d+)?)\s*\)\Z")  # ($1,234.50)
_SIGN_LAST = re.compile(r"(\d[\d,]*(?:\.\d+)?)-\Z")  # 1,234-
_QUOTE_GROUPS = re.compile(r"[-+]?\d{1,3}(?:['’]\d{3})+(?:\.\d+)?\Z")  # 1'234'567
_SPACE_GROUPS = re.compile(r"[-+]?\d{1,3}(?:[\u00a0\u202f]\d{3})+(?:[.,]\d+)?\Z")  # 줄바꿈 없는 빈칸으로 나눈 1 234
_INDIAN = re.compile(r"[-+]?\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?\Z")  # 12,34,567
_SHORTENED = re.compile(rf"([-+]?)({_MONEY}?)(\d[\d,]*(?:\.\d+)?)\s?([KkMB])\Z")  # 1.2K
_TIMES = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}
_EURO_AMOUNT = re.compile(r"[-+]?\d{1,3}(?:\.\d{3})+,\d+\Z")  # 1.234,56
_EURO_PART = re.compile(r"[-+]?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?\Z")
_POINT_GROUPS = re.compile(r"[-+]?[1-9]\d{0,2}(?:\.\d{3})+\Z")
_SMALL_WHOLE = re.compile(r"[-+]?\d{1,3}\Z")
_LIMIT_FIRST = re.compile(r"[<>≤≥＜＞]\s*=?\s*([-+]?\d[\d,]*(?:\.\d+)?)\Z")  # <0.1, >= 40
_LIMIT_LAST = re.compile(r"([-+]?\d[\d,]*(?:\.\d+)?)\s*(?:\+|이상|이하|초과|미만)\Z")  # 10+, 5 이상


_TENS = "열|스물|스무|서른|마흔|쉰|예순|일흔|여든|아흔"
_ONES = "하나|한|둘|두|셋|세|석|넷|네|넉|다섯|여섯|일곱|여덟|아홉"
_COUNTS = "마리|개|명|번|회|대|권|장|병|통|상자|자루|그루|송이|켤레|시간|분|일|달|살|건|곳|팀|채|척|잔|판|줄|포기"
_IN_WORDS = re.compile(
    rf"(?:(?:{_TENS})\s?(?:{_ONES})?|(?:{_ONES}))\s?(?:{_COUNTS})?"
    rf"|[일이삼사오육칠팔구십백천만]{{1,8}}\s?(?:{_COUNTS})"
    r"|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen"
    r"|(?:twenty|thirty|forty|fifty)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?)",
    re.IGNORECASE,
)


def says_a_number(text: str) -> bool:
    """수를 말로 적었는지 — '다섯 마리', '열두 개', 'seven'."""
    return bool(_IN_WORDS.fullmatch(text.strip()))


def limit_in(text: str) -> str | None:
    """잴 수 있는 끝만 적은 값(``<0.1``·``10+``·``5 이상``)의 그 숫자. 아니면 None."""
    m = _LIMIT_FIRST.match(text) or _LIMIT_LAST.match(text)
    return m.group(1).replace(",", "") if m else None


def plus_is_a_grade(texts: list[str]) -> bool:
    """``1``·``1+``·``2`` 처럼 맨숫자와 더하기를 붙인 것이 함께 있는 등급인지. '10 이상'이라는 뜻의 10+ 가 아니다."""
    return len(texts) <= 12 and any(t[:-1] in texts for t in texts if re.fullmatch(r"\d+\+", t))


def plain_spelling(text: str) -> str:
    """뜻이 하나뿐인 다른 표기를 흔한 표기로. 해당하지 않으면 그대로 돌려준다."""
    if _WIDE_DIGIT.search(text):
        text = text.translate(_WIDE)
    m = _IN_PARENS.match(text)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    text = _SIGN_FIRST.sub(r"\2\1", text, count=1) if text[:1] in "-+" else text
    if _QUOTE_GROUPS.match(text):
        return re.sub("['’]", "", text)
    if _SPACE_GROUPS.match(text):
        return re.sub("[\u00a0\u202f]", "", text).replace(",", ".")
    return text.replace(",", "") if _INDIAN.match(text) else text


def signs_first(texts: list[str]) -> list[str] | None:
    """``100``·``101-`` 처럼 빼기를 뒤에 적은 열이면 앞으로 옮긴 것. 모두 뒤에 붙었으면 번호일 수 있어 두지 않는다."""
    last = [bool(_SIGN_LAST.match(t)) for t in texts]
    if not any(last) or all(last):
        return None
    return [f"-{t[:-1]}" if at_end else t for t, at_end in zip(texts, last, strict=True)]


_TRIANGLE = re.compile(r"([△▲])\s*(?=\(?\d)")


def triangles_first(texts: list[str]) -> list[str] | None:
    """관공서·재무 표의 ``△1,234`` 는 빼기다. 오르내림을 ▲·▼ 로 적은 열은 방향이 달라 바꾸지 않는다."""
    if not any(_TRIANGLE.match(t) for t in texts) or any("▼" in t or "▽" in t for t in texts):
        return None
    return [_TRIANGLE.sub("-", t, count=1) for t in texts]


_ONE_MARK = re.compile(r"([-+]?\d[\d,]*(?:\.\d+)?)\s*([kKmM]|백만|천|만|억)\Z")
_ONE_TIMES = {"k": 1e3, "m": 1e6, "천": 1e3, "만": 1e4, "백만": 1e6, "억": 1e8}


def _some_shortened(texts: list[str]) -> list[str] | None:
    """227400 과 142k 를 한 열에 섞어 적었다. 줄여 적은 쪽을 늘렸을 때만 나머지와 크기가 같아지면 늘린다."""
    found = [_ONE_MARK.match(t) for t in texts]
    marks = {m.group(2).lower() for m in found if m}
    plain = [t.replace(",", "") for t, m in zip(texts, found, strict=True) if not m]
    if len(marks) != 1 or len(plain) < 5 or sum(m is not None for m in found) < 5:
        return None
    if not all(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", t) for t in plain):
        return None
    times = _ONE_TIMES[marks.pop()]
    usual = median(abs(float(t)) for t in plain)
    short = median(abs(float(m.group(1).replace(",", ""))) for m in found if m)
    if not usual or not short or not 1 / 3 <= short * times / usual <= 3:
        return None
    return [f"{float(m.group(1).replace(',', '')) * times:.10g}" if m else t for t, m in zip(texts, found, strict=True)]


def write_out_short_numbers(texts: list[str]) -> list[str] | None:
    """``1.2K``·``3.4M`` 처럼 줄여 적은 열을 원래 크기로. 크기나 제품 번호(5K, 3M)와 헷갈리면 None."""
    if some := _some_shortened(texts):
        return some
    found = [_SHORTENED.match(t) for t in texts]
    marks = {m.group(4).lower() for m in found if m}
    if not marks or not (len(marks) > 1 or any(m and "." in m.group(3) for m in found)):
        return None
    if marks == {"m"}:  # 1.2M 는 미터일 수도 있다 — 크기가 모두 같은 단위라 그대로 두어도 견줄 수 있다
        return None
    out = []
    for t, m in zip(texts, found, strict=True):
        out.append(f"{m.group(1)}{float(m.group(3).replace(',', '')) * _TIMES[m.group(4).lower()]:.10g}" if m else t)
    return out


def european_amounts(texts: list[str]) -> list[str] | None:
    """``1.234,56`` 이 있는 열 — 점은 천 단위, 쉼표는 소수점이다."""
    if not any(_EURO_AMOUNT.match(t) for t in texts):
        return None
    fits = [bool(_EURO_PART.match(t)) for t in texts]
    if sum(fits) < 0.95 * len(texts):
        return None
    return [t.replace(".", "").replace(",", ".") if ok else t for t, ok in zip(texts, fits, strict=True)]


def points_are_thousands(texts: list[str], *, european: bool) -> str | None:
    """``1.234`` 의 점이 천 단위 표시인지. yes | maybe_all | maybe_some | None(소수점이거나 점이 없다).

    maybe_all: 모든 값에 점이 있다. maybe_some: ``574`` 처럼 점 없는 값도 있다.
    european: 칸을 ``;`` 로 나눈 파일 — 쉼표를 소수점으로 쓰는 나라의 자료일 때가 많다.
    """
    dotted = {t for t in texts if "." in t}
    if len(dotted) < 5 or not all(_POINT_GROUPS.match(t) for t in dotted):
        return None
    if any(t.count(".") > 1 for t in dotted):
        return "yes"
    whole = {t for t in texts if t and "." not in t}
    if not whole:
        return "maybe_all" if european else None  # 1.037 처럼 세 자리까지 잰 값이 훨씬 흔하다
    if not all(_SMALL_WHOLE.match(t) for t in whole):
        return None
    # 1.230 이라 적으면서 574.000 이 아니라 574 라고 적었다 — 자릿수를 맞춘 소수도, 0 을 지운 소수도 아니다
    return "yes" if any(t.endswith("0") for t in dotted) else "maybe_some"
