"""열 이름에 적힌 때 — 맞힐 열과 같은 때나 그 뒤의 값인지, 앞선 값인지 이름으로 가린다.

넓은 표는 같은 값을 때마다 한 열씩 적는다(카드매출_202401 … 카드매출_202412, 익년매출).
맞힐 열이 '익년' 이면 '익년' 이 붙은 다른 열은 결과와 같은 때의 값이고, 그 전 해의 월 열은 앞선 값이다.
'익년' 이 몇 년인지는 이름만으로는 모른다 — 표에 해가 여럿이면 가장 최근 해는 익년일 수도 있어 말하지 않는다.
이름에 때가 없으면 아무것도 말하지 않는다(None). 그때는 지금처럼 AI 와 계산이 판단한다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from pipelines.tabular_ml.diagnosis.analysis_type_checks import split_time_from_name

_EDGE_L = r"(?:^|(?<=[_\s\-.()\[\]/])|(?<=[가-힣])(?=[A-Za-z])|(?<=[A-Za-z0-9])(?=[가-힣]))"
_EDGE_R = r"(?:$|(?=[_\s\-.()\[\]/0-9])|(?<=[A-Za-z])(?=[가-힣])|(?<=[가-힣])(?=[A-Za-z]))"
# 한글은 뒤에 붙여 써도 그 말이다(익년매출). 다만 앞에 한글이 붙으면 다른 낱말의 일부다(자동차년식 · 국내년도).
# 영어는 낱말 경계에서 year·month 와 붙은 꼴만 읽는다(last_name 은 아니다)
_KO = r"(?<![가-힣])"
_RELATIVE = {
    "next_year": re.compile(
        rf"{_KO}(?:익년|차년|내년|이듬해|다음\s?해)|(?i:{_EDGE_L}(?:next|following)[_\s-]?(?:year|yr){_EDGE_R})"
    ),
    "next_month": re.compile(
        rf"{_KO}(?:익월|차월|다음\s?달)|(?i:{_EDGE_L}(?:next|following)[_\s-]?(?:month|mon){_EDGE_R})"
    ),
    "last": re.compile(
        rf"{_KO}(?:전년|작년|전월|지난\s?해|지난\s?달)|(?i:{_EDGE_L}(?:prev(?:ious)?|last|prior)[_\s-]?(?:year|yr|month|mon){_EDGE_R})"
    ),
}
_YEAR_KINDS = (0, 1, 2, 3)  # split_time_from_name 의 시각 종류 가운데 해가 든 것(연월일, 연월, 연분기, 연)


@dataclass(frozen=True)
class Period:
    kind: str  # absolute | next_year | next_month | last
    start: int = 0  # 절대 때: 달로 센 시작과 끝(2024년 1월 = 2024*12)
    end: int = 0


def read_period(name: str) -> Period | None:
    """이름에서 읽은 때. 상대 때와 절대 때가 섞였거나 상대 때가 둘이면 None."""
    text = str(name)
    relative = [kind for kind, pattern in _RELATIVE.items() if pattern.search(text)]
    found = split_time_from_name(text)
    absolute = None
    if found and found[1] in _YEAR_KINDS:
        kind, order = found[1], found[2]
        year = order[0]
        if kind in (0, 1):
            month = year * 12 + order[1] - 1
            absolute = (month, month)
        elif kind == 2:
            first = year * 12 + (order[1] - 1) * 3
            absolute = (first, first + 2)
        else:
            absolute = (year * 12, year * 12 + 11)
    if len(relative) + bool(absolute) != 1:
        return None
    return Period("absolute", *absolute) if absolute else Period(relative[0])


def compare_with_target_period(column: str, target: str, names: Iterable[str]) -> str | None:
    """이 열이 맞힐 열보다 앞선 때인지. before | same | after | unsure | None.

    unsure: 이름에 때가 있지만 맞힐 열의 '익년' 이 몇 년인지 몰라 가릴 수 없다(가장 최근 해의 열).
    None: 이름으로는 아무것도 모른다.

    names: 표의 모든 열 이름 — '익년' 이 몇 년인지 가늠할 때 쓴다.
    """
    mine, theirs = read_period(column), read_period(target)
    if mine is None or theirs is None:
        return None
    if theirs.kind in ("next_year", "next_month"):
        if mine.kind == theirs.kind:
            return "same"
        if mine.kind == "last":
            return "before"
        if mine.kind != "absolute":
            return None
        years = {p.start // 12 for p in map(read_period, names) if p and p.kind == "absolute"}
        # 해가 여럿이면 가장 최근 해가 '익년' 일 수 있다 — 그보다 앞선 해만 확실히 앞선다
        latest = max(years, default=mine.start // 12)
        return "before" if len(years) <= 1 or mine.end // 12 < latest else "unsure"
    if theirs.kind == "absolute" and mine.kind == "absolute":
        if mine.end < theirs.start:
            return "before"
        return "after" if mine.start > theirs.end else "same"
    return None


def compare_periods(target: str, columns: Iterable[str]) -> dict[str, str]:
    """{열: before | same | after | unsure} — 이름에 때가 있는 열만."""
    names = [str(c) for c in columns]
    out = {}
    for c in names:
        if c != target and (when := compare_with_target_period(c, target, names)):
            out[c] = when
    return out
