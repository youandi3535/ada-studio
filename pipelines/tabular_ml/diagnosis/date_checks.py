"""이상한 날짜 찾기 — 빈 값 대신 적은 날짜, 앞날, 숫자로 적은 날짜, 시작보다 빠른 끝."""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.value_checks import Counted

_DEFAULT_DATES = {
    "1900-01-01", "1899-12-30", "1899-12-31", "1901-01-01", "1970-01-01", "1111-11-11", "1800-01-01", "1753-01-01",
    "2099-12-31", "2100-12-31", "2999-12-31",
}  # fmt: skip
_PLANNED = re.compile(
    r"(?i)예정|예약|만기|만료|종료|마감|까지|다음|due|expir|next|plan|schedul|end|until|valid|deadline"
)
_FIRST = re.compile(
    r"(?i)시작|입원|주문|접수|출발|입사|가입|start|begin|admi|order|pickup|depart|open|from|hire|signup"
)
_THEN = re.compile(
    r"(?i)종료|끝|퇴원|배송|완료|도착|퇴사|해지|end|finish|discharge|deliver|ship|dropoff|arriv|close|until"
)
_TIME_NAME = re.compile(
    r"(?i)timestamp|epoch|unix|(?:^|_)(?:time|ts|date|datetime)(?:$|_)|_at$|time$|date$|시각|일시|일자|날짜"
)
_DATE_NAME = re.compile(r"(?i)일자|날짜|[가-힣]일$|(?:^|_)(?:date|dt)(?:$|_)|date$")


def find_odd_dates(dates: pd.Series, name: str, today: pd.Timestamp) -> dict[str, Any]:
    """{"codes": {'1900-01-01' 처럼 빈 값 대신 적은 날짜: 건수}, "future": 앞날의 건수}."""
    out: dict[str, Any] = {"codes": {}, "future": 0}
    days = dates.dropna().dt.normalize()
    if len(days) < 20:
        return out
    counts = days.value_counts().sort_index()
    for at in (0, -1):
        day, times = counts.index[at], int(counts.iloc[at])
        rest = counts.drop(day)
        if len(rest) < 5:
            continue
        nearest = rest.index[0 if at == 0 else -1]
        gap = abs(day - nearest)
        part = rest.cumsum() / rest.sum()
        width = part.index[part.searchsorted(0.99)] - part.index[part.searchsorted(0.01)]
        text, year = day.strftime("%Y-%m-%d"), pd.Timedelta(days=365)
        known = text in _DEFAULT_DATES and gap >= year
        if known or (gap >= max(width, year) and times >= max(5, 0.005 * len(days))):
            out["codes"][text] = times
    # 1970년생 사이의 1970-01-01 처럼 범위 안에 있어도, 그날만 유난히 많으면 채워 넣은 날짜다
    common = counts.drop(list(pd.to_datetime(list(out["codes"]))))
    for day, times in common.nlargest(2).items():
        others = common[common.index != day]
        new_year = day.month == 1 and day.day == 1
        if new_year and times >= max(5, 0.005 * len(days)) and len(others) >= 20 and times >= 5 * others.max():
            out["codes"][day.strftime("%Y-%m-%d")] = int(times)
    if not _PLANNED.search(name):
        usual = days[~days.dt.strftime("%Y-%m-%d").isin(list(out["codes"]))]
        later = int((usual > today).sum())
        out["future"] = later if later <= 0.2 * len(days) else 0
    return out


def find_number_dates(c: Counted, name: str) -> str | None:
    """숫자로 적은 날짜인지. unix_s(1970년부터 센 초) | unix_ms(밀리초) | excel(1900년부터 센 날수) | None."""
    if len(c.values) < 3:
        return None
    low, high = float(c.values[0]), float(c.values[-1])
    if _TIME_NAME.search(name) and (c.values % 1 == 0).all():
        for unit, size in (("unix_s", 1), ("unix_ms", 1000)):
            if 631_152_000 * size <= low and high <= 4_102_444_800 * size:  # 1990년 ~ 2100년
                return unit
    if _DATE_NAME.search(name) and 18_000 <= low and high <= 60_000:  # 1949년 ~ 2064년
        return "excel"
    return None


def find_reversed_dates(df: pd.DataFrame, dates: list[str]) -> list[tuple[str, str, int]]:
    """[(먼저인 열, 나중인 열, 뒤집힌 행 수)] — 거의 모든 행에서 한쪽이 먼저인데 몇 행만 거꾸로인 짝."""
    out = []
    for a, b in combinations(dates[:12], 2):
        both = df[[a, b]].dropna()
        if len(both) < 50:
            continue
        before, after = int((both[a] < both[b]).sum()), int((both[a] > both[b]).sum())
        for first, then, normal, wrong in ((a, b, before, after), (b, a, after, before)):
            named = bool(_FIRST.search(first) and _THEN.search(then))  # 이름까지 맞으면 많이 뒤집혀도 잘못 적은 것이다
            few = wrong <= (0.3 if named else 0.05) * len(both)  # 같은 날은 어느 쪽도 아니다
            if wrong and few and normal >= max(0.3 * len(both), (2 if named else 14) * wrong):
                out.append((first, then, wrong))
    return out
