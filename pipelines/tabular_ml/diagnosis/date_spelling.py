"""날짜를 적는 여러 방식 — 시간대가 붙은 시각, 두 자리 연도(3/1/24), 달을 글자로 적은 날짜(01-Mar-24)."""

from __future__ import annotations

import re

import pandas as pd

# 시각 바로 뒤에 붙은 것만 시간대다 — 13-04-2023 의 '-2023' 은 연도다
_ZONE = re.compile(r"(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s?(Z|UTC|GMT|[+-]\d{2}(?::?\d{2})?)\Z")
_SHORT = re.compile(r"(\d{1,2})([/-])(\d{1,2})\2(\d{2})(\s+\d{1,2}:\d{2}.*)?\Z")
_MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
_LONG = "january|february|march|april|june|july|august|september|october|november|december"
_MONTH = rf"(?:{_LONG}|{_MONTHS})"
_WORDS = re.compile(
    rf"(?i)(?:\d{{1,2}}(?:st|nd|rd|th)?[\s/-]{_MONTH}\.?[\s/,-]+(?:\d{{4}}|\d{{2}})"
    rf"|{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    rf"|{_MONTH}\.?[\s-]\d{{4}})(?:[\s,]+\d{{1,2}}:\d{{2}}.*)?\Z"
)
_WORD_YEAR = re.compile(rf"(?i)({_MONTH}\.?[\s/,-]+)(\d{{2}})(?=\Z|[\s,]+\d{{1,2}}:)")
SAME_PLACE = 60  # 분 — 여름시간과 겨울시간의 차이. 이만큼만 다르면 같은 곳의 시각이다


def remove_time_zone(text: pd.Series) -> tuple[pd.Series, pd.Series | None]:
    """(시간대를 뗀 글, 더할 시간 | None).

    같은 곳에서 적은 시각은 시계에 적힌 그대로 둔다. 표준시로 옮기면 자정에 적은 기록의 날짜가 하루 밀린다.
    여러 곳의 시각이 섞였으면 가장 많이 쓴 시간대의 시각으로 맞춘다 — 그래야 앞뒤를 견줄 수 있다.
    """
    zone = text.str.extract(_ZONE)[1]
    if zone.isna().all():
        return text, None
    bare = text.str.replace(_ZONE, r"\1", regex=True)
    minutes = zone.map(_read_zone_minutes, na_action="ignore").astype(float)
    if minutes.max() - minutes.min() <= SAME_PLACE:
        return bare, None
    shift = float(minutes.mode().iloc[0]) - minutes
    return bare, pd.to_timedelta(shift.fillna(0), unit="min")


def _read_zone_minutes(zone: str) -> int:
    digits = re.sub(r"\D", "", zone)
    return (-1 if zone[0] == "-" else 1) * (int(digits[:2]) * 60 + int(digits[2:] or 0)) if digits else 0


def read_spelled_months(text: pd.Series) -> pd.Series | None:
    """``01-Mar-24``·``Mar 1, 2024`` 를 날짜로. 이런 모양의 열이 아니면 None."""
    if text.head(2000).str.match(_WORDS).mean() < 0.95:
        return None
    full = text.str.replace(_WORD_YEAR, lambda m: f"{m.group(1)}{_expand_two_digit_year(int(m.group(2)))}", regex=True)
    full = full.str.replace(r"(?i)(?<=\d)(?:st|nd|rd|th)\b", "", regex=True).str.replace(
        r"(?i)\bsept\b", "Sep", regex=True
    )
    full = full.str.replace(r"[/-]", " ", regex=True)
    return pd.to_datetime(full, format="mixed", errors="coerce")


def read_short_years(text: pd.Series, order: str | None) -> tuple[pd.Series, str | None] | None:
    """연도를 두 자리로 적은 ``3/1/24`` 를 (날짜, 문제)로. 문제 = ambiguous | mixed. 이런 모양의 열이 아니면 None."""
    if text.head(2000).str.match(_SHORT).mean() < 0.95:
        return None
    parts = text.str.extract(_SHORT)
    a, b, c = (pd.to_numeric(parts[i]) for i in (0, 2, 3))
    clock = parts[4].fillna("")

    def build_dates(year: pd.Series, month: pd.Series, day: pd.Series) -> pd.Series:
        ok = year.notna()
        out = pd.Series("", index=text.index)
        full = year[ok].astype(int).map(_expand_two_digit_year)
        out[ok] = [f"{y}-{int(m):02d}-{int(d):02d}" for y, m, d in zip(full, month[ok], day[ok], strict=True)]
        return pd.to_datetime(out + clock, format="mixed", errors="coerce")

    # 24/03/01 — 해는 몇 가지뿐이고 날은 여러 가지다. 앞 칸이 해로만 읽히거나 훨씬 덜 다양하면 해가 앞이다
    year_first = b.max() <= 12 and c.max() <= 31 and c.min() >= 1 and (a.min() > 12 or a.max() > 31)
    if order not in ("mdy", "dmy") and year_first and (a.max() > 31 or a.nunique() < c.nunique()):
        return build_dates(a, b, c), None
    first, second = bool((a > 12).any()), bool((b > 12).any())
    issue = "mixed" if first and second else "ambiguous" if not first and not second and not order else None
    day_first = order == "dmy" or first
    return build_dates(c, *((b, a) if day_first else (a, b))), issue


def _expand_two_digit_year(year: int) -> int:
    """두 자리 연도. 지금보다 10년 넘게 뒤면 지난 세기로 본다(생일의 45 는 1945)."""
    return 2000 + year if 2000 + year <= pd.Timestamp.now().year + 10 else 1900 + year
