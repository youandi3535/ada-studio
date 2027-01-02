"""날짜와 시각으로 적은 값의 꼴, 그리고 때에 따라 덜 정해진 결과를 찾는다."""

from __future__ import annotations

import math
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

MAX_UNIQUES = 5000  # 유일값을 이만큼만 본다(많이 나온 값부터)


_HORIZON = re.compile(
    r"(\d+)\s*(일|주|개월|달|년|시간|분|d|day|days|w|wk|week|weeks|m|mo|month|months|y|yr|year|years|h|hr|hour|hours)"
    r"(?![a-z])",
    re.I,
)


_DAYS_PER = {"일": 1, "d": 1, "day": 1, "days": 1, "주": 7, "w": 7, "wk": 7, "week": 7, "weeks": 7,
             "개월": 30, "달": 30, "m": 30, "mo": 30, "month": 30, "months": 30,
             "년": 365, "y": 365, "yr": 365, "year": 365, "years": 365,
             "시간": 1 / 24, "h": 1 / 24, "hr": 1 / 24, "hour": 1 / 24, "hours": 1 / 24, "분": 1 / 1440}  # fmt: skip


Result = tuple[bool, str] | None


def convert_to_time(s: pd.Series) -> pd.Series:
    """날짜로 읽은 열은 그대로, 글자면 날짜로 읽어 본다(못 읽는 값은 빈 값)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce", format="mixed")


def count_unique_texts(s: pd.Series) -> pd.Series:
    """많이 나온 값부터 유일값과 그 횟수(글자). 빈 값은 뺀다."""
    counts = s.dropna().astype(str).str.strip()
    counts = counts[counts != ""].value_counts()
    return counts.head(MAX_UNIQUES)


def read_horizon_days(name: str) -> float | None:
    """맞힐 값 이름에 적힌 지켜보는 기간(예: '30일 내 재구매' → 30). 없으면 None."""
    m = _HORIZON.search(str(name))
    return float(m.group(1)) * _DAYS_PER[m.group(2).lower()] if m else None


_YES = {"y", "yes", "예", "네", "true", "t", "o", "1", "있음", "유", "발생"}


_TAILS = (0.025, 0.05, 0.1, 0.2)  # 이름에 기간이 없으면 전체 기간의 끝 2.5~20% 를 차례로 본다


_FEWEST_BEFORE, _FEWEST_EVENTS = 50, 8  # 앞 구간의 행, 끝 구간에서 나왔어야 할 사건 — 이보다 적으면 줄었는지 알 수 없다


_FALLS, _FALLS_NAMED = 0.6, 0.8  # 앞의 이 배율 아래로 줄어야 한다(이름에 기간이 적혀 있으면 조금만 줄어도 본다)


_HINT, _HINT_CHANCE = 0.9, 0.05  # 걸 만큼은 아니어도 이만큼 줄어든 기색이 있으면 '문제없음'이라고 하지 않는다


_CHANCE = 0.01  # 우연일 확률의 상한(본 구간 수로 나눠 쓴다)


_WORTH_ASKING = 0.01  # 기간이 덜 지난 행이 이보다 적으면 결과를 바꾸지 못해 묻지 않는다


def _find_event_value(y: pd.Series) -> tuple[Any, bool]:
    """두 값 가운데 '일어남'을 뜻하는 값과, 그것이 분명한지. 낱말 → 드문 쪽 → 분명하지 않음(많은 쪽)."""
    count = y.value_counts()
    for v in count.index:
        if re.sub(r"\.0$", "", str(v).strip().casefold()) in _YES:
            return v, True
    return count.index[-1], bool(count.iloc[-1] <= 0.4 * len(y))


def _measure_fall(tail: np.ndarray, before: np.ndarray, counted: bool) -> tuple[float, float, float]:
    """(끝 구간, 앞 구간, 우연히 이만큼 줄었을 확률) — 줄어든 쪽 한 방향만 본다."""
    a, b = float(tail.mean()), float(before.mean())
    if not counted:
        return a, b, float(mannwhitneyu(tail, before, alternative="less").pvalue)
    p = (tail.sum() + before.sum()) / (len(tail) + len(before))
    spread = math.sqrt(max(p * (1 - p), 1e-12) * (1 / len(tail) + 1 / len(before)))
    return a, b, 0.5 * math.erfc((b - a) / spread / math.sqrt(2))


def _is_held_up(tail: np.ndarray, before: np.ndarray, counted: bool) -> bool:
    """끝 구간이 앞의 ``_FALLS`` 배보다 분명히 높은가 — 그래야 '줄지 않았다'고 말할 수 있다(적은 자료로 닫지 않는다)."""
    floor = _FALLS * float(before.mean())
    spread = math.sqrt(floor * (1 - floor)) if counted else float(tail.std())
    return (float(tail.mean()) - floor) * math.sqrt(len(tail)) > 1.645 * spread


def find_unsettled_rows(y: pd.Series, when: pd.Series, horizon: float | None = None) -> dict[str, Any]:
    """자료를 뽑을 때 결과가 아직 정해지지 않은 최근 행이 있나 — 끝 구간의 결과가 바로 앞보다 뚜렷이 줄었나.

    {"state", "why"} 와, 찾았으면 {"after", "rows", "days", "before", "tail", "p"}.
    state: issue(줄었고 계절로 설명되지 않음) | candidate(줄었지만 계절·우연한 변화와 가릴 수 없음)
           | unknown(가릴 만큼 자료가 없거나, 조금 줄어든 기색만 있음) | ok(견줄 만큼 있고 줄지 않음)
    이름에 적힌 기간(horizon, 일)이 있다는 것만으로 걸지 않는다 — 기간이 다 지난 뒤에 뽑은 자료일 수 있다.
    """
    dated = not pd.api.types.is_numeric_dtype(when)
    if dated:
        t = convert_to_time(when)
        age = (t.max() - t).dt.total_seconds() / 86400
    else:  # 일차·회차 — 며칠인지 알 수 없어 달력(이름 속 기간·한 해 전)과 견주지 않는다
        t, horizon = when, None
        age = (when.max() - when).astype(float)
    keep = age.notna()
    t, age, y = t[keep], age[keep].to_numpy(), y[keep]
    if len(y) < 50:
        return {"state": "unknown", "why": "날짜가 적힌 행이 적어, 결과가 덜 정해진 행이 있는지 가릴 수 없습니다."}

    def format_start_date(days: float) -> str:
        return (t.max() - pd.Timedelta(days=days)).strftime("%Y-%m-%d") if dated else f"{t.max() - days:g}"

    blank = y.isna().to_numpy()
    edge = np.quantile(age, 0.1)
    last = age <= edge
    if blank.sum() >= 5 and blank[last].mean() >= max(3 * blank.mean(), 0.2) and blank[last].sum() >= 0.5 * blank.sum():
        return {
            "state": "issue",
            "after": format_start_date(edge),
            "days": round(float(edge), 1),
            "rows": int(blank[last].sum()),
            "why": f"맞힐 값이 빈 행이 가장 최근 날짜 쪽에 몰려 있습니다({blank[last].mean():.0%}). "
            "아직 결과가 나오지 않은 행일 수 있습니다.",
        }
    age, y = age[~blank], y[~blank]
    kinds, sure = y.nunique(), True
    if kinds < 2:
        return {"state": "unknown", "why": "맞힐 값이 한 가지뿐이라 끝 구간과 견줄 수 없습니다."}
    counted = kinds == 2
    if counted:
        event, sure = _find_event_value(y)
        v, what = (y == event).to_numpy(float), f"맞힐 값 '{event}' 의 비율"
    elif pd.api.types.is_numeric_dtype(y) and float(y.min()) >= 0:
        v, what = y.to_numpy(float), "맞힐 값의 평균"
    else:
        what = "맞힐 값에 음수가 있어" if pd.api.types.is_numeric_dtype(y) else "맞힐 값의 종류가 여럿이라"
        return {"state": "unknown", "why": f"{what}, 최근 행의 결과가 덜 정해졌는지 계산으로 가릴 수 없습니다."}

    hits, settled_named, seen, hints = _compare_recent_rows(age, horizon, v, dated, counted, sure)
    shown = "{:.1%}" if counted else "{:,.3g}"
    if hits:
        best = max(hits, key=lambda h: (h["state"] == "issue", h["days"]))
        why = (
            f"{format_start_date(best['days'])} 뒤의 {best['rows']:,}행에서 {what}이 뚜렷이 낮습니다(앞 "
            f"{shown.format(best['before'])} → {shown.format(best['tail'])}). 자료를 뽑을 때 아직 결과가 정해지지 않은 "
            "행일 수 있습니다(관찰 기간 미달)."
        )
        if best["state"] == "candidate":
            why += " 계절이나 다른 변화 때문일 수도 있어 계산만으로는 가리지 못했습니다."
        return {
            "state": best["state"],
            "why": why,
            "after": format_start_date(best["days"]),
            "days": round(best["days"], 1),
            "rows": best["rows"],
            "before": float(f"{best['before']:.4g}"),
            "tail": float(f"{best['tail']:.4g}"),
            "p": float(f"{best['p']:.2g}"),
        }
    if horizon and not settled_named:
        rows = int((age < horizon).sum())
        why = (
            f"맞힐 값의 기간({horizon:g}일)이 지나지 않았을 수 있는 마지막 {rows:,}행({rows / len(y):.1%})은 "
            "자료가 적거나 차이가 뚜렷하지 않아, 결과가 확정됐는지(관찰 기간 미달인지) 가리지 못했습니다."
            if rows
            else f"맞힐 값의 기간({horizon:g}일) 안에 있는 최근 행은 맞힐 값이 모두 비어 있습니다."
        )
        return {"state": "unknown", "why": why, "after": format_start_date(horizon), "days": horizon, "rows": rows,
                "ask": rows >= _WORTH_ASKING * len(y)}  # fmt: skip
    if not seen:
        return {"state": "unknown", "why": "자료가 적어, 최근 행의 결과가 덜 정해졌는지 가릴 수 없습니다."}
    if hints:
        days, a, b = hints[-1]
        return {
            "state": "unknown",
            "why": f"{format_start_date(days)} 뒤의 행에서 {what}이 조금 낮습니다(앞 {shown.format(b)} → "
            f"{shown.format(a)}). 결과가 덜 정해진 것인지 우연·다른 변화인지 가리지 못했습니다.",
        }
    unit = "일" if dated else ""
    return {"state": "ok", "why": f"끝 구간(가장 짧게는 마지막 {min(seen):.0f}{unit})의 결과가 앞보다 뚜렷이 줄지 "
            "않았습니다. 이보다 짧거나 적게 줄어든 것은 알 수 없습니다."}  # fmt: skip


def _compare_recent_rows(
    age: Any, horizon: float | None, v: Any, dated: bool, counted: Any, sure: Any
) -> tuple[Any, Any, dict[Any, Any], Any]:
    """끝 구간을 여러 길이로 잘라 바로 앞과 견준다. 줄어든 구간, 기간이 다 지났는지, 본 구간, 조금 낮은 구간을 준다."""
    span = float(age.max())
    named = [horizon / k for k in (1, 2, 4)] if horizon and horizon < 0.9 * span else []
    looks = [(w, float(horizon or 0)) for w in named] + [(span * f, span * f) for f in _TAILS]
    hits, settled_named, seen, hints = [], False, [], []
    for days, begin in looks:
        tail = v[age < days]
        before = v[(age >= begin) & (age < (max(5 * begin, begin + 180) if dated else 5 * begin))]
        enough = len(tail) * before.mean() >= _FEWEST_EVENTS if counted and len(before) else len(tail) >= 20
        if len(before) < _FEWEST_BEFORE or not enough or before.mean() <= 0:
            continue
        by_name = days in named
        seen.append(days)
        if days == horizon:
            settled_named = _is_held_up(tail, before, counted)
        a, b, p = _measure_fall(tail, before, counted)
        rare = p < _CHANCE / (len(named) if by_name else len(_TAILS))
        year = v[(age >= 365) & (age < 365 + days)] if dated else v[:0]
        if a > (_FALLS_NAMED if by_name else _FALLS) * b or not rare:
            # 조금 줄었거나, 많이 줄어 보이지만 자료가 적다 — '문제없음'으로 닫지 않는다(한 해 전에도 그랬으면 계절이다)
            low = (rare and a <= _HINT * b) or (p < _HINT_CHANCE and not _is_held_up(tail, before, counted))
            if low and not (len(year) >= 30 and year.mean() <= _HINT * b):
                hints.append((days, a, b))
            continue
        sort = "issue" if by_name and sure else "candidate"
        if len(year) >= 30 and year.mean() > 0:  # 한 해 전 같은 때도 이만큼 낮았으면 계절이다
            _, was, chance = _measure_fall(tail, year, counted)
            if a <= _FALLS * was and chance < _CHANCE:
                sort = "issue" if sure and (counted or horizon) else "candidate"
            elif was <= 0.8 * b:
                continue
        hits.append({"state": sort, "days": days, "rows": len(tail), "before": b, "tail": a, "p": p})
    return hits, settled_named, seen, hints


NEVER_BEFORE = 0.99  # 행의 때보다 앞선 날이 이보다 드물면 늘 같거나 늦은 날짜로 본다


def find_later_dates(df: pd.DataFrame, time_column: str, dates: list[str]) -> dict[str, str]:
    """행의 때(time_column)보다 거의 늘 늦게 적히는 날짜 열 — 결과가 나온 뒤에 적는 값일 수 있다."""
    if pd.api.types.is_numeric_dtype(df[time_column]):  # 연도·회차는 날짜와 견줄 수 없다
        return {}
    base = convert_to_time(df[time_column])
    out = {}
    for c in dates:
        if c == time_column:
            continue
        other = convert_to_time(df[c])
        both = base.notna() & other.notna()
        if both.sum() < 20:
            continue
        later, never_before = (float(x.mean()) for x in (other[both] > base[both], other[both] >= base[both]))
        # 마지막 방문일처럼 그 줄이 마지막이면 같은 날이다. 앞선 날이 거의 없으면 그 줄보다 나중에 적은 것이다
        same = never_before >= NEVER_BEFORE and later >= 0.5
        if later >= 0.9 or same:
            rest = " 앞선 날은 거의 없습니다." if later < 0.9 else ""
            out[c] = (
                f"'{c}' 는 행의 때('{time_column}')보다 {math.floor(later * 100)}%의 행에서 늦습니다 — "
                f"결과가 나온 뒤에 적는 값일 수 있습니다.{rest}"
            )
    return out


_LONG_HOURS = re.compile(r"(?:1899-12-3\d|1900-0[1-3]-\d\d) \d\d:\d\d(?::\d\d)?\Z")


_CLOCK_ONLY = re.compile(r"\d{1,3}:\d\d(?::\d\d)?\Z")


FULL_DATE = re.compile(r"\d{4}\s*[-/.년]\s*\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|(?:19|20)\d{6}\Z")


def explain_long_hours(s: pd.Series) -> str:
    """'08:00:00' 과 '1900-01-01 06:00:00' 이 섞인 열 — 24시간이 넘는 시간의 길이를 표 프로그램이 날짜로 바꾼 흔적이다.

    엑셀은 하루를 1 로 세고 1 을 1900-01-01 로 보인다. 그래서 1900-01-01 06:00 은 30시간이다. 근거 글을 돌려준다.
    """
    u = count_unique_texts(s)
    turned = [v for v in u.index if _LONG_HOURS.match(v)]
    clock = [v for v in u.index if _CLOCK_ONLY.match(v)]
    total, n = int(u.sum()), int(u[turned].sum())
    if n < 3 or not clock or n + int(u[clock].sum()) < 0.9 * total:
        return ""
    first = pd.Timestamp(turned[0])
    hours = (first - pd.Timestamp("1899-12-31")) / pd.Timedelta(hours=1)
    return (
        f"{n:,}칸({n / total:.1%})이 {', '.join(repr(v) for v in turned[:3])} 처럼 1900년 날짜로 적혀 있고 나머지는 "
        f"{', '.join(repr(v) for v in clock[:3])} 같은 시간입니다. 24시간이 넘는 '시간의 길이'를 표 프로그램이 날짜로 "
        f"바꾼 것으로 보입니다('{turned[0]}' 은 {hours:g}시간)."
    )


_ERAS = {"R": 2018, "令和": 2018, "H": 1988, "平成": 1988, "S": 1925, "昭和": 1925}  # 일본 연호 원년의 앞 해


_THREE_PARTS = re.compile(r"([^\d\s]{0,2})\s?(\d{1,4})\s?[-./年년]\s?(\d{1,2})\s?[-./月월]\s?(\d{1,2})[日일.]?\Z")


def explain_unread_dates(s: pd.Series) -> str:
    """해·달·날로 보이는데 날짜로 읽지 못한 글자 열(일본 연호 R6.4.12). 무엇으로 보이는지를 적은 글, 아니면 빈 글."""
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_numeric_dtype(s):
        return ""
    u = count_unique_texts(s)
    parts = pd.Series(u.index.astype(str)).str.strip().str.extract(_THREE_PARTS)
    known = parts.dropna()
    if len(u) < 20 or len(known) < 0.95 * len(u):
        return ""
    year, month, day = (known[k].astype(int) for k in (1, 2, 3))
    # 선반 번호(3-12-5)나 판 번호가 달과 날의 범위를 이렇게 꼭 채우는 일은 드물다
    if month.max() > 12 or day.max() > 31 or day.nunique() < 15 or month.nunique() < 3 or year.nunique() > 100:
        return ""
    seen = pd.Series(u.index.astype(str)).head(200)
    if convert_to_time(seen).notna().mean() >= 0.5:  # 이은 표에서는 글자인 채로 온다. 읽히는 날짜는 뒤에서 읽는다
        return ""
    marks, example = set(known[0]), str(u.index[0])
    text = f"{example} 처럼 해·달·날로 보이지만 날짜로 읽지 못해, 언제인지와 앞뒤 순서를 알 수 없음"
    if marks <= set(_ERAS):
        first = known.iloc[0]
        text += f". 일본 연호로 보임({first[0]}{first[1]} = {_ERAS[first[0]] + int(first[1])}년)"
    elif marks == {""} and year.between(2400, 2700).all():
        text += f". 불기(태국 달력)로 보임({year.iloc[0]} = {year.iloc[0] - 543}년)"
    elif marks == {""} and year.between(80, 130).all():
        text += f". 대만 연호(민국)로 보임({year.iloc[0]} = {year.iloc[0] + 1911}년)"
    return text
