"""날짜의 흐름과, 번호 · 글자 · 시각을 적은 법에서 보이는 어긋남을 찾는다."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import has_decimals, is_date, is_number
from pipelines.tabular_ml.diagnosis.column_names import is_named_like
from pipelines.tabular_ml.diagnosis.time_checks import ENTITY_NAME, PART_NAME, YEAR_NAME

SAMPLE = 4000  # 관계를 찾을 때 보는 줄 수. 찾은 관계는 모든 줄로 다시 센다


HOLDS = 0.80  # 이만큼의 줄에서 맞아야 그런 관계가 있다고 본다


FEW = 12  # 종류를 나눠 보는 열의 가장 많은 종류 수


ENOUGH = 20  # 한 무리로 볼 줄 수


MANY_KINDS = 40  # 이름이 바뀌었는지 보는 열의 가장 많은 종류 수


SEASON = re.compile(r"(?i)계절|시즌|분기|학기|요일|season|quarter|semester|weekday")


SURELY = 15  # 이만큼은 나와야 하는데 한 줄도 없으면 우연이 아니다


def convert_to_dates(s: pd.Series) -> pd.Series:
    """글자로 읽은 날짜 열을 날짜로."""
    return convert_to_one_clock(s)


def convert_to_one_clock(s: pd.Series) -> pd.Series:
    """때. 시간대가 섞여 있어도 견줄 수 있게 한 시계로 맞춘다."""
    return pd.to_datetime(s, errors="coerce", utc=True, format=None if is_date(s) else "mixed").dt.tz_localize(None)


def list_number_columns(df: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    return [c for c in columns if is_number(df[c]) and df[c].nunique() > FEW]


def list_category_columns(df: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    return [c for c in columns if not is_date(df[c]) and 2 <= df[c].nunique() <= FEW]


def find_two_spellings(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """앞자리 0 만 다른 같은 번호('007'과 '7')가 한 열에 섞인 곳."""
    out = []
    for c in columns:
        if is_number(df[c]) or is_date(df[c]):
            continue
        texts = df[c].dropna().astype(str).str.strip()
        counts = texts[texts.str.fullmatch(r"\d+")].value_counts()
        if counts.sum() < HOLDS * max(1, len(texts)):
            continue
        plain = pd.Series(counts.index, index=counts.index).str.replace(r"^0+(?=\d)", "", regex=True)
        twice = plain[plain.duplicated(keep=False)]
        if len(twice) >= 2:
            first = twice[twice == twice.iloc[0]].index.tolist()[:2]
            rows = int(counts[twice.index].sum())
            out.append({"column": c, "pairs": int(twice.nunique()), "rows": rows, "example": first})
    return out


_BROKEN = re.compile("\ufffd|[\u00a1-\u00ff]{2,}|(?:[\u00c0-\u00ff][\u0080-\u00bf])+")


def is_broken(s: pd.Series) -> pd.Series:
    """한글이 적힌 열에서 다른 글자표로 읽혀 깨진 줄."""
    none = pd.Series(False, index=s.index)
    if is_number(s) or is_date(s):
        return none
    words = pd.Series(s.dropna().astype(str).unique(), dtype=object)
    bad = words.str.contains(_BROKEN) & ~words.str.contains("[가-힣]") if len(words) else none
    if not bad.any() or words[~bad].str.contains("[가-힣]").mean() <= 0.5:
        return none
    return s.astype(str).isin(set(words[bad])) & s.notna()


def find_broken_letters(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한글이 적힌 열에 다른 글자표로 읽혀 깨진 글자가 섞인 곳."""
    out = []
    for c in columns:
        if is_number(df[c]) or is_date(df[c]):
            continue
        counts = df[c].dropna().astype(str).value_counts()
        words = pd.Series(counts.index, index=counts.index)
        bad = words.str.contains(_BROKEN) & ~words.str.contains("[가-힣]")
        if bad.any() and words[~bad].str.contains("[가-힣]").mean() > 0.5:
            out.append({"column": c, "rows": int(counts[bad].sum()), "example": str(words[bad].iloc[0])[:20]})
    return out


_CLOCK = re.compile(r"\s*(\d{1,2}):[0-5]\d(?::[0-5]\d)?\s*\Z")


_CLOCK_PARTS = re.compile(r"^\s*(\d{1,2}):([0-5]\d)(?::[0-5]\d)?\s*$")


_NOON = re.compile(r"(?i)오전|오후|\b[ap]\.?m\b\.?")


_AROUND = 120  # 다른 시각이 이 안에 하나도 없으면 홀로 떨어진 시각이다(분)


def find_lone_clock_time(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    """한 시각에만 여럿 몰려 있고 앞뒤 두 시간에는 아무도 없는 시각. 모르는 시각에 저절로 들어간 값일 수 있다."""
    out = []
    for c in columns:
        s = df[c].dropna()
        if len(s) < 100 or is_number(s):
            continue
        if is_date(s):
            minutes = s.dt.hour * 60 + s.dt.minute
        else:
            part = s.astype(str).str.extract(_CLOCK_PARTS).astype(float)
            minutes = (part[0] * 60 + part[1]).dropna()
            if len(minutes) < 0.95 * len(s):
                continue
        count = minutes.value_counts()
        if len(count) < 10:
            continue
        for at, rows in count.head(3).items():
            away = (count.index.to_numpy(float) - at) % 1440
            around = np.minimum(away, 1440 - away)
            if rows >= max(ENOUGH, 0.01 * len(minutes)) and around[around > 0].min() > _AROUND:
                text = f"{int(at) // 60:02d}:{int(at) % 60:02d}"
                out.append({"column": c, "value": text, "rows": int(rows)})
    return out


_JOINT = re.compile(r"\s*[+/&,;·|]\s*")


def find_joined_values(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    """따로도 적히는 값 둘 이상을 한 칸에 이어 적은 줄('B03+B04'). 하나만 적은 줄과 그대로 견줄 수 없다."""
    out = []
    for c in columns:
        s = df[c].dropna()
        if is_number(s) or is_date(s) or not 3 <= s.nunique() <= 5000:
            continue
        count = s.astype(str).str.strip().value_counts()
        alone, joint = set(count.index), []
        for value in count.index:
            parts = _JOINT.split(value)
            if len(set(parts)) >= 2 and len(parts) == len(set(parts)) and all(p in alone for p in parts):
                joint.append(value)
        rows = int(count[joint].sum())
        if rows >= 5 and rows < 0.5 * len(s):
            out.append({"column": c, "rows": rows, "example": joint[0], "parts": _JOINT.split(joint[0])})
    return out


def find_half_day_clock(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    """1시부터 12시까지만 있는 시각. 하루를 다 적었다면 0시나 13시 이후가 한 줄은 있어야 한다."""
    out, told = [], None
    for c in columns:
        s = df[c].dropna()
        if len(s) < 100 or is_number(s):
            continue
        if is_date(s):
            hours = s.dt.hour if ((s.dt.hour != 0) | (s.dt.minute != 0)).mean() >= 0.95 else pd.Series(dtype=float)
        else:
            text = s.astype(str)
            hours = text.str.extract(_CLOCK, expand=False).astype(float)
            hours = hours if hours.notna().mean() >= 0.95 else pd.Series(dtype=float)
        hours = hours.dropna()
        # 9시~12시만 여는 곳처럼 원래 오전뿐인 시각은 앞쪽 시간이 없다. 12시와 1~4시가 함께 있어야 의심한다
        if not len(hours) or hours.min() < 1 or hours.max() != 12 or hours.nunique() < 9 or (hours <= 4).sum() < 20:
            continue
        if told is None:  # 오전·오후를 다른 열에 적은 표
            kinds = [k for k in df.columns if not is_number(df[k]) and not is_date(df[k]) and df[k].nunique() <= FEW]
            told = any(df[k].dropna().astype(str).str.contains(_NOON).mean() >= 0.5 for k in kinds)
        if not told:
            out.append({"column": c, "rows": len(hours)})
    return out


_CODE = re.compile(r"[A-Za-z가-힣]{0,6}[-_ ]?\d{2,}")


def find_shared_number(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    """대상 번호 열에서 한 번호만 유난히 많은 곳 — 회원이 아닌 손님을 모두 'M0000' 으로 적은 것일 수 있다."""
    out = []
    for c in columns:
        if is_date(df[c]) or is_number(df[c]) and not is_named_like(ENTITY_NAME, c):  # 금액의 0 은 번호가 아니다
            continue
        counts = df[c].dropna().value_counts()
        if len(counts) < MANY_KINDS or counts.iloc[0] < max(ENOUGH, 0.01 * len(df), LONE * counts.iloc[1]):
            continue
        texts = pd.Series(counts.index[:200]).map(lambda v: str(v).removesuffix(".0"))
        if texts.str.fullmatch(_CODE).mean() < 0.95 or is_number(df[c]) and counts.index[0] not in _SPARE:
            continue  # 숫자로만 적은 번호는 0·9999 처럼 비워 둘 때 쓰는 번호일 때만 본다
        out.append({"column": c, "value": texts[0], "rows": int(counts.iloc[0]), "next": int(counts.iloc[1])})
    return out


LONE = 8  # 둘째로 많은 번호보다 이만큼 많으면 한 대상으로 보기 어렵다


_SPARE = {0, -1, 1, 9, 99, 999, 9999, 99999, 999999, 9999999, 99999999}


_ADDED = re.compile(r"(.*\d)([-_/. ]?[A-Za-z가-힣]{1,4}|[-_/ ]\d)")


def find_rewritten_numbers(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    """줄마다 다른 번호인데, 앞 번호에 표시만 덧붙인 번호가 따로 있는 열('PB70001' 과 'PB70001/R')."""
    out = []
    for c in columns:
        if is_number(df[c]) or is_date(df[c]):
            continue
        texts = df[c].dropna().astype(str).str.strip()
        if len(texts) < 5 * ENOUGH or texts.nunique() < 0.9 * len(texts):
            continue
        parts = texts.str.extract(f"^{_ADDED.pattern}$")
        added = parts[0].notna()
        again = parts[0].isin(set(texts)) & added
        marks = parts.loc[again, 1].value_counts()
        if again.sum() < 5 or again.sum() < HOLDS * added.sum() or marks.iloc[0] < 0.5 * again.sum() or len(marks) > 5:
            continue
        first = texts[again & (parts[1] == marks.index[0])].iloc[0]
        base = first[: -len(marks.index[0])]
        out.append({"column": c, "rows": int(again.sum()), "mark": list(marks.index[:3]), "example": [base, first]})
    return out


_NUMBERED = re.compile(r"(.*[\dA-Za-z])[-_/. ](\d{1,2})")


def find_split_numbers(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    """줄마다 다른 번호가 '앞 번호-차례' 꼴이고 몇몇만 -1 · -2 로 이어지는 열 — 한 일을 여러 줄로 나눠 적었다."""
    out = []
    for c in columns:
        if is_number(df[c]) or is_date(df[c]):
            continue
        texts = df[c].dropna().astype(str).str.strip()
        if len(texts) < 5 * ENOUGH or texts.nunique() < 0.98 * len(texts):
            continue
        parts = texts.str.extract(f"^{_NUMBERED.pattern}$")
        if parts[0].notna().mean() < 0.98:
            continue
        parts = parts.dropna()
        turn = parts[1].astype(int)
        size, first = turn.groupby(parts[0]).size(), turn.groupby(parts[0]).min()
        several = size[size > 1]
        # 차례는 빠짐없이 센 것이어야 하고, 대부분 혼자여야 '몇몇만 나눠 적은' 것이다(손님의 몇 번째 방문이 아니다)
        whole = (turn.groupby(parts[0]).max() - first + 1 == size).mean()
        if len(several) < 5 or len(several) > 0.4 * len(size) or whole < 0.98 or first.nunique() != 1:
            continue
        name = several.index[0]
        example = list(texts[parts.index[parts[0] == name]].iloc[:2])
        out.append({"column": c, "groups": len(several), "rows": int(several.sum()), "example": example})
    return out


def find_short_last_period(df: pd.DataFrame, columns: list[str], dates: list[str]) -> dict[str, Any] | None:
    """달이나 주마다 적은 표에서 마지막 때의 값만 유독 작은 열 — 그 기간이 다 지나기 전에 뽑은 자료일 수 있다.

    {"date", "last", "columns": [{"column", "last", "before"}], "cut": 그 기간 안에서 끝난 다른 날짜 열 또는 None}
    """
    for date in dates:
        when = convert_to_one_clock(df[date])
        seen = np.sort(when.dropna().unique())
        if not 6 <= len(seen) <= 600 or (when == seen[-1]).sum() < ENOUGH:
            continue
        steps = np.diff(seen) / np.timedelta64(1, "D")
        usual = float(np.median(steps))
        if usual < 6 or (np.abs(steps - usual) > 0.12 * usual).mean() > 0.2:
            continue
        found = []
        for c in columns:
            if not is_number(df[c]) or df[c].nunique() <= FEW or (df[c] < 0).any():
                continue
            mids = df[c].groupby(when).median().reindex(seen).to_numpy(dtype=float)
            if np.isnan(mids).any() or (mids[-4:-1] <= 0).any():
                continue
            ratios = [
                mids[i] / np.median(mids[i - 3 : i]) for i in range(3, len(mids)) if np.median(mids[i - 3 : i]) > 0
            ]
            if ratios[-1] <= SHORT and min(ratios[:-1], default=1) >= STEADY:
                found.append({"column": c, "last": float(mids[-1]), "before": float(np.median(mids[-4:-1]))})
        if found:
            end = pd.Timestamp(seen[-1]) + pd.Timedelta(days=usual)
            cut = None
            for other in dates:
                latest = convert_to_one_clock(df[other]).max()
                if other != date and pd.Timestamp(seen[-1]) <= latest < end - pd.Timedelta(days=1):
                    cut = {"column": other, "day": f"{latest:%Y-%m-%d}"}
            last = pd.Timestamp(seen[-1])
            name = f"{last:%Y-%m}" if usual >= 27 else f"{last:%Y-%m-%d}"
            return {"date": date, "last": name, "rows": int((when == last).sum()), "columns": found, "cut": cut}
    return None


SHORT = 0.65  # 마지막 때의 가운데 값이 바로 앞 세 번의 이만큼도 안 되면


STEADY = 0.75  # 그 전에는 이보다 크게 줄어든 때가 없었을 때만


def find_missing_days(days: pd.Series) -> dict[str, Any] | None:
    """거의 날마다 적은 표에서 한동안 통째로 빠진 기간. 이레마다 쉬는 날은 세지 않는다."""
    d = pd.Series(convert_to_one_clock(days).dropna().dt.normalize().unique()).sort_values()
    if len(d) < 30:
        return None
    gaps = d.diff().dt.days.to_numpy()[1:]
    usual, at = float(np.quantile(gaps, 0.9)), int(gaps.argmax())
    second = float(np.sort(gaps)[-2])  # 겨울마다 뜸한 기록처럼 비슷하게 긴 틈이 또 있으면 그 자료의 버릇이다
    if usual > 7 or gaps[at] < max(14, 5 * usual, 2 * second):
        return None
    start, end = d.iloc[at] + pd.Timedelta(days=1), d.iloc[at + 1] - pd.Timedelta(days=1)
    return {"from": f"{start:%Y-%m-%d}", "to": f"{end:%Y-%m-%d}", "days": int(gaps[at]) - 1}


def find_missing_periods(when: pd.Series) -> dict[str, Any] | None:
    """달·분기·해마다 적은 표에서 통째로 빠진 때. {"names": [빠진 때], "every": 몇 달마다 적었나}."""
    d = convert_to_one_clock(when).dropna()
    if d.empty or d.dt.day.nunique() > 1 and not (d.dt.is_month_end.all()):
        return None
    seen = np.unique(d.dt.year.to_numpy() * 12 + d.dt.month.to_numpy() - 1)
    if len(seen) < 6:
        return None
    steps = np.diff(seen)
    usual = int(np.bincount(steps).argmax())
    if np.mean(steps == usual) < 0.8 or (steps % usual).any():
        return None
    lost = [int(m) for a, b in zip(seen[:-1], seen[1:], strict=True) for m in range(a + usual, b, usual)]
    names = [f"{m // 12}년" if usual % 12 == 0 else f"{m // 12}년 {m % 12 + 1}월" for m in lost]
    return {"names": names, "every": usual} if lost else None


def read_year_and_month(df: pd.DataFrame) -> tuple[list[str], pd.Series] | None:
    """연도와 월을 두 열에 나눠 적었거나 연도만 적은 표의 때."""
    whole = [c for c in df.columns if is_number(df[c]) and not has_decimals(df[c]) and df[c].notna().all()]
    year = next((c for c in whole if is_named_like(YEAR_NAME, c) and df[c].between(1900, 2100).all()), None)
    if year is None:
        return None
    month = next((c for c in whole if is_named_like(PART_NAME[12], c) and df[c].between(1, 12).all()), None)
    parts = {"year": df[year], "month": df[month] if month else 1, "day": 1}
    return [year, *([month] if month else [])], pd.to_datetime(pd.DataFrame(parts))


def find_date_piles(df: pd.DataFrame, dates: list[str]) -> list[dict[str, Any]]:
    """한 날짜에만 유난히 몰린 날짜 열 — 모르는 날짜를 정해 둔 날로 적었을 수 있다."""
    out = []
    for c in dates:
        counts = convert_to_one_clock(df[c]).dt.normalize().value_counts()
        if len(counts) < 30:
            continue
        top, second = int(counts.iloc[0]), int(counts.iloc[1])
        first_day = counts.index[0].day == 1
        if top >= max(10, 0.02 * len(df)) and top >= (3 if first_day else 6) * second:
            out.append({"column": c, "value": f"{counts.index[0]:%Y-%m-%d}", "rows": top, "next": second})
            continue
        # 해는 알고 날은 몰라 해마다 같은 날(1월 1일)로 적은 곳
        yearly = counts.groupby(counts.index.strftime("%m-%d")).sum().sort_values(ascending=False)
        years = counts[counts.index.strftime("%m-%d") == yearly.index[0]].index.year.nunique()
        if years >= 3 and yearly.iloc[0] >= max(10, 0.03 * len(df)) and yearly.iloc[0] >= 5 * yearly.iloc[1]:
            month, day = map(int, yearly.index[0].split("-"))
            one = {"column": c, "value": f"해마다 {month}월 {day}일", "rows": int(yearly.iloc[0])}
            out.append({**one, "next": int(yearly.iloc[1])})
    return out


def find_rising_columns(df: pd.DataFrame, columns: list[str], dates: list[str]) -> list[str]:
    """때의 차례로 놓으면 커지기만 하는 숫자 열 — 그때의 양이 아니라 쌓인 양일 수 있다."""
    if not dates:
        return []
    order = convert_to_one_clock(df[dates[0]])
    out = []
    for c in list_number_columns(df, columns):
        some = pd.DataFrame({"t": order, "v": df[c]}).dropna()
        if len(some) < 50 or some["t"].nunique() < 20 or some["v"].nunique() < 0.3 * len(some):
            continue
        day = some.groupby("t")["v"].agg(["min", "max"])
        steps = day["min"].to_numpy()[1:] - day["max"].to_numpy()[:-1]
        if (steps >= 0).mean() >= 0.98:
            out.append(c)
    return out


def find_cumulative_columns(
    df: pd.DataFrame, columns: list[str], dates: list[str], groups: Iterable[str]
) -> list[dict[str, Any]]:
    """대상(기계·계량기)마다 때의 차례로 놓으면 커지기만 하는 숫자 열과, 중간에 0 가까이로 돌아간 대상."""
    values = (
        [c for c in list_number_columns(df, columns) if df[c].nunique() >= 0.3 * df[c].notna().sum()] if dates else []
    )
    out: list[dict[str, Any]] = []
    for date, g in ((d, g) for d in dates[:3] for g in groups) if values else ():
        order = convert_to_one_clock(df[date])
        size = df[g].value_counts()
        if g in values or len(size) < 2 or size.median() < 5:
            continue
        rows = df.assign(__t=order).dropna(subset=[g, "__t"]).sort_values([g, "__t"], kind="stable")
        for c in values:
            some = rows[[g, c]].dropna()
            last = some.groupby(g, sort=False)[c].shift()
            step = (some[c] - last).dropna()
            if c in {x["column"] for x in out} or len(step) < 50:
                continue
            if (step >= 0).mean() < 0.98 or (step > 0).mean() < 0.5:
                continue
            again = step.index[(step < 0) & (some[c] < 0.1 * last).loc[step.index]]
            out.append({"column": c, "by": g, "date": date, "again": list(dict.fromkeys(some.loc[again, g]))})
    return out


def _find_best_span(high: np.ndarray, day: np.ndarray, days: int) -> tuple[int, int, int]:
    """참이 몰린 이어진 날들 [처음, 끝)과, 그 안은 참·밖은 거짓이라고 볼 때 맞는 줄 수."""
    gain = np.bincount(day, weights=np.where(high, 1, -1), minlength=days)
    run = np.concatenate([[0], np.cumsum(gain)])
    rise = run - np.minimum.accumulate(run)
    end = int(rise.argmax())
    return int(run[: end + 1].argmin()), end, int(rise[end] + (~high).sum())


def find_blank_span(df: pd.DataFrame, column: str, date: str) -> dict[str, Any] | None:
    """빈칸이 어느 날까지(부터)나 어느 기간에만 있는 열. {"from", "to"} — 끝이 없으면 None."""
    some = (
        pd.DataFrame({"t": convert_to_one_clock(df[date]).dt.floor("D"), "b": df[column].isna()})
        .dropna()
        .sort_values("t")
    )
    day, dates = pd.factorize(some["t"])
    holes = some["b"].to_numpy(dtype=bool)
    if min(holes.sum(), (~holes).sum()) < max(ENOUGH, 0.03 * len(holes)) or len(dates) < 4:
        return None
    first, last, right = _find_best_span(holes, day, len(dates))
    inside = (day >= first) & (day < last)
    if right < 0.98 * len(holes) or holes[inside].mean() < 0.95 or holes[~inside].mean() > 0.05:
        return None
    return {"from": dates[first] if first else None, "to": dates[last - 1] if last < len(dates) else None}


def find_level_shifts(df: pd.DataFrame, columns: list[str], date: str) -> list[dict[str, Any]]:
    """어느 날부터(또는 어느 기간만) 값의 크기가 뚝 달라진 숫자 열 — 단위나 점수 기준이 바뀌었을 수 있다.

    [{"column", "from", "to", "before": 그 밖의 가운데 값, "after": 그 기간의 가운데 값, "rows", "edge"}].
    차츰 커진 열은 아니다. 바뀐 날 바로 앞뒤의 줄만 견줘도 두 배 넘게 달라야 한다.
    """
    when, out = convert_to_one_clock(df[date]).dt.floor("D"), []
    for c in columns:
        some = pd.DataFrame({"t": when, "v": df[c]}).dropna().sort_values("t", kind="stable")
        day, dates = pd.factorize(some["t"])
        v = some["v"].to_numpy(dtype=float)
        if len(v) < 5 * ENOUGH or len(dates) < 4 or (v < 0).any() or v.min() == v.max():
            continue
        best: tuple[int, int, int, float] | None = None
        cuts = np.unique(np.quantile(v, np.linspace(0.02, 0.98, 33)))
        tries = [(cut, up) for cut in cuts for up in (True, False)]
        for step in range(2):
            for cut, up in tries:
                first, last, right = _find_best_span((v > cut) == up, day, len(dates))
                if best is None or right > best[2]:
                    best = (first, last, right, cut)
            if step == 0 and best:  # 찾은 기간에 가장 잘 맞는 경계로 한 번 더 본다
                inside = (day >= best[0]) & (day < best[1])
                order = np.argsort(v, kind="stable")
                more = np.cumsum(np.where(inside[order], 1, -1))
                ends = np.append(np.diff(v[order]) > 0, False)
                if not ends.any():
                    break
                near = [int(np.where(ends, more, at).argmax() if at < 0 else np.where(ends, more, at).argmin())
                        for at in (-np.inf, np.inf)]  # fmt: skip
                tries = [(v[order][i], up) for i in near for up in (True, False)]
        first, last, right, _ = best  # type: ignore[misc]
        if min(last - first, len(dates) - (last - first)) < 2:  # 비가 잦던 한 주처럼 하루치뿐이면 바뀐 기준이 아니다
            continue
        inside = (day >= first) & (day < last)
        small = min(inside.sum(), (~inside).sum())
        if right < 0.98 * len(v) or small < max(ENOUGH, 0.03 * len(v)):
            continue
        sides = []
        for edge, step in ((first, 1), (last, -1)):  # 바뀐 날의 바로 앞과 뒤
            if not 0 < edge < len(dates):
                continue
            at, wide = int(np.searchsorted(day, edge)), ENOUGH
            sides.append((v[max(0, at - wide) : at], v[at : at + wide])[::step])
        out_of, within = float(np.median(v[~inside])), float(np.median(v[inside]))
        pairs = [(out_of, within), *((float(np.median(a)), float(np.median(b))) for a, b in sides)]
        if not all(max(a, b) >= 2 * min(a, b) and a != b and (a < b) == (out_of < within) for a, b in pairs):
            continue
        out.append(
            {
                "column": c,
                "from": dates[first] if first else None,
                "to": dates[last - 1] if last < len(dates) else None,
                "before": out_of,
                "after": within,
                "rows": int(inside.sum()),
            }
        )
    return out


UNIT_TIMES = (10, 100, 1000, 60, 3600, 1.609, 2.205, 2.54, 3.785, 30.48, 1024)


def explain_level_shift(v: pd.Series, when: pd.Series, x: dict[str, Any]) -> tuple[str, str]:
    """find_level_shifts 가 찾은 기간이 왜 달라졌는지 값에서 드러나면 (까닭, 근거), 드러나지 않으면 ("", "")."""
    day = when.dt.floor("D")
    here = pd.Series(True, index=v.index)
    if x["from"] is not None:
        here &= day >= x["from"]
    if x["to"] is not None:
        here &= day <= x["to"]
    later = here if x["to"] is None else day > x["to"]  # 어느 쪽이든 마지막 날까지 이어지는 줄
    some, rest = v[later & day.notna()].dropna(), v[~later & day.notna()].dropna()
    if len(some) >= ENOUGH and some.nunique() == 1 and float(some.iloc[0]) == 0 and (rest == 0).mean() < 0.5:
        text = f" 마지막 {len(some):,}줄은 {day[later].min():%Y-%m-%d} 부터 하나도 빠짐없이 0 입니다."
        return "not_yet", text
    low, high = sorted((float(x["before"]), float(x["after"])))
    times = high / low if low > 0 else 0.0
    a, b = v[here & day.notna()].dropna(), v[~here & day.notna()].dropna()
    spread = [(g.quantile(0.75) - g.quantile(0.25)) / g.median() if g.median() else 0.0 for g in (a, b)]
    alike = min(spread) > 0 and max(spread) <= 1.4 * min(spread)  # 단위만 바뀌었으면 퍼진 모양은 같다
    unit = next((u for u in UNIT_TIMES if abs(times / u - 1) <= 0.06), None)
    if unit and alike:
        return "changed", f" 두 쪽의 크기가 약 {unit:g}배 차이이고 퍼진 모양은 같습니다."
    return "", ""


def find_reused_numbers(df: pd.DataFrame, groups: Iterable[str], date: str) -> dict[str, Any] | None:
    """번호마다 늘 같던 내용의 절반 넘게가 어느 날 한꺼번에 바뀐 번호 — 다른 대상이 번호를 물려받았을 수 있다.

    {"by": 번호 열, "found": [{"who", "since", "columns", "was", "now"}]}. 가장 많은 열이 함께 바뀐 번호 열 하나만.
    """
    when = convert_to_one_clock(df[date])
    names = [str(c) for c in df.columns if str(c) != date and not is_date(df[c]) and 2 <= df[c].nunique()]
    names = [c for c in names if df[c].notna().mean() >= 0.9]  # 가끔만 적힌 것은 대상의 성질이 아니라 그날의 일이다
    top: dict[str, Any] | None = None
    for g in groups:
        size = df[g].value_counts()
        if len(size) < 5 or size.median() < 5 or is_number(df[g]) and not is_named_like(ENTITY_NAME, g):
            continue
        rows = df.assign(__t=when).dropna(subset=[g, "__t"]).sort_values([g, "__t"], kind="stable")
        kinds = rows.groupby(g)[[c for c in names if c != g]].nunique()
        fixed = [c for c in kinds if (kinds[c] <= 1).mean() >= 0.8 and (kinds[c] == 2).any()]
        # 거의 모든 번호가 같은 값인 열(처리 없음)은 그 대상이 무엇인지 말해 주지 않는다
        fixed = [c for c in fixed if rows.groupby(g)[c].first().value_counts(normalize=True).max() < 0.8]
        found = []
        several = kinds.index[(kinds[fixed] == 2).sum(axis=1) >= 2] if len(fixed) >= 2 else ()
        for who in several:
            mine = rows[rows[g] == who]
            turns: dict[int, list[str]] = {}
            for c in fixed:
                x = mine[c].dropna()
                moved = np.flatnonzero((x != x.shift()).to_numpy()[1:]) + 1
                if len(moved) == 1:
                    turns.setdefault(int(mine.index.get_loc(x.index[moved[0]])), []).append(c)
            at, together = max(turns.items(), key=lambda t: len(t[1]), default=(0, []))
            if (
                len(together) >= max(2, len(fixed) / 2)
                and 2 <= at <= len(mine) - 2
                and mine["__t"].iloc[at - 1] < mine["__t"].iloc[at]
            ):
                one = {"was": mine[together].iloc[at - 1].tolist(), "now": mine[together].iloc[at].tolist()}
                found.append({"who": who, "since": mine["__t"].iloc[at], "columns": together, **one})
        if found and (top is None or len(fixed) > top["fixed"]):
            top = {"by": g, "found": found, "fixed": len(fixed)}
    return top and {"by": top["by"], "found": top["found"]}


_WEEK = "월화수목금토일"


_PLANNED = re.compile(r"(?i)예보|예측|예상|예정|계획|목표|forecast|predict|planned|expected|scheduled|budget|\bplan")


_EARLIER = re.compile(r"(?i)지난|저번|전월|전년|전주|전일|전날|작년|직전|이전|previous|\bprev|\blast|\blag|yesterday")


# 이 줄보다 앞선 기간이라고 잘라 말하는 이름만. '지난일수' · 'last_call' · '전주지점' 은 아니다
_LAST_PERIOD = re.compile(
    r"(?i)지난\s?(?:주|달|해|번|분기|학기|시즌|\d)|저번|previous|(?:\b|_)prev(?:\b|_)|yesterday"
    r"|(?<![가-힣])(?:전월(?!세)|전년|직전|작년|전날)"  # 제작년도·사전날짜·전월세는 지난 때가 아니다
    r"|last[_ ]?(?:week|month|year|quarter|season)"
)


_ACTUAL = re.compile(r"(?i)실제|실측|관측|실적|직접 잰|actual|observed|measured|realized")


def find_weekdays_off(df: pd.DataFrame, date: str, columns: list[str]) -> dict[str, Any] | None:
    """한 줄도 없는 요일과, 그 바로 다음 날 값이 다른 날보다 훨씬 큰 열 — 쉰 날의 몫을 모아 적었을 수 있다.

    {"off": [요일], "before": 바로 앞에 쉰 요일, "after": 요일, "piled": [{"column", "usual", "after"}], "rows"}.
    날마다 적은 표만 본다.
    """
    when = convert_to_one_clock(df[date]).dt.floor("D")
    days = pd.Series(when.dropna().unique())
    if len(days) < 40 or (days.max() - days.min()).days < 56:
        return None
    seen = days.dt.dayofweek.value_counts()
    off = [d for d in range(7) if d not in seen.index]
    # 요일마다 고르게 적힌 표에서만 빠진 요일이 뜻이 있다(주마다 한 번 적은 표는 아니다)
    if not 1 <= len(off) <= 3 or len(seen) < 4 or seen.min() < 0.5 * seen.max():
        return None
    backs = [d for d in range(7) if d not in off and (d - 1) % 7 in off]
    # 쉬는 때가 두 번이면(월·목) 저마다의 다음 날을 따로 본다. 견줄 요일에서는 쉰 다음 날을 모두 뺀다
    looked = [(_find_values_after_day_off(df, when, columns, back, backs), back) for back in backs]
    piled, back = next((x for x in looked if x[0]), looked[0])
    before = []
    while (d := (back - len(before) - 1) % 7) in off:
        before.insert(0, d)
    return {"off": [_WEEK[d] for d in off], "before": [_WEEK[d] for d in before], "after": _WEEK[back],
            "piled": piled, "rows": int((when.dt.dayofweek == back).sum())}  # fmt: skip


def _find_values_after_day_off(
    df: pd.DataFrame, when: pd.Series, columns: list[str], back: int, backs: list[int]
) -> list[dict[str, Any]]:
    """쉰 다음 날(back)에만 값이 유난히 큰 열."""
    day, piled = when.dt.dayofweek, []
    at, usual = day == back, when.notna() & ~day.isin(backs)
    for c in columns:
        some, rest = df[c][at].dropna(), df[c][usual].dropna()
        if min(len(some), len(rest)) < 2 * ENOUGH or (df[c] < 0).any() or not rest.mean():
            continue
        # 며칠 치를 더한 값이면 평균이 거의 (쉰 날 + 1)배가 된다. 다른 요일끼리는 고르다
        means = df[c][usual].groupby(day[usual]).mean()
        if some.mean() >= 1.5 * means.max() and means.max() <= 1.5 * max(means.min(), 1e-9):
            piled.append({"column": c, "usual": float(rest.mean()), "after": float(some.mean())})
    return piled


def is_earlier(text: str) -> bool:
    """이 줄의 때보다 앞선 기간의 값이라고 이름이나 뜻이 말하는가(지난주 평균)."""
    return bool(_LAST_PERIOD.search(text))


def is_planned(text: str) -> bool:
    """미리 정하거나 내다본 값이라고 이름이나 뜻이 말하는가(반납 예정일). 앞날이어도 먼저 적은 값이다."""
    return bool(_PLANNED.search(text))


def find_actual_after_plan(df: pd.DataFrame, meanings: dict[str, str]) -> list[dict[str, str]]:
    """미리 정하거나 내다본 값과 나란히 적힌, 실제로 일어난 뒤에 잰 값. [{"column", "planned"}]."""
    numbers = [c for c in map(str, df.columns) if is_number(df[c]) and df[c].nunique() > FEW]
    said = {c: f"{c} {meanings.get(c) or ''}" for c in numbers}
    plans = [c for c in numbers if _PLANNED.search(said[c]) and not _ACTUAL.search(said[c])]
    out = []
    for c in numbers:
        if _EARLIER.search(said[c]) or not _ACTUAL.search(said[c]) or _PLANNED.search(said[c]):
            continue
        best = max(((abs(df[c].corr(df[p])), p) for p in plans), default=(0.0, ""))
        # 같은 것을 두 번 적었다면 크기도 비슷하다
        if best[0] >= 0.7 and 0.3 <= (df[c].std() or 0) / (df[best[1]].std() or 1) <= 3:
            out.append({"column": c, "planned": best[1]})
    return out


def measure_future_share(df: pd.DataFrame, today: str) -> list[dict[str, Any]]:
    """날짜가 적힌 열마다 오늘보다 뒤인 비율. 202503 · 03.12.2025 처럼 적은 날짜도 읽는다 — 놓치면 지난 일을 못 본다."""
    now, out = pd.Timestamp(today), []
    for c in map(str, df.columns):
        some = df[c].dropna()
        if not len(some):
            continue
        if is_number(some) and not some.between(190_001, 21_001_231).all():  # 202503 이나 20250312 일 수 없다
            continue
        if is_date(some):
            t = convert_to_one_clock(some)
        else:
            text = some.astype(str).str.strip().str.removesuffix(".0")
            head = text.head(50)
            if head.str.fullmatch(r"(?:19|20)\d\d(?:0[1-9]|1[0-2])").all():
                t = pd.to_datetime(text, format="%Y%m", errors="coerce")
            elif head.str.fullmatch(r"(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])").all():
                t = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
            elif is_number(some):
                continue
            elif head.str.match(r"\d{1,2}[-/.]\s?\d{1,2}[-/.]\s?(?:19|20)\d\d").all():
                t = pd.to_datetime(text, dayfirst=True, errors="coerce", format="mixed")
            elif head.str.match(r"(?:19|20)\d\d[-/.년]").all():
                t = convert_to_one_clock(text)
            else:
                continue
        t = t.dropna()
        if len(t) < 0.9 * len(some):
            continue
        out.append(
            {
                "column": c,
                "ahead": float((t > now).mean()),
                "first": f"{t.min():%Y-%m-%d}",
                "filled": len(some) / len(df),
            }
        )
    return out
