"""시간 순서로 이어진 기록인지, 빠진 시점과 두 번 적은 시점이 있는지."""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import ENTITY_NAME, has_decimals, is_date, is_number
from pipelines.tabular_ml.diagnosis.column_names import is_named_like

YEAR_NAME = re.compile(
    r"(?i)^(?:기준|회계|조사|관측|측정)?[_\s]?(?:연도|년도|년|해|year|yr|yyyy)$|(?:_|\s)(?:year|연도|년도)$"
)
PART_NAME = {
    12: re.compile(r"(?i)^(?:기준|관측|측정)?[_\s]?(?:월|month|mon|mm)$|_(?:month|월)$"),
    4: re.compile(r"(?i)^(?:분기|quarter|qtr|q)$"),
    53: re.compile(r"(?i)^(?:주차|주|week|wk)$"),
    31: re.compile(r"(?i)^(?:일|일자|day|dd)$"),
    24: re.compile(r"(?i)^(?:시|시간|시간대|hour|hh)$"),
}

_CLOCK = re.compile(r"\d{1,2}:\d{2}(?::\d{2})?")  # 09:30, 09:30:15


def _list_time_columns(
    df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None
) -> list[tuple[list[str], pd.Series]]:
    """시각으로 볼 수 있는 열(또는 연·월로 나뉜 열들)과, 순서를 매긴 값."""
    out: list[tuple[list[str], pd.Series]] = []
    years, parts = [], {}
    clock: tuple[str, pd.Series] | None = None  # 날짜와 따로 적은 시각(0~23, 09:30)
    for c in columns:
        name, s = c["name"], df[c["name"]]
        if name == target or c["n_unique"] < 3 and c["role"] != "date":
            continue
        if is_date(s):
            out.append(([name], _convert_to_days(s)))
        elif is_number(s) and not has_decimals(s):
            low, high = s.min(), s.max()
            if is_named_like(YEAR_NAME, name) and 1900 <= low and high <= 2100:
                years.append(name)
            else:
                size = next(
                    (k for k, p in PART_NAME.items() if is_named_like(p, name) and 0 <= low and high <= k), None
                )
                if size:
                    parts[size] = name
                if size == 24:
                    clock = (name, s.astype(float) / 24)
        elif c["n_unique"] <= 1440 and all(_CLOCK.fullmatch(str(v)) for v in s.dropna().unique()):
            clock = (name, pd.to_timedelta(s.astype(str).str.replace(r"^(\d+:\d+)$", r"\1:00", regex=True),
                                           errors="coerce") / pd.Timedelta(days=1))  # fmt: skip
        elif c["kind"] == "category" and c["n_unique"] <= 2000:
            order = _read_spoken_times([str(v) for v in s.dropna().unique()])
            if order:
                out.append(([name], s.map(lambda v, order=order: order.get(str(v)))))
    if clock and out and (out[0][1].dropna() % 1 == 0).all():
        out.insert(0, ([*out[0][0], clock[0]], out[0][1] + clock[1]))
        parts.pop(24, None)
    if years or parts:
        names = [years[0]] if years else []
        total = df[years[0]].astype(float) if years else pd.Series(0.0, index=df.index)
        for size in (4, 12, 53, 31, 24):
            if size in parts and not (size == 4 and 12 in parts):
                names.append(parts[size])
                total = total * (size + 1) + df[parts[size]].astype(float)
        out.append((names, total))
    return out


def is_time_column(df: pd.DataFrame, column: dict[str, Any]) -> bool:
    """날짜·연도·월·시처럼 '언제'만 적은 열인지."""
    return bool(_list_time_columns(df, [column], None)) or column["role"] == "date"


def _convert_to_days(s: pd.Series) -> pd.Series:
    """가장 이른 시각부터 센 날수. 시작한 날은 attrs 에 적어 둔다."""
    out = (s - s.min().normalize()) / pd.Timedelta(days=1)
    out.attrs["start"] = s.min().normalize()
    return out


def _read_spoken_times(values: list[str]) -> dict[str, float] | None:
    """'1월', '2024년 3월', '1분기', '1주차' 처럼 글자로 적은 시각이면 차례. 아니면 None."""
    found = {v: re.sub(r"\s+", "", v) for v in values}
    order: dict[str, float] = {}
    for v, text in found.items():
        m = re.search(
            r"((?:19|20)\d\d)?년?[-_.]?(\d{1,2})(월|분기|주차|주|일차|회차|차)|((?:19|20)\d\d)년?(?!\d)", text
        )
        if not m:
            return None
        if m[4]:
            order[v] = float(m[4]) * 60
        else:
            order[v] = float(m[1] or 0) * 60 + float(m[2]) * (5 if m[3] == "월" else 15 if m[3] == "분기" else 1)
    return order if len(set(order.values())) == len(order) >= 3 else None


def find_time_rows(df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None) -> dict[str, Any] | None:
    """같은 대상을 일정한 간격으로 적은 기록인지.

    {"time": [열], "owner": [대상 열 — 하나뿐인 흐름이면 빈 목록], "twice": 같은 대상·같은 시각이 또 나온 행 수,
    "gaps": 빠진 시점이 있는지}.
    """
    n = len(df)
    if n < 30:
        return None
    for names, when in _list_time_columns(df, columns, target):
        if when.isna().mean() > 0.01:
            continue
        keys = [
            c for c in columns
            if c["role"] == "input" and c["name"] not in (target, *names) and 2 <= c["n_unique"] <= n / 3
            and not c["missing"] and (c["kind"] == "category" or not has_decimals(df[c["name"]]))
        ]  # fmt: skip
        keys.sort(key=lambda c: (not is_named_like(ENTITY_NAME, c["name"]), c["kind"] != "category", -c["n_unique"]))
        singles = [[c["name"]] for c in keys[:15]]
        pairs = [[a["name"], b["name"]] for a, b in combinations([c for c in keys if c["kind"] == "category"][:6], 2)]
        for owner in ([], *singles, *pairs):
            found = _find_even_recording(df, owner, when)
            if found:
                return {"time": names, "owner": owner, **found}
    return None


_VISIT_NAME = re.compile(r"(?i)회차|차수|방문\s?(?:번호|순서)|^(?:visit|round|wave)(?:_?(?:no|num|number))?$")


def find_same_moment(
    df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None, owners: Sequence[str]
) -> dict[str, Any] | None:
    """아무 때나 적은 기록에서, 같은 대상·같은 시각이 우연보다 훨씬 자주 되풀이됐는지.

    owners: 이미 대상으로 본 열. {"columns": [대상 열, 시각 열], "twice": 되풀이된 행 수} 또는 None.
    """
    n = len(df)
    times = _list_time_columns(df, columns, target)
    times += [
        ([c["name"]], df[c["name"]]) for c in columns if is_named_like(_VISIT_NAME, c["name"]) and c["kind"] == "number"
    ]
    likely = [
        c["name"] for c in columns
        if c["role"] == "input" and c["name"] != target and 2 <= c["n_unique"] <= n / 3
        and (c["kind"] == "category" or c["n_unique"] >= 5 and not has_decimals(df[c["name"]]))
    ]  # fmt: skip
    for names, when in times[:5]:
        clock = is_date(df[names[0]]) and bool((when.dropna() % 1 != 0).any())
        for owner in [*dict.fromkeys([*owners, *likely[:12]]), None]:  # None: 대상이 하나뿐인 흐름
            if owner in names:
                continue
            group = pd.factorize(df[owner])[0] if owner else np.zeros(n, dtype=int)
            d = pd.DataFrame({"g": group, "t": when.to_numpy(dtype=float)})
            d = d[(d["g"] >= 0) & d["t"].notna()]
            twice = int(d.duplicated().sum())
            # 넓이가 같은 다른 밭이다 — 이 열을 정하는 더 잘게 나눈 번호로 보면 같은 때가 한 번씩뿐이다
            if twice and owner and owner not in owners and _is_unique_when_finer(df, owner, likely, when):
                continue
            if 3 <= twice <= 0.2 * len(d) and _is_repeated_too_often(d, twice, clock, bool(owner)):
                # 대상을 모른 채 때만 같은 줄은, 나머지도 거의 같아야 같은 기록이다(두 창구에서 한꺼번에 받은 손님)
                if not owner and not _is_mostly_alike(df, d["t"], [c for c in df.columns if c not in names]):
                    continue
                return {"columns": [*([owner] if owner else []), *names], "twice": twice}
    return None


def _is_mostly_alike(df: pd.DataFrame, when: pd.Series, columns: Sequence[str]) -> bool:
    """같은 때에 적은 두 줄이, 아무 두 줄보다 훨씬 많은 열에서 같은가. when 의 번호는 몇째 줄인지다."""
    codes = np.column_stack([pd.factorize(df[c])[0] for c in columns]) if columns else np.empty((len(df), 0))
    if not codes.shape[1]:
        return True
    order = when.sort_values(kind="stable").index.to_numpy()
    at = when.loc[order].to_numpy()
    pair = np.flatnonzero(at[1:] == at[:-1])
    alike = (codes[order[pair]] == codes[order[pair + 1]]).mean()
    usual = (codes[1:] == codes[:-1]).mean()
    return bool(alike >= 0.5 and alike >= usual + 0.2)


def _is_unique_when_finer(df: pd.DataFrame, owner: str, likely: Sequence[str], when: pd.Series) -> bool:
    kinds = df[owner].nunique()
    for f in likely:
        if f == owner or df[f].nunique() <= kinds or (df.groupby(f)[owner].nunique() > 1).any():
            continue
        some = df[f].notna() & when.notna()
        if not pd.DataFrame({"f": df[f][some], "t": when[some]}).duplicated().any():
            return True
    return False


def _is_repeated_too_often(d: pd.DataFrame, twice: int, clock: bool, owned: bool) -> bool:
    """같은 대상(g)·같은 시각(t)이 우연보다 자주 되풀이됐는지."""
    t = d["t"].to_numpy()
    if owned:
        rng = np.random.default_rng(0)
        chance = float(np.mean([d.assign(t=rng.permutation(t)).duplicated().sum() for _ in range(3)]))
    else:  # 있을 수 있는 시각 가운데 아무 데나 적었다면 겹칠 행 수
        step = np.diff(np.unique(t)).min()
        places = (t.max() - t.min()) / step + 1
        chance = len(t) - places * (1 - np.exp(-len(t) / places))
    if chance >= 0.05 * len(d) and twice <= chance / 2:
        return True  # 대상마다 시각이 한 번씩인 기록인데(환자의 1~4회차, 하루 한 줄) 몇 건만 어긋났다
    if not clock:
        return twice > 3 * chance + 2
    # 붐비는 때라서 겹친 것이면, 바로 옆 시각과도 그만큼 만난다
    seconds = (d["t"] * 86400).round().astype("int64")
    unit = next((u for u in (3600, 1800, 900, 600, 300, 60) if (seconds % u == 0).all()), 1)
    moment = d["g"].to_numpy() * (int(seconds.max()) + 100 * unit) + seconds.to_numpy()
    seen, count = np.unique(moment, return_counts=True)
    beside = []
    for lag in (1, 2, 3):
        _, i, j = np.intersect1d(seen, seen + lag * unit, assume_unique=True, return_indices=True)
        beside.append(float((count[i] * count[j]).sum()))
    chance = max(chance, float(np.mean(beside)) / 2)  # 옆 시각과 만난 짝은 양쪽에서 세어진다
    return twice > 2 * chance + 3 * chance**0.5 + 2


def _find_even_recording(df: pd.DataFrame, owner: list[str], when: pd.Series) -> dict[str, Any] | None:
    """대상마다 시각이 겹치지 않고, 간격이 일정하거나 있어야 할 시각이 거의 채워져 있는지."""
    n, times = len(df), when.nunique()
    group = df.groupby(owner, sort=False).ngroup().to_numpy() if owner else np.zeros(n, dtype=int)
    groups = int(group.max()) + 1
    if n < 3 * groups or groups * times < 0.9 * n:
        return None
    d = pd.DataFrame({"g": group, "t": when.to_numpy(dtype=float)}).sort_values(["g", "t"]).dropna()
    again = d.duplicated()
    twice = int(again.sum())
    if twice > 0.1 * n:
        return None
    d, rows = d[~again], n - twice
    same = (d["g"].diff() == 0).to_numpy()
    steps = _convert_to_working_days(d["t"], when).diff()[same].round(6)
    for low, high in ((28, 31), (89, 92), (365, 366)):  # 한 달·분기·해는 날수가 조금씩 다르다
        steps = steps.where(~steps.between(low, high), low)
    if not len(steps):
        return None
    step = float(steps.value_counts().index[0])
    regular = float((steps == step).mean())
    # 아무 때나 적은 기록이라면, 있을 수 있는 시각을 절반 넘게 채우면서 한 번도 겹치지 않을 수 없다
    filled = rows / (float((steps / step).sum()) + groups) if step > 0 else 0.0
    grid = groups > 1 and rows >= 0.8 * groups * times
    # 겹친 행이 있으면 우연히 고른 간격일 수 있어 더 엄격하게 본다
    if twice > 0.01 * n and not (regular >= 0.9 or grid and rows >= 0.95 * groups * times):
        return None
    if not (grid or regular >= 0.8 or regular >= 0.4 and filled >= 0.5 and rows >= 10 * groups):
        return None
    return {"twice": twice, "gaps": not grid and regular < 0.98}


def _convert_to_working_days(t: pd.Series, when: pd.Series) -> pd.Series:
    """주말이 하루도 없는 일별 기록이면 평일만 센 번호로 바꾼다 — 금요일 다음이 월요일이어도 간격이 같다."""
    start = when.attrs.get("start")
    if start is None or (t % 1 != 0).any() or t.nunique() < 10:
        return t
    days = (start + pd.to_timedelta(t, unit="D")).dt.normalize()
    if (days.dt.dayofweek >= 5).any():
        return t
    number = np.busday_count(np.datetime64(start, "D"), days.to_numpy().astype("datetime64[D]"))
    return pd.Series(number.astype(float), index=t.index)


def is_running_along_rows(s: pd.Series) -> bool:
    """행을 따라 커지기만 하는 열인지 — 시각을 0~1 로 바꿔 적었어도 기록한 순서를 알려 준다."""
    if not (is_number(s) or is_date(s)) or s.nunique() < 20 or s.isna().any():
        return False
    v = s.to_numpy(dtype="datetime64[ns]").astype(float) if is_date(s) else s.to_numpy(dtype=float)
    back = float((np.diff(v) < 0).mean())
    return min(back, 1 - back - float((np.diff(v) == 0).mean())) <= 0.001 and abs(v[-1] - v[0]) >= 0.5 * np.ptp(v)


def find_time_order(df: pd.DataFrame, y: pd.Series, kind: str) -> dict[str, Any]:
    """타깃 값이 행 순서나 날짜 순서를 따라 이어지는지(앞뒤 행이 닮았는지)."""
    if y.dtype == object:
        code = pd.Series(pd.factorize(y, sort=True)[0], index=y.index).astype(float)
    else:
        code = y.astype(float)
    if kind == "classification":
        is_sorted = int((code.diff().fillna(0) != 0).sum()) == y.nunique() - 1
    else:
        is_sorted = bool(code.is_monotonic_increasing or code.is_monotonic_decreasing)
    dates = [c for c in df.columns if is_date(df[c])]
    out: dict[str, Any] = {
        "sorted_by_target": is_sorted and not dates,
        "ordered": False,
        "by": None,
        "few_runs": None,
        "few_runs_sure": False,
    }
    orders: list[tuple[str | None, pd.Series]] = [] if out["sorted_by_target"] else [(None, code)]
    for c in dates:
        when = df.loc[y.index, c]
        when = when[when.notna() & (when.astype(str).str.strip() != "")]
        # 절반 넘게 비어 있는 날짜(첫 결제일)는 결과가 난 행에만 적힌 나중 값이다.
        # 빈칸이 한쪽에 몰려 순서처럼 보일 뿐이다
        if len(when) >= 0.5 * len(y):
            orders.append((c, code.loc[when.sort_values(kind="stable").index]))
    for by, o in orders:
        v = o.to_numpy()
        if len(v) < 3 or v[:-1].std() == 0 or v[1:].std() == 0:
            continue
        ac = abs(float(np.corrcoef(v[:-1], v[1:])[0, 1]))
        if ac <= max(0.2, 4 / np.sqrt(len(v))):
            continue
        if not out["ordered"]:
            out.update(ordered=True, by=by, strength=round(ac, 2))
        if kind == "classification" and ac > 0.5:
            runs = pd.Series(v)[np.r_[True, v[1:] != v[:-1]]].value_counts()
            if int((runs >= 20).sum()) < 2:
                out["few_runs"] = int(runs.min())
                # 날짜도 없이 종류마다 한두 덩어리면, 종류별로 모아 적은 파일을 이어 붙인 것일 수 있다
                out["few_runs_sure"] = by is not None or int(runs.max()) > 2
    return out
