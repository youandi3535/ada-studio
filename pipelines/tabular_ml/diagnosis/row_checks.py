"""표 구조 검사 — 한 행이 무엇인지, 행들이 서로 독립인지."""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import ENTITY_NAME, has_decimals, is_date, is_number


def row_hash(df: pd.DataFrame, columns: list[str], rng: np.random.Generator | None = None) -> np.ndarray:
    """행마다 한 개의 숫자. rng 를 주면 열마다 따로 섞은 표의 값을 낸다."""
    total = np.zeros(len(df), dtype=np.uint64)
    for i, c in enumerate(columns):
        codes = pd.factorize(df[c])[0].astype(np.uint64) + np.uint64(2)
        h = pd.util.hash_array(codes)
        if rng is not None:
            h = rng.permutation(h)
        total += h * np.uint64(2 * i + 1) ^ (h >> np.uint64(7 + i % 23))
    return total


def find_copies(df: pd.DataFrame, columns: list[str]) -> dict[str, Any] | None:
    """행이 통째로 복제됐는지. 같은 값 조합이 흔해서 우연히 겹친 경우와 구별한다."""
    n = len(df)
    if not columns or n < 2:
        return None
    distinct = len(np.unique(row_hash(df, columns)))
    if distinct >= 0.8 * n:
        return None
    by_chance = len(np.unique(row_hash(df, columns, np.random.default_rng(0))))
    if distinct >= 0.8 * by_chance:
        return None
    # 값 종류가 많은 열까지 똑같이 겹쳐야 복제다 (몇 점·예/아니오 열만 겹치는 것은 흔하다)
    if max(df[c].nunique() for c in columns) < 0.5 * distinct:
        return None
    return {"rows": n, "distinct": distinct}


def find_entities(
    df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None, known: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """같은 대상(사람·설비·매장)이 여러 행에 걸쳐 반복되는 열. known: 묶음의 이름인 것을 이미 아는 열."""
    n = len(df)
    usable = [c for c in columns if c["role"] == "input" and c["name"] != target]
    codes = {c["name"]: pd.factorize(df[c["name"]])[0] for c in usable}
    has_row_id = any(c["role"] == "id" for c in columns)
    found: list[dict[str, Any]] = []
    for col in usable:
        name, k = col["name"], col["n_unique"]
        named = name in known or bool(ENTITY_NAME.search(name)) and name.lower() != "no"  # 'no' 는 낱말일 수도 있다
        decimal = col["kind"] == "number" and has_decimals(df[name])
        if k < 2 or k >= 0.9 * n or not (named or ((col["kind"] != "number" or decimal) and k < n / 3)):
            continue
        order = np.argsort(codes[name], kind="stable")
        key = codes[name][order]
        same = key[1:] == key[:-1]
        fixed, strong = [], False
        for other in usable:
            o = other["name"]
            if o == name or other["n_unique"] <= 2:
                continue
            v = codes[o][order]
            if (same & (v[1:] != v[:-1])).any():
                continue
            if decimal and other["kind"] == "number" and abs(df[name].corr(df[o], method="spearman")) > 0.999:
                continue  # 통화 시간 → 요금처럼 계산해서 나온 열은 대상의 속성이 아니다
            fixed.append(o)
            one_to_one = other["n_unique"] == k
            numeric = other["kind"] == "number"
            strong |= (numeric and has_decimals(df[o])) or (numeric and not one_to_one) or (decimal and numeric)
        strong |= sum(1 for o in fixed if df[o].nunique() != k) >= 3
        tied = target in df and name != target and _one_answer_each(df[name], df[target], k)
        if strong or named or tied:
            sure = strong or tied or (not has_row_id and name not in known)
            found.append({"column": name, "count": k, "fixed": fixed, "named": named, "sure": sure})
    # 다른 대상 열에 딸린 속성(환자 → 그 환자의 소득)은 따로 묻지 않는다
    found.sort(key=lambda e: (-e["count"], not e["named"]))
    out: list[dict[str, Any]] = []
    for e in found:
        if not any(
            e["column"] in kept["fixed"] or df.groupby(codes[kept["column"]])[e["column"]].nunique().max() <= 1
            for kept in out
        ):
            out.append(e)
    return out[:3]


def _one_answer_each(owner: pd.Series, y: pd.Series, count: int) -> bool:
    """정답이 묶음마다 하나로 정해져 있는지. 정답이 한쪽에 쏠려 우연히 같은 경우는 빼고 본다."""
    if count < 20 or y.nunique() < 2:
        return False

    def share(values: pd.Series) -> float:
        g = values.groupby(owner.to_numpy())
        return float((g.nunique()[g.size() > 1] <= 1).mean())

    shuffled = pd.Series(np.random.default_rng(0).permutation(y.to_numpy()), index=y.index)
    return share(y) >= 0.99 and share(shuffled) < 0.7


def find_hidden_entity(df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None) -> dict[str, Any] | None:
    """대상 번호가 없어도, 여러 열이 한꺼번에 몇 행씩 같은 값으로 이어지면 같은 대상의 반복 기록일 수 있다."""
    n = len(df)
    changes: dict[str, np.ndarray] = {}
    by_chance: set[str] = set()
    for c in columns:
        if c["role"] != "input" or c["name"] == target or c["n_unique"] < 2:
            continue
        codes = pd.factorize(df[c["name"]])[0]
        jump = codes[1:] != codes[:-1]
        runs = int(jump.sum()) + 1
        # 정렬된 열은 값마다 한 번씩만 이어진다 — 같은 값이 떨어진 곳에서 다시 나와야 한다
        if n / runs >= 3 and runs >= 2 * c["n_unique"] and runs >= 10:
            changes[c["name"]] = jump
            # 거의 같은 값뿐인 열은 행을 섞어도 길게 이어진다 — 섞었을 때 나올 끊김 수와 비교한다
            expected = (n - 1) * (1 - float(((np.bincount(codes + 1) / n) ** 2).sum()))
            if jump.sum() > 0.5 * expected:
                by_chance.add(c["name"])
    # 우연한 이어짐은 반복의 근거로 세지 않는다(아래 끊김 계산에는 넣는다)
    if len(changes) - len(by_chance) < 2:
        return None
    together = np.logical_or.reduce(list(changes.values()))
    runs = int(together.sum()) + 1
    if n / runs < 3 or max(j.sum() for j in changes.values()) < 0.7 * together.sum():
        return None
    # 몇 가지 값의 모든 조합을 차례로 적은 표(실험 계획표)는 같은 대상의 반복이 아니다
    combos = len(df.drop_duplicates(list(changes)))
    if combos >= 0.9 * float(np.prod([df[c].nunique() for c in changes], dtype=float)):
        return None
    return {"columns": list(changes), "runs": runs}


def find_grid(df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None) -> tuple[str, ...] | None:
    """지역 x 월 처럼 두세 항목의 조합이 한 번씩만 나오고 거의 다 차 있는 표(집계표에 흔하다)."""
    n = len(df)
    cats = [
        c for c in columns
        if c["role"] == "input" and c["name"] != target and 2 <= c["n_unique"] < n / 2 and not c["missing"]
        and (c["kind"] == "category" or (c["kind"] == "number" and not has_decimals(df[c["name"]])))
    ]  # fmt: skip
    for size in (2, 3):
        for picked in combinations(cats[:20], size):
            cells = float(np.prod([c["n_unique"] for c in picked], dtype=float))
            if sum(c["n_unique"] > 2 for c in picked) < 2 or not n <= cells <= n / 0.8:
                continue
            names = [c["name"] for c in picked]
            if not df.duplicated(names).any():
                return tuple(names)
    return None


_YEAR_NAME = re.compile(
    r"(?i)^(?:기준|회계|조사|관측|측정)?[_\s]?(?:연도|년도|년|해|year|yr|yyyy)$|(?:_|\s)(?:year|연도|년도)$"
)
_PART_NAME = {
    12: re.compile(r"(?i)^(?:기준|관측|측정)?[_\s]?(?:월|month|mon|mm)$|_(?:month|월)$"),
    4: re.compile(r"(?i)^(?:분기|quarter|qtr|q)$"),
    53: re.compile(r"(?i)^(?:주차|주|week|wk)$"),
    31: re.compile(r"(?i)^(?:일|일자|day|dd)$"),
    24: re.compile(r"(?i)^(?:시|시간|시간대|hour|hh)$"),
}


def _time_columns(
    df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None
) -> list[tuple[list[str], pd.Series]]:
    """시각으로 볼 수 있는 열(또는 연·월로 나뉜 열들)과, 순서를 매긴 값."""
    out: list[tuple[list[str], pd.Series]] = []
    years, parts = [], {}
    for c in columns:
        name, s = c["name"], df[c["name"]]
        if name == target or c["n_unique"] < 3 and c["role"] != "date":
            continue
        if is_date(s):
            out.append(([name], _days(s)))
        elif is_number(s) and not has_decimals(s):
            low, high = s.min(), s.max()
            if _YEAR_NAME.search(name) and 1900 <= low and high <= 2100:
                years.append(name)
            else:
                size = next((k for k, p in _PART_NAME.items() if p.search(name) and 0 <= low and high <= k), None)
                if size:
                    parts[size] = name
        elif c["kind"] == "category" and c["n_unique"] <= 2000:
            order = _spoken_times([str(v) for v in s.dropna().unique()])
            if order:
                out.append(([name], s.map(lambda v, order=order: order.get(str(v)))))
    if years or parts:
        names = [years[0]] if years else []
        total = df[years[0]].astype(float) if years else pd.Series(0.0, index=df.index)
        for size in (4, 12, 53, 31, 24):
            if size in parts and not (size == 4 and 12 in parts):
                names.append(parts[size])
                total = total * (size + 1) + df[parts[size]].astype(float)
        out.append((names, total))
    return out


def _days(s: pd.Series) -> pd.Series:
    return (s - s.min()) / pd.Timedelta(days=1)


def _spoken_times(values: list[str]) -> dict[str, float] | None:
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
    """같은 대상을 일정한 간격으로 적은 기록인지. {"time": [열], "owner": [대상 열 — 하나뿐인 흐름이면 빈 목록]}."""
    n = len(df)
    if n < 30:
        return None
    for names, when in _time_columns(df, columns, target):
        if when.isna().mean() > 0.01:
            continue
        keys = [
            c for c in columns
            if c["role"] == "input" and c["name"] not in (target, *names) and 2 <= c["n_unique"] <= n / 3
            and not c["missing"] and (c["kind"] == "category" or not has_decimals(df[c["name"]]))
        ]  # fmt: skip
        keys.sort(key=lambda c: (not ENTITY_NAME.search(c["name"]), c["kind"] != "category", -c["n_unique"]))
        singles = [[c["name"]] for c in keys[:15]]
        pairs = [[a["name"], b["name"]] for a, b in combinations([c for c in keys if c["kind"] == "category"][:6], 2)]
        for owner in ([], *singles, *pairs):
            if _evenly_recorded(df, owner, when):
                return {"time": names, "owner": owner}
    return None


def _evenly_recorded(df: pd.DataFrame, owner: list[str], when: pd.Series) -> bool:
    """대상마다 시각이 겹치지 않고, 간격이 일정하거나 모든 시각이 거의 채워져 있는지."""
    n, times = len(df), when.nunique()
    group = df.groupby(owner, sort=False).ngroup().to_numpy() if owner else np.zeros(n, dtype=int)
    groups = int(group.max()) + 1
    if n < 3 * groups or groups * times < 0.99 * n:
        return False
    d = pd.DataFrame({"g": group, "t": when.to_numpy(dtype=float)})
    if d.duplicated().mean() > 0.01:
        return False
    if groups > 1 and n >= 0.8 * groups * times:
        return True
    d = d.sort_values(["g", "t"])
    steps = d["t"].diff()[(d["g"].diff() == 0).to_numpy()].round(6)
    steps = steps[steps > 0]
    if not len(steps):
        return False
    for low, high in ((28, 31), (89, 92), (365, 366)):  # 한 달·분기·해는 날수가 조금씩 다르다
        steps = steps.where(~steps.between(low, high), low)
    return float(steps.value_counts(normalize=True).iloc[0]) >= 0.8


def find_fill_down(df: pd.DataFrame) -> list[str]:
    """합친 칸이 풀려 묶음의 첫 줄에만 값이 남은 열들 — 첫 줄이 차 있고, 빈 줄이 고르게 이어진다."""
    if len(df) < 20:
        return []
    starts: dict[str, np.ndarray] = {}
    for c in df.columns:
        blank = df[c].isna().to_numpy()
        if not 0.5 <= blank.mean() <= 0.97 or blank[0]:
            continue
        at = np.flatnonzero(~blank)
        sizes = np.diff(np.r_[at, len(df)])
        if len(at) >= 3 and (sizes >= 2).mean() >= 0.9 and sizes.max() <= 4 * np.median(sizes):
            starts[str(c)] = at
    # 앞쪽 열에서 시작한 모양일 때만. 같은 줄이 비는 뒤쪽 열(묶음마다 한 번 적은 판정 등)은 함께 채운다
    first = next((str(c) for c in list(df.columns)[:3] if str(c) in starts), None)
    if first is None:
        return []
    at = set(starts[first].tolist())
    return [c for c, own in starts.items() if at <= set(own.tolist())]


def find_unlabeled_totals(df: pd.DataFrame) -> list[int]:
    """이름표 없는 합계 행 — 바로 앞 연속 3행 이상의 합과 숫자 열 두 개 이상이 동시에 같다."""
    if len(df) > 3000:
        return []
    nums: list[str] = []
    for c in df.columns:
        # 음수와 양수가 섞인 열은 합이 0 근처를 맴돌아 우연히 맞기 쉽다
        if len(nums) < 8 and is_number(df[c]) and df[c].nunique() > 20 and (df[c].dropna() >= 0).mean() >= 0.95:
            if all(abs(df[c].corr(df[p])) < 0.999 for p in nums):  # 같은 내용의 열은 하나로 센다
                nums.append(c)
    if len(nums) < 2:
        return []
    values = df[nums].fillna(0).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return []
    out = _rows_equal_to_sum(values)
    # 행을 섞어도 비슷하게 나오면 작은 숫자들이 우연히 맞은 것이다
    rng = np.random.default_rng(0)
    if out and max(len(_rows_equal_to_sum(rng.permutation(values))) for _ in range(5)) * 2 >= len(out):
        return []
    return _same_span_totals(values, out) if len(out) >= 3 else sorted(out)


def _same_span_totals(values: np.ndarray, found: dict[int, int]) -> list[int]:
    """합계 행이 여럿 확인됐으면, 같은 간격으로 더한 값과 맞는 작은 합계 행도 함께 찾는다."""
    cum = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    rows = set(found)
    for span in {s for s in found.values() if list(found.values()).count(s) >= 3}:
        at = np.arange(span, len(values))
        hit = np.isclose(cum[at] - cum[at - span], values[at], rtol=1e-9, atol=1e-6) & (values[at] != 0)
        rows |= {int(i) for i in at[hit.sum(axis=1) >= 2]}
    return sorted(rows)


def _rows_equal_to_sum(values: np.ndarray) -> dict[int, int]:
    """{합계로 보이는 행: 더한 행 수}."""
    cum = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    median = np.median(values, axis=0)
    out: dict[int, int] = {}
    for i in range(3, len(values)):
        if (values[i] > 2 * median).sum() < 2:
            continue
        hit = np.isclose(cum[i] - cum[: i - 2], values[i], rtol=1e-9, atol=1e-6) & (values[i] > 2 * median)
        starts = np.flatnonzero(hit.sum(axis=1) >= 2)
        if len(starts):
            out[i] = i - int(starts[-1])
    return out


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
    orders += [(c, code.loc[df.loc[y.index, c].sort_values(kind="stable").index]) for c in dates]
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
