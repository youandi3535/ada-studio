"""열끼리·줄끼리 맞지 않는 곳을 계산으로 찾는다. 이름이나 분야를 보지 않고 값의 관계만 본다.

여기서는 사실만 적는다. 무엇이 맞는지는 표만 보고 알 수 없으므로 고치지 않고 2단계로 넘긴다.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.date_and_number_patterns import (
    ENOUGH,
    FEW,
    HOLDS,
    MANY_KINDS,
    SAMPLE,
    SEASON,
    SURELY,
    UNIT_TIMES,
    convert_to_one_clock,
    find_broken_letters,
    find_cumulative_columns,
    find_date_piles,
    find_half_day_clock,
    find_joined_values,
    find_lone_clock_time,
    find_missing_days,
    find_missing_periods,
    find_rewritten_numbers,
    find_rising_columns,
    find_shared_number,
    find_short_last_period,
    find_split_numbers,
    find_two_spellings,
    list_category_columns,
    list_number_columns,
    read_year_and_month,
)
from pipelines.tabular_ml.diagnosis.date_value_checks import explain_unread_dates
from pipelines.tabular_ml.diagnosis.row_order_oddities import find_counter_falls
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text
from pipelines.tabular_ml.diagnosis.text_value_formats import explain_written_form
from pipelines.tabular_ml.diagnosis.value_checks import find_signs_by_kind
from pipelines.tabular_ml.diagnosis.value_part_oddities import SORT_OF
from pipelines.tabular_ml.diagnosis.value_shape_checks import explain_written_amounts


def find_broken_sums(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """부분을 더하거나 곱하면 전체가 되는 열들에서, 그렇지 않은 줄. [{"total", "parts", "how", "rows", "of"}]."""
    names = list_number_columns(df, columns)[:24]
    names.sort(key=lambda c: df[c].isna().mean())  # 상관없는 열의 빈칸 때문에 견줄 줄이 사라지지 않게 한다
    while len(names) > 3 and df[names].notna().all(axis=1).mean() < 0.5:
        names.pop()
    names = [c for c in df.columns if c in names]
    full = df[names].dropna()
    names = [c for c in names if (full[c] >= 0).mean() > 0.98]
    if len(names) < 3 or len(full) < ENOUGH:
        return []
    some = full.sample(min(SAMPLE, len(full)), random_state=0)
    v = {c: some[c].to_numpy(float) for c in names}
    out: list[dict[str, Any]] = []
    totals: set[str] = set()
    for total in names:
        t = v[total]
        slack = np.maximum(1e-6 * np.abs(t), _get_last_digit_size(full[total]) * 1.01)
        parts = [c for c in names if c != total and np.mean(v[c] <= t + slack) > HOLDS and np.mean(v[c] > 0) > 0.05]
        found = None
        for size in (2, 3, 4):
            for group in combinations(parts[:12], size):
                if np.mean(np.abs(sum(v[c] for c in group) - t) <= slack * size) >= HOLDS:
                    found = ("sum", group)
                    break
            if found:
                break
        if not found and (group := _find_many_parts(v, [c for c in parts if c not in totals], t, slack)):
            found = ("sum", group)
        others = [c for c in names if c != total]
        for a, b in [] if found else combinations(others[:16], 2):
            near = np.maximum(slack, 0.0051 * np.abs(t)) if full[total].nunique() > 50 else slack
            if np.mean(np.abs(v[a] * v[b] - t) <= near) >= HOLDS and np.mean(t > 0) > HOLDS:
                found = ("product", (a, b))
                break
        if not found:
            continue
        how, group = found
        if how == "sum":
            totals.add(total)
        rows = df[[total, *group]].dropna()
        whole = rows[total].to_numpy(float)
        made = rows[list(group)].to_numpy(float)
        made = made.sum(axis=1) if how == "sum" else made.prod(axis=1)
        wide = np.maximum(1e-6 * np.abs(whole), _get_last_digit_size(full[total]) * 1.01) * len(group)
        off = int((np.abs(made - whole) > (wide if how == "sum" else np.maximum(wide, 0.0051 * np.abs(whole)))).sum())
        if off:
            out.append({"total": total, "parts": list(group), "how": how, "rows": off, "of": len(rows)})
    return out[:4]


def _find_many_parts(v: dict[str, np.ndarray], parts: list[str], t: np.ndarray, slack: np.ndarray) -> tuple[str, ...]:
    """다섯 열 이상을 더해 전체가 되는지. 짝을 하나하나 맞춰 보면 너무 많아, 맞는 줄만 남기며 곱할 수를 구한다."""
    if len(parts) < 5:
        return ()
    x = np.column_stack([v[c] for c in parts])
    size = np.maximum(np.abs(x).max(axis=0), 1e-9)
    keep = np.ones(len(t), dtype=bool)
    for _ in range(12):  # 틀린 줄이 섞여 있어도, 가장 안 맞는 줄을 빼며 다시 구하면 맞는 줄의 관계만 남는다
        times = np.linalg.lstsq(x[keep] / size, t[keep], rcond=None)[0] / size
        off = np.abs(x @ times - t)
        keep = off <= np.quantile(off, HOLDS)
    group = tuple(c for c, k in zip(parts, times, strict=True) if k > 0.5)
    if len(group) < 5 or np.mean(np.abs(sum(v[c] for c in group) - t) <= slack * len(group)) < HOLDS:
        return ()
    return group


def _get_last_digit_size(s: pd.Series) -> float:
    """적은 값의 마지막 자리(소수 둘째 자리까지 적었으면 0.01). 정수면 0 — 어긋남을 봐주지 않는다."""
    v = s.dropna().to_numpy(float)[:500]
    for digits in range(4):
        if np.allclose(v, np.round(v, digits), rtol=0, atol=1e-9):
            return 0.0 if digits == 0 else 0.5 * 10.0**-digits
    return 0.0


def split_columns(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한쪽이 비면 다른 쪽이 차 있는 두 열 — 같은 것을 두 열에 나눠 적었을 수 있다."""
    holes = {c: df[c].isna().to_numpy() for c in columns}
    holes = {c: m for c, m in holes.items() if 0.1 <= m.mean() <= 0.9}
    out = []
    for a, b in combinations(list(holes)[:30], 2):
        if np.mean(holes[a] ^ holes[b]) >= 0.98 and _has_similar_values(df[a], df[b]):
            out.append({"a": a, "b": b, "rows_a": int((~holes[a]).sum()), "rows_b": int((~holes[b]).sum())})
    return out[:4]


def _has_similar_values(a: pd.Series, b: pd.Series) -> bool:
    x, y = a.dropna(), b.dropna()
    if is_number(a) != is_number(b) or is_date(a) != is_date(b):
        return False
    if is_date(a):
        return True
    if is_number(a):
        low, high = max(x.quantile(0.05), y.quantile(0.05)), min(x.quantile(0.95), y.quantile(0.95))
        width = min(x.quantile(0.95) - x.quantile(0.05), y.quantile(0.95) - y.quantile(0.05))
        return bool(width > 0 and (high - low) >= 0.5 * width)
    p, q = set(x.astype(str)), set(y.astype(str))
    return len(p & q) >= 0.5 * min(len(p), len(q))


def find_tick_columns(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """값이 한 가지뿐이고 나머지는 빈칸인 표시 열 — 빈칸이 '아니오'일 수 있다."""
    out = []
    for c in columns:
        blank = int(df[c].isna().sum())
        if ENOUGH <= blank < len(df) - 5 and df[c].nunique() == 1:
            value = format_as_text(df[c].dropna().iloc[0])
            out.append({"column": c, "value": value, "filled": len(df) - blank, "blank": blank})
    return out


def find_state_breaks(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """어떤 종류면 채우고 어떤 종류면 비우는 열에서, 그 약속과 어긋난 줄('완료'인데 완료일이 없음)."""
    out = []
    kinds = {c: pd.factorize(df[c]) for c in list_category_columns(df, columns)}
    for c in columns:
        hole = df[c].isna().to_numpy()
        if not 0.05 <= hole.mean() <= 0.95:
            continue
        best = None
        for d, (codes, names) in kinds.items():
            if d == c:
                continue
            ok = codes >= 0
            size = np.bincount(codes[ok], minlength=len(names))
            share = np.bincount(codes[ok & hole], minlength=len(names)) / np.maximum(size, 1)
            clear = (share <= 0.15) | (share >= 0.85)
            if (size < ENOUGH).any() or not clear.all() or not (share <= 0.15).any() or not (share >= 0.85).any():
                continue
            missing = int(sum(round(share[i] * size[i]) for i in range(len(names)) if share[i] <= 0.15))
            extra = int(sum(round((1 - share[i]) * size[i]) for i in range(len(names)) if share[i] >= 0.85))
            # '완료면 완료일을 적는다'는 약속이라면 적힌 칸은 거의 완료인 줄에서 나온다. 적힌 칸의 대부분이 다른 줄에
            # 있으면 그런 약속이 없는 것이다(늦게 온 짐이면 어느 칸에 실었든 찾은 날을 적는다)
            if extra > 0.5 * (~hole).sum():
                continue
            if missing + extra and (best is None or missing + extra < best["missing"] + best["extra"]):
                full = [format_as_text(names[i]) for i in range(len(names)) if share[i] <= 0.15]
                empty = [format_as_text(names[i]) for i in range(len(names)) if share[i] >= 0.85]
                best = {"column": c, "by": d, "full": full, "empty": empty, "missing": missing, "extra": extra}
        if best:
            out.append(best)
    return out[:6]


def _count_decades(s: pd.Series) -> float:
    """가운데 절반이 몇 자릿수에 걸쳐 있나."""
    low, high = np.log10(s[s > 0].quantile([0.25, 0.75]).to_numpy(dtype=float))
    return float(high - low)


def find_scale_by_kind(df: pd.DataFrame, columns: list[str], dates: list[str]) -> list[dict[str, Any]]:
    """한 종류의 줄만 값이 몇 배 크거나 작고 나머지와 거의 겹치지 않는 곳 — 단위가 다르거나 합친 줄일 수 있다."""
    # 크기를 적은 숫자(칸 수 1 ~ 11)로 나누면 함께 커지는 것이 당연하다. 종류를 적은 열로만 나눈다
    names = [str(c) for c in df.columns if not is_number(df[c]) or str(c) not in columns]
    out, kinds = [], list_category_columns(df, names)
    for c in list_number_columns(df, columns):
        positive = (df[c].dropna() > 0).mean()
        for d in kinds:
            if d == c:
                continue
            if (one := _compare_shape(df, c, d)) is not None:
                out.append(one)
                continue
            if positive < 0.95:
                continue
            # 나머지의 가운데 값은 다른 종류들의 가운데 값 사이에 있다. 가장 먼 둘도 다섯 배가 안 되면 볼 것이 없다
            middle = df[c].groupby(df[d]).median()
            if not (middle.max() >= 5 * middle.min() > 0):
                continue
            groups = {k: g for k, g in df[c].groupby(df[d]) if g.notna().sum() >= 5}
            for k, g in groups.items() if len(groups) >= 2 else ():
                rest = df[c][(df[d] != k) & df[d].notna()].dropna()
                if len(rest) < ENOUGH or not rest.median() or not g.median():
                    continue
                times = float(g.median() / rest.median())
                apart = g.quantile(0.1) > rest.quantile(0.9) or g.quantile(0.9) < rest.quantile(0.1)
                # 단위만 다르면 값이 퍼진 모양은 같다. p값처럼 몇 자릿수에 걸친 값은 갈라 놓기만 해도 몇만 배가 된다
                if (
                    apart
                    and (times >= 5 or times <= 0.2)
                    and not (_count_decades(g) > 1.5 or _count_decades(rest) > 1.5)
                ):
                    summed = times > 1 and _is_sum_of_rest(df, c, d, k, dates)
                    one = {
                        "column": c,
                        "by": d,
                        "kind": format_as_text(k),
                        "times": times,
                        "rows": len(g),
                        "summed": summed,
                    }
                    if len(groups) > 2 or not any(o["column"] == c and o["by"] == d for o in out):
                        out.append(one)
    out.sort(key=lambda o: (not o["summed"], -max(o["times"], 1 / o["times"])))
    seen: dict[str, int] = {}
    for o in list(out):  # 항목이 여럿이면 가장 다른 둘만 말해도 그런 열인지 안다
        seen[o["column"]] = seen.get(o["column"], 0) + 1
        if seen[o["column"]] > 2:
            out.remove(o)
    return out[:5]


def _compare_shape(df: pd.DataFrame, c: str, d: str) -> dict[str, Any] | None:
    """한 종류의 값이 퍼진 모양은 나머지와 같고 크기만 다섯 배 넘게 다른지. 0 이 섞였거나 범위가 겹쳐도 알아본다."""
    v = df[c].astype(float).where(df[c] >= 0)
    known = v.notna() & df[d].notna()
    if known.sum() < 60 or (df[c].dropna() < 0).any():
        return None
    points = [0.1, 0.25, 0.5, 0.75, 0.9]
    for k, g in v[known].groupby(df[d][known]):
        rest = v[known & (df[d] != k)]
        a, b = g[g > 0], rest[rest > 0]
        if len(a) < 20 or len(b) < 20 or a.nunique() < 5 or abs((g > 0).mean() - (rest > 0).mean()) > 0.15:
            continue
        ratio = a.quantile(points).to_numpy() / b.quantile(points).to_numpy()
        times = float(np.median(ratio))
        if 0.2 < times < 5 or ratio.max() > 1.7 * ratio.min():
            continue
        if not any(abs(max(times, 1 / times) / u - 1) <= 0.1 for u in UNIT_TIMES):
            continue  # 전체 수리는 부분 수리의 8배 든다 — 흔한 단위 바꿈의 배수가 아니면 정말 큰 것일 수 있다
        # 나머지끼리 크기가 같아야 '한 종류만' 다른 것이다
        middle = b.groupby(df[d][b.index]).median()
        if len(middle) > 1 and middle.max() > 3 * middle.min():
            continue
        small, large = (a, b) if times < 1 else (b, a)
        share = bool(small.max() <= 1 and 1 < large.max() <= 100)
        return {
            "column": c,
            "by": d,
            "kind": format_as_text(k),
            "times": times,
            "rows": int(g.notna().sum()),
            "summed": False,
            "share": share,
        }
    return None


def _is_sum_of_rest(df: pd.DataFrame, c: str, d: str, k: Any, dates: list[str]) -> bool:
    """그 종류의 값이 같은 달(또는 날·해)의 나머지 줄을 더한 값과 같은지."""
    inside = df[d] == k
    for t in dates[:3]:
        for unit in ("M", "D", "Y"):
            when = convert_to_one_clock(df[t]).dt.to_period(unit)
            total = df[c][~inside].groupby(when[~inside]).sum()
            got, want = df[c][inside], when[inside].map(total)
            if len(got) >= 3 and np.isclose(got.astype(float), want.astype(float), rtol=1e-3).mean() >= HOLDS:
                return True
    return False


def _list_subject_columns(df: pd.DataFrame, columns: list[str], dates: list[str]) -> list[str]:
    """줄이 누구의 것인지 적은 열일 수 있는 것: 글자 열과 번호 열."""
    return [str(c) for c in df.columns if str(c) not in dates and (not is_number(df[c]) or str(c) not in columns)]


def find_one_far_apart(df: pd.DataFrame, columns: list[str], dates: list[str]) -> list[dict[str, Any]]:
    """여러 대상 가운데 하나만 값이 나머지와 몇 배로 동떨어진 곳(민원이 유독 잦은 한 곳)."""
    out = []
    for d in _list_subject_columns(df, columns, dates):
        codes, names = pd.factorize(df[d])
        size = np.bincount(codes[codes >= 0], minlength=len(names))
        many = np.flatnonzero(size >= 5)
        if not (FEW < len(names) <= 2000 and FEW < len(many)):  # 종류가 적은 열은 find_scale_by_kind 가 본다
            continue
        for c in list_number_columns(df, columns):
            by = df[c].groupby(codes)
            middle = by.median().reindex(many).dropna().sort_values()
            if len(middle) <= FEW or middle.iloc[0] < 0 or (by.nunique().reindex(middle.index) <= 1).mean() > 0.5:
                continue
            usual, top, second = float(middle.median()), float(middle.iloc[-1]), float(middle.iloc[-2])
            if usual <= 0 or top < 5 * usual or top < 3 * second:
                continue
            inside = codes == middle.index[-1]
            rest = df[c][~inside & (codes >= 0)].dropna()
            if df[c][inside].quantile(0.1) > rest.quantile(0.9) and _count_decades(rest) <= 1.5:
                same = next((o for o in out if np.array_equal(o["inside"], inside)), None)
                if same:  # 이름과 번호로 두 번 적힌 같은 곳, 함께 큰 다른 열
                    same["more"] += [c] * (c != same["column"] and c not in same["more"])
                    continue
                one = {
                    "column": c,
                    "by": d,
                    "kind": format_as_text(names[middle.index[-1]]),
                    "times": top / rest.median(),
                }
                out.append({**one, "rows": int(inside.sum()), "more": [], "inside": inside})
    return [{k: v for k, v in o.items() if k != "inside"} for o in out[:5]]


def find_steady_sums(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """더하면 줄마다 똑같은 수가 되는 열들(배합 비율 셋을 더하면 늘 100). 하나는 나머지로 정해진다."""
    names = [c for c in columns if is_number(df[c]) and df[c].nunique() > 2 and (df[c].dropna() >= 0).all()]
    # 거의 한 값뿐인 열끼리는 우연히 같은 합이 나온다. 거의 빈 열은 나머지 열의 줄까지 줄인다.
    # 거의 넣지 않는 재료(대부분 0)는 넓게 퍼진 열 둘과 함께일 때만 본다
    top = {c: df[c].value_counts(normalize=True) for c in names if df[c].notna().mean() >= HOLDS}
    names = [c for c, v in top.items() if v.iloc[0] < 0.8 or v.index[0] == 0 and v.iloc[0] < 0.95][:40]
    rare = {i for i, c in enumerate(names) if top[c].iloc[0] >= 0.8}
    full = df[names].dropna().astype(float)
    if len(names) < 2 or len(full) < ENOUGH:
        return []
    some = full.sample(min(len(full), 300), random_state=0).to_numpy()
    spread = some.std(axis=0)
    out: list[dict[str, Any]] = []
    # 나란히 적은 것이 보통이라 이어진 열은 길게, 떨어진 열은 셋까지 본다
    runs = [tuple(range(a, a + n)) for n in range(2, 13) for a in range(len(names) - n + 1)]
    for some_of in sorted({*runs, *combinations(range(len(names)), 2), *combinations(range(len(names)), 3)}, key=len):
        if any(set(x["at"]) <= set(some_of) for x in out) or rare and len(set(some_of) - rare) < 2:
            continue
        at = list(some_of)
        slack = 0.02 * spread[at].min()
        total = some[:, at].sum(axis=1)
        middle = float(np.median(total))
        if middle <= 0 or np.mean(np.abs(total - middle) <= max(slack, 1e-9)) < 0.95:
            continue
        every = np.abs(df[[names[i] for i in at]].astype(float).sum(axis=1, skipna=False).dropna() - middle)
        off = int((every > max(0.05 * spread[at].min(), 1e-9)).sum())
        if off <= 0.05 * len(every):
            out.append({"at": some_of, "columns": [names[i] for i in at], "total": middle, "off": off})
    return [{k: x[k] for k in ("columns", "total", "off")} for x in out[:5]]


def _is_count_like(column: pd.Series) -> bool:
    """값 종류가 적어도 센 값인가. 센 값은 1~3 에 몰리고 클수록 드물다. 1~5점 평점은 위쪽에 몰리거나 고르다."""
    v = column.value_counts()
    return len(v) >= 4 and v.index[0] <= 3 and v[v.index.max()] <= 0.2 * v.iloc[0]


def _has_regular_days_off(who: pd.Series, when: pd.Series) -> bool:
    """대상마다 한두 요일만 통째로 비어 있는 것이 보통인가(가게마다 쉬는 날)."""
    days = pd.crosstab(who, when.dt.dayofweek)
    if days.shape[1] < 5 or days.sum(axis=1).median() < 20:
        return False
    off = days.eq(0).sum(axis=1)  # 모두 쉬는 요일은 표에 아예 없다. 대상이 쉰 날로 세지 않는다
    return bool(off.between(1, 2).mean() >= 0.5)


def find_missing_zero_rows(df: pd.DataFrame, columns: list[str], dates: list[str]) -> dict[str, Any] | None:
    """대상마다 같은 간격으로 적은 표에서, 줄이 빠진 때가 있고 센 값에는 0 이 하나도 없는 곳.

    {"by", "date", "lost": 빠진 때, "all": 있어야 할 때, "columns": 0 이 없는 횟수 열}
    """
    counts = [c for c in columns if is_number(df[c]) and df[c].min() == 1 and (df[c].dropna() % 1 == 0).all()]
    counts = [c for c in counts if df[c].nunique() > FEW or _is_count_like(df[c])]
    counts = [c for c in counts if (df[c] == 1).mean() >= 0.05]
    for t in dates if counts else ():
        when = convert_to_one_clock(df[t])
        if when.isna().any() or not (when == when.dt.normalize()).all():
            continue
        days = np.sort(when.unique())
        gaps = np.diff(days).astype("timedelta64[D]").astype(int)
        months = when.dt.year * 12 + when.dt.month
        if len(days) >= 6 and months.nunique() == len(days) and when.dt.day.nunique() == 1:
            place = months
        elif (
            len(days) >= 10 and np.mean(gaps == (step := int(np.bincount(gaps).argmax()))) >= 0.7
        ):  # 평일만 적으면 0.8 에 못 미친다
            place = (when - when.min()).dt.days / step
            if (place % 1).any():
                continue
        else:
            continue
        for d in _list_subject_columns(df, columns, dates):
            by = place.groupby(df[d])
            n = by.size()
            # 아무도 적지 않은 때(모두 쉬는 일요일)는 빠진 것으로 세지 않는다
            seen = np.sort(place.unique())
            held = pd.Series(np.searchsorted(seen, by.max()) - np.searchsorted(seen, by.min()) + 1, index=n.index)
            if (
                len(n) < 3
                or n.median() < 8
                or df.duplicated([d, t]).mean() > 0.01
                or _has_regular_days_off(df[d], when)
            ):
                continue
            lost, in_order = float((held - by.nunique()).sum()), df.assign(**{t: when}).sort_values(t)
            # 대상마다 늘 같은 값, 날마다 모두 같은 값(몇째 달), 차례로 매긴 번호, 그날의 순위는 센 값이 아니다.
            # 0 이 이만큼 빠졌다면 1 도 그 절반쯤은 있어야 한다
            real = [
                c
                for c in counts
                if (df[c].groupby(df[d]).nunique() > 1).mean() >= 0.5
                and (df[c].groupby(df[t]).nunique() > 1).mean() >= 0.5
                and df.duplicated([t, c]).mean() >= 0.05
                and (df[c] == 1).mean() >= 0.5 * lost / held.sum()
                and not in_order[c].groupby(in_order[d]).apply(lambda s: s.is_monotonic_increasing).mean() > 0.5
            ]
            if real and lost >= 0.05 * held.sum():
                return {"by": d, "date": t, "lost": int(lost), "all": int(held.sum()), "columns": real}
    return None


def find_fixed_results(df: pd.DataFrame, target: str, columns: Iterable[str]) -> list[dict[str, Any]]:
    """숫자 열의 한 값(문 연 시간 0)에서만 결과가 늘 같다. 그 줄에서는 다른 결과가 나올 수 없었던 것일 수 있다."""
    y, out = df[target], []
    for c in columns:
        if c == target or not is_number(df[c]) or df[c].nunique() < 3:
            continue
        known = df[c].notna() & y.notna()
        s, result = df[c][known], y[known]
        each = result.groupby(s).agg(["nunique", "size", "first"])
        if (each["nunique"] == 1).mean() > 0.5:  # 값마다 결과가 하나뿐인 열이면 이 값만의 사정이 아니다
            continue
        found = []
        for value, one in each[(each["nunique"] == 1) & (each["size"] >= ENOUGH)].iterrows():
            rows, same = int(one["size"]), result == one["first"]
            rest = same[s != value]
            usual = float(rest.mean()) if len(rest) >= ENOUGH else 1.0
            if usual > 0.5 or usual**rows >= 1e-9:
                continue
            # 이웃한 값에서도 거의 그 결과면 값이 커질수록 결과가 굳어지는 것이다. 이 값만의 사정이 아니다
            away = (s - value).abs().where(s != value).nsmallest(max(ENOUGH, rows)).index
            if same[away].mean() <= 0.5:
                found.append({"column": c, "value": value, "rows": rows, "result": one["first"], "usual": usual})
        out += sorted(found, key=lambda x: -x["rows"])[:1]
    return out


def find_conflicting_answers(
    df: pd.DataFrame, target: str, keys: list[str], skip: Collection[str] = ()
) -> dict[str, Any] | None:
    """같은 대상의 같은 때를 두 번 적은 줄끼리 답이 다른가. {"groups", "differ", "alike": 나머지 열은 거의 같음}."""
    if target in keys or not set(keys) <= set(df.columns):
        return None
    again = df[df.duplicated(keys, keep=False) & df[keys].notna().all(axis=1)]
    each = again.groupby(keys, observed=True)
    kinds = each[target].nunique()
    differ = kinds.index[kinds > 1]
    if len(differ) < 3:
        return None
    rows = again[(each[target].transform("nunique") > 1).to_numpy()]
    # 줄마다 다른 번호와 결과 뒤에 적힌 열은 견주지 않는다
    rest = [c for c in df.columns if c not in {*keys, target, *skip} and df[c].nunique() < 0.95 * len(df)]
    same = [(rows.groupby(keys, observed=True)[c].nunique(dropna=False) <= 1).mean() for c in rest]
    return {"groups": len(kinds), "differ": len(differ), "alike": bool(same) and float(np.median(same)) >= 0.9}


def find_blanks_by_result(df: pd.DataFrame, target: str, columns: list[str]) -> list[dict[str, Any]]:
    """맞힐 값에 따라 빈칸의 비율이 크게 다른 열 — 빈칸이 우연이 아니라 결과의 흔적일 수 있다."""
    y = df[target]
    if is_number(y) and y.nunique() > FEW:
        cut = y.quantile(0.8)
        y = pd.Series(
            np.where(y > cut, f"{format_as_text(cut)} 보다 큼", f"{format_as_text(cut)} 이하"), index=y.index
        ).where(y.notna())
    names = [k for k, n in y.value_counts().items() if n >= ENOUGH][:FEW]
    out = []
    for c in columns:
        hole = df[c].isna()
        if c == target or not 0.03 <= hole.mean() <= 0.97 or len(names) < 2:
            continue
        share = hole.groupby(y).mean()[names]
        size = y.value_counts()[names]
        gap = float(share.max() - share.min())
        noise = float(np.sqrt(0.25 / size[share.idxmax()] + 0.25 / size[share.idxmin()]))
        if gap >= max(0.2, 5 * noise):
            most, least = share.idxmax(), share.idxmin()
            one = {"column": c, "most": format_as_text(most), "high": float(share.max())}
            out.append({**one, "least": format_as_text(least), "low": float(share.min())})
    return out


def find_repeated_in_group(df: pd.DataFrame, amounts: list[str], others: Iterable[str]) -> list[dict[str, Any]]:
    """같은 묶음의 줄마다 똑같이 되풀이된 숫자 열 — 그냥 더하면 줄 수만큼 여러 번 세어진다."""
    values = list_number_columns(df, amounts)
    out: list[dict[str, Any]] = []
    for key in others if values else ():
        size = df[key].value_counts()
        if len(size) <= FEW or (size >= 2).sum() < ENOUGH or (size >= 2).mean() < 0.3:
            continue
        inside = df[df[key].isin(size.index[size >= 2])]
        kinds = inside.groupby(key)[values].nunique()
        held = [c for c in values if c != key and (kinds[c] == 1).all()]
        if held:
            out.append({"by": key, "columns": held, "groups": int((size >= 2).sum())})
    return out[:3]


def find_unchanged_for_years(
    df: pd.DataFrame, amounts: list[str], others: Iterable[str], date: str
) -> list[dict[str, Any]]:
    """한 해가 넘도록 적힌 대상마다 한 번도 바뀌지 않은 숫자 열. 나이라면 자료를 뽑은 날의 것이다."""
    when = convert_to_one_clock(df[date])
    out: list[dict[str, Any]] = []
    for x in find_repeated_in_group(df, amounts, others):
        day = when.groupby(df[x["by"]])
        long = int(((day.max() - day.min()).dt.days >= 400).sum())
        if long >= ENOUGH:
            seen = {c for y in out for c in y["columns"]}
            out.append({"by": x["by"], "groups": long, "columns": [c for c in x["columns"] if c not in seen]})
    return [x for x in out if x["columns"]]


def find_dependent_columns(df: pd.DataFrame, value: str, columns: Iterable[str]) -> list[str]:
    """그 숫자에 따라 거의 정해지는 열 — 쌓인 이용액으로 매긴 회원 등급."""
    if not is_number(df[value]) and not is_date(df[value]):
        return []
    rank, out = df[value].rank(), []
    for c in columns:
        both = rank.notna() & df[c].notna()
        r, kinds = rank[both], df.loc[both, c]
        if len(r) < 5 * ENOUGH or r.var() == 0:
            continue
        if is_number(kinds) and kinds.nunique() > FEW:
            if abs(kinds.rank().corr(r)) >= 0.9:
                out.append(c)
        elif 2 <= kinds.nunique() <= FEW and r.groupby(kinds).transform("mean").var() >= 0.7 * r.var():
            out.append(c)
    return out


def find_changed_names(df: pd.DataFrame, columns: Iterable[str], date: str) -> list[dict[str, Any]]:
    """어느 날부터 있던 종류가 사라지고 없던 종류가 나타나는 열 — 이름을 바꾸거나 나눠 적었을 수 있다.

    [{"column", "gone": [사라진 종류], "new": [나타난 종류], "until", "since"}].
    드문 종류는 우연히 그럴 수 있어 보지 않는다.
    """
    when, out = convert_to_one_clock(df[date]), []
    for c in columns:
        if SEASON.search(c):  # 철은 때가 바뀌면 바뀐다. 이름을 바꾼 것이 아니다
            continue
        kinds = df[c].where(when.notna())
        if is_number(df[c]) and abs(kinds.corr(when.astype("int64").where(when.notna()), method="spearman")) >= 0.3:
            continue  # 해마다 자라는 나이처럼 때를 따라 커지는 수
        counts = kinds.value_counts()
        if not 2 <= len(counts) <= MANY_KINDS:
            continue
        span = when.groupby(kinds).agg(["min", "max"]).loc[counts.index]
        gone, new = [], []
        for k, (first, last) in span.iterrows():
            before, after = int((when < first).sum()), int((when > last).sum())
            here = int(when.between(first, last).sum())
            usual = counts[k] / here  # 이 종류가 나오던 동안의 몫. 이대로면 나머지 때에 몇 줄이 나와야 하나
            if usual * after >= SURELY and usual * before < SURELY:
                gone.append((k, last))
            elif usual * before >= SURELY and usual * after < SURELY:
                new.append((k, first))
        if not gone or not new:
            continue
        until, since = max(x[1] for x in gone), min(x[1] for x in new)
        apart = (since - until).days
        steady = len(counts) - len(gone) - len(new)
        if apart < 0 or apart > 0.1 * max(1, (when.max() - when.min()).days):
            continue
        if min((when <= until).sum(), (when >= since).sum()) < ENOUGH or not steady and is_number(df[c]):
            continue  # 해·차수처럼 때 그 자체를 적은 열
        out.append(
            {"column": c, "gone": [x[0] for x in gone], "new": [x[0] for x in new], "until": until, "since": since}
        )
    return out


def find_proportional_amounts(y: pd.Series, df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    """센 수가 그대로 비례해 커지는 양(지켜본 밤 수·시간·넓이). [{"column", "low", "high", "times"}].

    두 배 오래 지켜본 줄의 수가 두 배쯤이면, 많이 일어난 것인지 오래 본 것인지 그 수만으로는 모른다.
    """
    out = []
    y = pd.to_numeric(y, errors="coerce")
    for c in columns:
        x = df[c]
        both = x.notna() & y.notna()
        if c == y.name or not is_number(x) or is_date(x) or both.sum() < 100 or (x[both] <= 0).any():
            continue
        a, b = x[both].astype(float), y[both].astype(float)
        if a.corr(b) >= 0.95:  # 거의 그대로 따라가는 것은 지켜본 양이 아니라 결과를 달리 적은 것이다(캔 수와 판 무게)
            continue
        bins = a if a.nunique() <= 15 else pd.qcut(a, 8, duplicates="drop")
        means = (
            pd.DataFrame({"x": a, "y": b})
            .groupby(bins, observed=True)
            .agg(x=("x", "mean"), y=("y", "mean"), n=("y", "size"))
        )
        means = means[(means["n"] >= 10) & (means["y"] > 0)]
        if len(means) < 3 or means["x"].max() < 3 * means["x"].min():
            continue
        lx, ly, w = np.log(means["x"]), np.log(means["y"]), np.sqrt(means["n"])
        slope = np.polyfit(lx, ly, 1, w=w)[0]
        fit = float(np.corrcoef(lx, ly)[0, 1])
        if 0.75 <= slope <= 1.25 and fit >= 0.95:
            low, high = means.loc[means["x"].idxmin()], means.loc[means["x"].idxmax()]
            out.append(
                {
                    "column": c,
                    "slope": round(float(slope), 2),
                    "fit": round(fit, 3),
                    "low": (float(low["x"]), float(low["y"])),
                    "high": (float(high["x"]), float(high["y"])),
                }
            )
    return out


def find_revealing_values(df: pd.DataFrame, target: str, columns: Iterable[str]) -> list[dict[str, Any]]:
    """그 값 하나가 적힌 줄만 결과가 모두 같은 열 — 결과를 안 뒤에 고쳐 적은 값일 수 있다.

    [{"column", "value", "rows", "result", "usual": 나머지 줄에서 그 결과의 몫}].
    """
    y, out = df[target], []
    for c in columns:
        if c == target or is_date(df[c]) or is_number(df[c]) or not 3 <= df[c].nunique() <= MANY_KINDS:
            continue
        for value, mine in y.groupby(df[c]):
            mine = mine.dropna()
            if len(mine) < ENOUGH or mine.nunique() != 1:
                continue
            result = mine.iloc[0]
            rest = y[(df[c] != value) & df[c].notna() & y.notna()]
            usual = float((rest == result).mean())
            others = df.loc[rest.index, c]
            pure = (rest.groupby(others).nunique() == 1).mean()
            # 다른 값에서는 결과가 섞이는데 이 값만 모두 같다. 우연이면 거의 나오지 않는다
            if usual <= 0.5 and usual ** len(mine) < 1e-9 and pure <= 0.5:
                one = {"column": c, "value": value, "rows": len(mine), "result": result, "usual": usual}
                out.append(one)
    return out


def write_relation_notes(df: pd.DataFrame, dates: list[str], ids: set[str]) -> list[dict[str, Any]]:
    """열끼리·줄끼리 어긋난 곳을 글로. [{"code", "name", "text", "warn", "columns"}]. 값은 하나도 바꾸지 않는다.

    ids: 줄을 구별하는 번호 열. 크기에 뜻이 없어 양으로 견주지 않는다.
    """
    df = df.set_axis([str(c) for c in df.columns], axis=1)
    df = df.assign(**{c: convert_to_one_clock(df[c]) for c in dates if not is_date(df[c])})
    every = list(df.columns)
    amounts = [c for c in every if c not in dates and c not in ids]
    out: list[dict[str, Any]] = []

    def add_note(code: str, name: str, text: str, columns: list[str], warn: bool = True) -> None:
        out.append({"code": code, "name": name, "text": text, "warn": warn, "columns": columns})

    _note_broken_amounts(every, df, add_note, amounts, dates)
    _note_odd_writing(df, every, add_note, dates, amounts)
    for c in dates:
        if x := find_missing_days(df[c]):
            text = f"{x['from']} 부터 {x['to']} 까지 {x['days']}일 동안 적힌 줄이 하나도 없음"
            add_note("gap", f"{c} 에서 빠진 기간", text, [c])
            break
    else:
        times = [([c], df[c]) for c in dates]
        times += [apart] if (apart := read_year_and_month(df)) else []
        for names, when in times:
            if x := find_missing_periods(when):
                lost = ", ".join(x["names"][:6]) + (f" 외 {len(x['names']) - 6}번" if len(x["names"]) > 6 else "")
                add_note("gap", f"{', '.join(names)} 에서 빠진 기간", f"{lost} 에 적힌 줄이 하나도 없음", names)
                break
    for x in find_repeated_in_group(
        df, amounts, [c for c in every if c not in dates and not is_number(df[c]) or c in ids]
    ):
        text = f"{x['by']} 이(가) 같은 줄은 값도 모두 같음. 줄마다 더하면 같은 값을 여러 번 세게 됨"
        add_note("repeated", f"{', '.join(x['columns'][:4])} 의 되풀이", text, [x["columns"][0], x["by"]], False)
    whole = find_rising_columns(df, amounts, dates)
    for x in find_cumulative_columns(
        df, [c for c in amounts if c not in whole], dates, [c for c in every if c not in dates]
    ):
        text = f"{x['by']} 마다 {x['date']} 차례로 놓으면 커지기만 함."
        text += " 그때그때의 양이 아니라 계속 쌓인 양이거나 지난 시간일 수 있음"
        if x["again"]:
            names = ", ".join(map(str, x["again"][:5])) + (
                f" 외 {len(x['again']) - 5}개" if len(x["again"]) > 5 else ""
            )
            text += f". {names} 은(는) 중간에 0 가까이로 줄었다가 다시 쌓임"
        add_note("rising", f"{x['column']} 의 흐름", text, [x["column"], x["by"]], bool(x["again"]))
    for c in whole:
        back = len(
            find_counter_falls(
                df[c].to_numpy(dtype=float, na_value=np.nan)[convert_to_one_clock(df[dates[0]]).argsort(kind="stable")]
            )
        )
        text = f"{dates[0]} 차례로 놓으면 " + (
            f"커지다가 {back}번 0 가까이로 되돌아감. 쌓인 양인데 중간에 새로 센 것일 수 있어, 앞뒤를 빼서 쓰면 안 됨"
            if back
            else "커지기만 함. 그때의 양이 아니라 쌓인 양일 수 있음"
        )
        add_note("rising", f"{c} 의 흐름", text, [c], bool(back))
    return out


def _note_odd_writing(
    df: pd.DataFrame, every: list[str], add_note: Callable[..., None], dates: list[str], amounts: list[str]
) -> None:
    """번호 · 글자 · 시각을 적은 법이 다른 곳과 한 값에 몰린 곳을 적는다."""
    for x in find_two_spellings(df, every):
        one, other = x["example"]
        text = f"'{one}' 과(와) '{other}' 처럼 앞자리 0 만 다른 번호가 {x['pairs']:,}쌍. 같은 번호일 수 있음"
        add_note("spelling", f"{x['column']} 의 적는 법", text, [x["column"]])
    for x in find_shared_number(df, [c for c in every if c not in dates]):
        text = f"'{x['value']}' 만 {x['rows']:,}줄(둘째로 많은 번호는 {x['next']:,}줄). 한 대상이 아니라 "
        text += "번호가 없거나 모르는 줄을 모두 이 번호로 적었을 수 있음"
        add_note("one_number", f"{x['column']} 의 한 번호", text, [x["column"]])
    for x in find_rewritten_numbers(df, every):
        one, other = x["example"]
        text = f"'{one}' 이 있는데 '{other}' 처럼 끝에 '{x['mark'][0]}' 을(를) 덧붙인 번호가 따로 있음. "
        text += f"모두 {x['rows']:,}줄. 같은 것을 다시 적었거나 다시 잰 줄일 수 있음"
        add_note("again", f"{x['column']} 의 덧붙인 번호", text, [x["column"]])
    for x in find_split_numbers(df, every):
        one, two = x["example"]
        text = f"'{one}' 과(와) '{two}' 처럼 앞 번호가 같고 끝의 차례만 다른 줄이 {x['groups']:,}묶음"
        text += f"({x['rows']:,}줄) 있음. "
        text += "나머지는 모두 한 줄뿐이라, 한 가지 일을 여러 줄로 나눠 적은 것일 수 있음. "
        text += "그렇다면 양이나 금액은 그 줄들을 더해야 한 번의 값이 됨"
        add_note("in_parts", f"{x['column']} 의 나눠 적은 번호", text, [x["column"]])
    if x := find_short_last_period(df, amounts, dates):
        first = x["columns"][0]
        text = (
            f"마지막인 {x['last']} 의 {x['rows']:,}줄만 값이 유독 작음({first['column']} 가운데 값 {first['last']:g}, "
        )
        text += f"바로 앞 세 번은 {first['before']:g}). "
        if x["cut"]:
            text += f"'{x['cut']['column']}' 이(가) {x['cut']['day']} 이라, "
        text += "그 기간이 다 지나지 않아 일부만 센 값일 수 있음"
        names = [c["column"] for c in x["columns"]]
        add_note("short_last", f"{', '.join(names[:4])} 의 마지막 때", text, [names[0], x["date"]])
    for x in find_broken_letters(df, every):
        add_note(
            "letters",
            f"{x['column']} 의 깨진 글자",
            f"'{x['example']}' 처럼 깨진 글자가 {x['rows']:,}줄",
            [x["column"]],
        )
    for x in find_half_day_clock(df, every):
        text = "1시부터 12시까지만 있고 0시와 13시 이후가 한 줄도 없음. 오전인지 오후인지 적지 않은 시각이면 "
        text += "새벽·아침과 낮·저녁을 가를 수 없음"
        add_note("half_day", f"{x['column']} 의 오전·오후", text, [x["column"]])
    for x in find_lone_clock_time(df, every):
        text = f"{x['value']} 만 {x['rows']:,}줄이고 앞뒤 두 시간 안에 다른 시각이 하나도 없음. "
        text += "시각을 모르거나 적지 않은 줄에 저절로 들어간 값일 수 있음"
        add_note("lone_clock", f"{x['column']} 의 한 시각", text, [x["column"]])
    for x in find_joined_values(df, every):
        text = f"'{x['example']}' 처럼 따로도 적히는 값({', '.join(x['parts'][:3])})을 한 칸에 함께 적은 줄이 "
        text += f"{x['rows']:,}줄. 여럿을 합쳐 적은 줄이면 하나만 적은 줄과 그대로 견줄 수 없음"
        add_note("joined_values", f"{x['column']} 에 함께 적은 값", text, [x["column"]])
    for x in find_date_piles(df, dates):
        text = f"{x['value']} 만 {x['rows']:,}줄(둘째로 많은 날은 {x['next']:,}줄). "
        text += "모르는 날짜를 정해 둔 날로 적었거나, 밀린 것을 그날 한꺼번에 몰아 적었을 수 있음"
        add_note("date_pile", f"{x['column']} 의 한 날짜", text, [x["column"]])


def _note_broken_amounts(
    every: list[str], df: pd.DataFrame, add_note: Callable[..., None], amounts: list[str], dates: list[str]
) -> None:
    """적힌 꼴과 계산이 어긋난 양을 적는다."""
    for c in every:
        if text := explain_unread_dates(df[c]):
            add_note("unread_date", f"{c} 의 날짜", text, [c])
        elif text := explain_written_amounts(df[c]):
            add_note("amount_words", f"{c} 의 숫자", text, [c])
        elif x := explain_written_form(df[c]):
            add_note(x["code"], f"{c}: {x['name']}", x["text"], [c], x.get("warn", True))
    for x in find_broken_sums(df, amounts):
        made = (" + " if x["how"] == "sum" else " × ").join(x["parts"])
        text = f"대부분의 줄에서 {made} = {x['total']} 인데, {x['rows']:,}줄은 맞지 않음"
        add_note("sums", f"{x['total']} 의 계산", text, [x["total"], *x["parts"]])
    for x in find_state_breaks(df, every):
        parts = [f"{x['by']} 이(가) {', '.join(x['full'][:3])} 인데 비어 있는 줄 {x['missing']:,}줄"] * bool(
            x["missing"]
        )
        parts += [f"{', '.join(x['empty'][:3])} 인데 적혀 있는 줄 {x['extra']:,}줄"] * bool(x["extra"])
        add_note("state", f"{x['column']} 와(과) {x['by']}", "서로 어긋남: " + ", ".join(parts), [x["column"], x["by"]])
    for x in find_signs_by_kind(df, amounts):
        text = (
            f"{x['by']} 이(가) {x['kind']} 인 {x['rows']:,}줄만 모두 음수. 부호를 떼면 나머지와 같은 범위라, "
            "그곳만 부호를 달리 적은 것으로 보임"
        )
        add_note("sign_by_kind", f"{x['column']} 의 부호", text, [x["column"], x["by"]])
    for x in find_scale_by_kind(df, amounts, dates):
        times = f"{x['times']:,.0f}배로 큼" if x["times"] > 1 else f"{1 / x['times']:,.0f}분의 1로 작음"
        why = (
            "같은 기간의 나머지 줄을 더한 값과 같아, 합계 줄이 섞인 것으로 보임"
            if x["summed"]
            else "그 종류만의 사정이거나, 단위나 재는 대상이 다를 수 있음"
        )
        if x.get("share"):
            why = (
                "한쪽은 전체를 1 로(0.25), 다른 쪽은 100 으로(25) 보고 적은 비율로 보임. 한 단위로 맞춰야 견줄 수 있음"
            )
        text = f"{x['by']} 이(가) {x['kind']} 인 {x['rows']:,}줄만 나머지의 {times}. {why}"
        # 상자크기·품목처럼 원래 크기가 다른 종류면 적기만 한다. 적는 사람·곳이 다르면 단위가 다를 수 있다
        doubt = bool(x["summed"] or not SORT_OF.search(x["by"]))
        add_note("scale", f"{x['column']} 의 크기", text, [x["column"], x["by"]], doubt)
    for x in find_one_far_apart(df, amounts, dates):
        text = f"{x['by']} 이(가) {x['kind']} 인 {x['rows']:,}줄만 가운데 값이 나머지의 {x['times']:,.0f}배쯤. "
        text += f"{', '.join(x['more'][:4])} 도 이곳만 큼. " if x["more"] else ""
        text += "이곳만의 사정이거나, 단위가 다르거나, 합계를 적은 줄일 수 있음"
        add_note("one_far", f"{x['column']} 이(가) 유독 큰 곳", text, [x["column"], x["by"]])
    for x in find_steady_sums(df, amounts):
        text = f"더하면 {'거의 모든 줄에서' if x['off'] else '모든 줄에서'} {x['total']:g}. "
        text += "하나는 나머지로 저절로 정해져, 함께 쓰면 같은 정보를 겹쳐 쓰게 됨"
        text += f". 맞지 않는 줄 {x['off']:,}줄" if x["off"] else ""
        add_note("steady", f"{' + '.join(x['columns'])}", text, x["columns"])
    if x := find_missing_zero_rows(df, amounts, dates):
        text = f"{x['by']} 마다 {x['date']} 을(를) 차례로 놓으면 있어야 할 {x['all']:,}번 가운데 "
        text += f"{x['lost']:,}번의 줄이 없고, "
        text += f"{', '.join(x['columns'][:3])} 에는 0 이 하나도 없음. "
        text += "0 인 때는 줄을 적지 않았거나, 쉬었거나, 빠뜨린 것일 수 있음"
        add_note(
            "no_zero", f"{', '.join(x['columns'][:3])} 이(가) 0 인 때", text, [x["columns"][0], x["by"], x["date"]]
        )
