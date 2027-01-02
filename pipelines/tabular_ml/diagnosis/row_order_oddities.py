"""줄의 차례로 보아야 드러나는 것 — 번호가 다시 시작하거나 빠짐, 연도가 튐, 쌓이던 값이 0 으로 감, 복사한 구간.

줄은 적힌 차례 그대로 본다. 날짜 열이 있는데 차례대로가 아니면 날짜 차례로 놓고 본다. 값은 하나도 바꾸지 않는다.
"""

from __future__ import annotations

from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.rule_violations import get_number_columns, make_violation, spread_to_all_rows
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text

_RUN = 8  # 이만큼 이어서 같아야 되풀이로 본다
_YEAR = 86_400_000_000_000 * 365  # 한 해를 나노초로


def sort_by_time(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """때의 차례로 놓은 줄 번호. 날짜가 없거나 이미 차례대로면 적힌 그대로다."""
    dates = [c for c in columns if is_date(df[c]) and df[c].notna().mean() > 0.95]
    if not dates:
        return np.arange(len(df))
    t = df[dates[0]]
    if (t.diff().dropna() >= pd.Timedelta(0)).mean() > 0.95:
        return np.arange(len(df))
    return t.reset_index(drop=True).sort_values(kind="stable").index.to_numpy()


def _find_broken_numbering(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """하나씩 느는 번호가 중간에 1 로 돌아가거나, 군데군데 비었다."""
    out, n = [], len(df)
    for c in columns:
        if not is_number(df[c]) or df[c].isna().any() or df[c].nunique() < 0.3 * n:
            continue
        v = df[c].to_numpy(dtype=float)
        step = np.diff(v)
        if (v % 1 != 0).any() or (step == 1).mean() < 0.9:
            continue
        again = np.flatnonzero((step < 0) & (v[1:] <= 1)) + 1
        if 1 <= len(again) <= 5:
            here = np.arange(n) >= again[0]
            text = (
                f"'{c}' 은(는) 하나씩 느는 번호인데 {', '.join(f'{i + 1:,}' for i in again)}번째 줄에서 "
                "다시 1 부터 시작함. 두 자료를 이어 붙였을 수 있고, 같은 번호가 서로 다른 줄에 겹침"
            )
            out.append(make_violation([c], "restart", here, text))
        gap = np.flatnonzero(step > 1) + 1
        missing = int((step[gap - 1] - 1).sum()) if len(gap) else 0
        if len(gap) and missing >= 3 and not len(again):
            big = gap[np.argmax(step[gap - 1])]
            text = (
                f"'{c}' 은(는) 하나씩 느는 번호인데 {len(gap):,}곳에서 건너뛰어 빠진 번호가 {missing:,}개임"
                f"(가장 큰 곳은 {format_as_text(v[big - 1])} 다음이 {format_as_text(v[big])}). 지웠거나 빠진 "
                "기록이 있을 수 있음"
            )
            out.append(make_violation([c], "gaps", spread_to_all_rows(gap, np.ones(len(gap), bool), n), text))
    return out


def _find_wrong_years(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """날짜 차례로 적힌 표에서 몇 줄만 앞뒤 줄과 한 해쯤 떨어져 있다."""
    out, n = [], len(df)
    for c in (c for c in columns if is_date(df[c])):
        rows = np.flatnonzero(df[c].notna())
        if len(rows) < 100:
            continue
        t = pd.Series(df[c].iloc[rows].astype("int64").to_numpy(dtype=float))
        around = t.rolling(15, center=True, min_periods=5).median()
        off = ((t - around) / _YEAR).to_numpy()
        far = np.abs(off) > 0.8
        near = np.abs(off[~far]) < 0.1  # 나머지 줄은 앞뒤와 가까워야 차례대로 적힌 표다
        if not 1 <= far.sum() <= 0.05 * len(rows) or near.mean() < 0.95:
            continue
        if (np.abs(off[far] - np.round(off[far])) < 0.12).mean() < 0.8:
            continue
        i = int(rows[far][0])
        text = (
            f"줄 차례로 보면 '{c}' 의 {int(far.sum()):,}줄만 앞뒤 줄과 1년쯤 떨어져 있음"
            f"({i + 1:,}번째 줄 {df[c].iloc[i]:%Y-%m-%d}, 앞뒤는 "
            f"{pd.Timestamp(int(around[np.flatnonzero(far)[0]])):%Y-%m} 무렵). 연도를 잘못 적었을 수 있음"
        )
        out.append(make_violation([c], "year", spread_to_all_rows(rows, far, n), text))
    return out


def find_counter_falls(v: np.ndarray) -> np.ndarray:
    """차례로 놓은 값이 쌓이기만 하다가 0 가까이로 돌아간 자리. 쌓이는 값이 아니면 비어 있다."""
    step = np.diff(v)
    down = np.flatnonzero(step < 0)
    if len(v) < 100 or not 1 <= len(down) <= 5 or len(np.unique(v)) < 0.3 * len(v):
        return np.array([], dtype=int)
    # 바로 앞보다 크게 줄어야 한다. 조금 줄어든 것은 잘못 적은 것이지 처음부터 다시 센 것이 아니다
    return down[v[down + 1] <= 0.2 * v[down]] + 1


def _find_counter_resets(df: pd.DataFrame, columns: list[str], order: np.ndarray) -> list[dict[str, Any]]:
    out = []
    for c, v in get_number_columns(df, columns).items():
        rows = order[np.isfinite(v[order])]
        at = find_counter_falls(v[rows])
        # 1 로 돌아간 번호는 _numbering 이 말한다
        if not len(at) or (np.diff(v[rows]) == 1).mean() > 0.9:
            continue
        i = at[0]
        text = (
            f"차례로 놓으면 '{c}' 은(는) 커지기만 하다가 {len(at)}번 0 가까이로 되돌아감"
            f"({format_as_text(v[rows][i - 1])} 다음이 {format_as_text(v[rows][i])}). 기계를 바꿨거나 새로 "
            "세기 시작했을 수 있어, "
            "앞뒤를 빼서 쓰면 안 됨"
        )
        here = np.zeros(len(df), bool)
        here[rows[at[0] :]] = True
        out.append(make_violation([c], "reset", here, text))
    return out


def _find_broken_chain(df: pd.DataFrame, columns: list[str], order: np.ndarray) -> list[dict[str, Any]]:
    """앞 줄의 끝 값이 다음 줄의 시작 값이 되는 두 열인데 몇 군데가 끊긴다."""
    out, v = [], get_number_columns(df, columns)
    owners = [c for c in columns if not is_date(df[c]) and not is_number(df[c]) and 2 <= df[c].nunique() <= len(df) / 5]
    ways = [(None, order, np.ones(len(order) - 1, bool))]
    for by in owners[:4]:
        rows = order[np.argsort(pd.factorize(df[by])[0][order], kind="stable")]
        who = pd.factorize(df[by])[0][rows]
        ways.append((by, rows, who[1:] == who[:-1]))
    for a, b in permutations(v, 2):
        for by, rows, same in ways:
            start, end = v[a][rows[1:]], v[b][rows[:-1]]
            if np.nanmean(np.abs(start[:3000] - end[:3000]) <= 1e-6) < 0.3:  # 처음 몇 줄만 보아도 이어지는 열이 아니다
                continue
            use = same & np.isfinite(start) & np.isfinite(end)
            if use.sum() < 100:
                continue
            cut = use & (np.abs(start - end) > 1e-6)
            if not 2 <= cut.sum() <= 0.1 * use.sum() or (v[a] == v[b]).mean() > 0.2:
                continue
            i = int(np.flatnonzero(cut)[0])
            whose = f"'{by}' 마다 " if by else ""
            text = (
                f"{whose}앞 줄의 '{b}' 이(가) 다음 줄의 '{a}' 로 이어지는데 {int(cut.sum()):,}곳에서 끊김"
                f"(예: {format_as_text(end[i])} 다음이 {format_as_text(start[i])}). 그 사이의 기록이 빠졌을 수 있음"
            )
            here = np.zeros(len(df), bool)
            here[rows[1:][cut]] = True
            out.append(make_violation([a, b], "chain", here, text, 1 - cut.sum() / use.sum()))
            break
    return out


def _find_lost_decimals(df: pd.DataFrame, columns: list[str], order: np.ndarray) -> list[dict[str, Any]]:
    """소수점 아래까지 적던 값이 어느 줄부터(또는 어느 줄까지) 정수로만 적혀 있다."""
    out = []
    for c, v in get_number_columns(df, columns).items():
        rows = order[np.isfinite(v[order])]
        part = (np.abs(v[rows] - np.round(v[rows])) > 1e-9).astype(int)
        n = len(part)
        if n < 200 or not 0.2 <= part.mean() <= 0.9:
            continue
        for back in (False, True):
            p = part[::-1] if back else part
            last = int(np.flatnonzero(p)[-1]) + 1  # 이 뒤로는 소수가 하나도 없다
            if n - last < max(60, 0.05 * n) or p[:last].mean() < 0.7:
                continue
            tail = rows[::-1][last:] if back else rows[last:]
            here = np.zeros(len(df), bool)
            here[tail] = True
            at = f"{n - last:,}번째 줄까지" if back else f"{last + 1:,}번째 줄부터"
            text = (
                f"'{c}' 은(는) 차례로 놓으면 {at} {len(tail):,}줄이 정수로만 적혀 있고 나머지는 소수점 아래까지 적혀 "
                "있음. 재는 기계나 적는 방식이 바뀌어 덜 정밀해졌을 수 있음"
            )
            out.append(make_violation([c], "exact", here, text))
            break
    return out


def _find_copied_runs(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """이어진 여러 줄의 두 값이 다른 곳의 이어진 줄과 차례까지 똑같다."""
    v, n, best = get_number_columns(df, columns, most=10), len(df), None
    # 줄마다 커지는 번호나 멈춘 값은 되풀이로 보이지 않게 뺀다
    v = {c: x for c, x in v.items() if (np.diff(x) == 0).mean() < 0.2}
    if n < 3 * _RUN:
        return []
    for a, b in combinations(v, 2):
        key = pd.factorize(pd.MultiIndex.from_arrays([v[a], v[b]]))[0]
        if key.max() + 1 < 60:  # 가짓수가 적으면 여덟 줄이 우연히 같을 수 있다
            continue
        mix = np.random.default_rng(0).integers(1, 2**62, key.max() + 1, dtype=np.uint64)[key]
        run = np.zeros(n - _RUN + 1, dtype=np.uint64)
        for i in range(_RUN):  # 이어진 여덟 줄을 수 하나로 줄인다
            run = run * np.uint64(1_000_003) + mix[i : i + len(run)]
        order = np.argsort(run, kind="stable")
        same = run[order][1:] == run[order][:-1]
        if not 0 < same.sum() <= 0.5 * n:
            continue
        lag = np.zeros(len(run), dtype=np.int64)
        lag[order[1:][same]] = (order[1:] - order[:-1])[same]
        start = np.flatnonzero(np.append(True, np.diff(lag) != 0))
        size = np.where(lag[start] > 0, np.diff(np.append(start, len(run))) + _RUN - 1, 0)
        i = int(np.argmax(size))
        at = int(start[i])
        # 날마다 같은 차례로 적는 표는 여기저기서 되풀이된다. 한 구간만 되풀이되어야 복사한 것이다
        if same.sum() > 1.5 * size[i]:
            continue
        if size[i] < 10 or lag[at] < size[i] or len(np.unique(key[at : at + size[i]])) < 5:
            continue
        if best is None or size[i] > best[0]:
            best = int(size[i]), at, int(lag[at]), a, b
    if not best:
        return []
    size, at, lag, a, b = best
    here = np.zeros(n, bool)
    here[at : at + size] = True
    text = (
        f"{at + 1:,}~{at + size:,}번째 줄의 '{a}', '{b}' 이(가) {at - lag + 1:,}~{at - lag + size:,}번째 줄과 차례까지 "
        f"똑같음({size:,}줄). 앞의 값을 복사해 채운 구간일 수 있음"
    )
    return [make_violation([a, b], "copied", here, text)]


def _find_late_second_dates(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """보통 며칠 안에 적는 두 번째 날짜가 몇 줄만 한참 뒤다."""
    out = []
    for a, b in permutations((c for c in columns if is_date(df[c])), 2):
        gap = (df[b] - df[a]).dt.total_seconds().to_numpy() / 86400
        rows = np.flatnonzero(np.isfinite(gap))
        if len(rows) < 100 or (gap[rows] < 0).mean() > 0.02:
            continue
        usual = float(np.quantile(gap[rows], 0.9))
        far = gap[rows] > max(5 * (usual + 1), 30)
        if not 3 <= far.sum() <= 0.08 * len(rows):
            continue
        text = (
            f"'{b}' 은(는) 보통 '{a}' 에서 {usual:,.0f}일 안인데 {int(far.sum()):,}줄만 "
            f"{gap[rows][far].min():,.0f}일 넘게 지나 적힘(가장 늦은 것은 {gap[rows].max():,.0f}일 뒤). "
            "한참 뒤에 기억으로 적었을 수 있음"
        )
        out.append(make_violation([b, a], "long_after", spread_to_all_rows(rows, far, len(df)), text))
    return out


def find_order_oddities(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """column_pair_oddities 의 약속과 같은 꼴로 돌려준다."""
    order = sort_by_time(df, columns)
    return [
        *_find_broken_numbering(df, columns),
        *_find_wrong_years(df, columns),
        *_find_counter_resets(df, columns, order),
        *_find_broken_chain(df, columns, order),
        *_find_lost_decimals(df, columns, order),
        *_find_copied_runs(df, columns),
        *_find_late_second_dates(df, columns),
    ]
