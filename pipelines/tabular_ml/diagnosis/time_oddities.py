"""줄을 때의 차례로 이어 보아야 드러나는 것 — 한 줄씩 밀린 기록, 바뀐 간격, 겹친 기간, 이웃과 동떨어진 값, 틀어진 시계.

값은 하나도 바꾸지 않는다.
"""

from __future__ import annotations

from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.rule_violations import convert_to_minutes, get_number_columns, make_violation
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text

LEAST = 20


def _list_date_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [c for c in columns if is_date(df[c])]


def _find_shifted_columns(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """두 열이 같은 줄에서 맞다가, 어느 줄부터는 바로 앞(뒤) 줄과 맞는다."""
    out, v = [], get_number_columns(df, columns)
    for a, b in combinations(v, 2):
        x, y = v[a], v[b]
        here = x == y
        if not 0.05 <= here.mean() <= 0.97:
            continue
        for step, side in ((1, "앞"), (-1, "뒤")):
            next_to = np.zeros(len(x), bool)
            if step == 1:
                next_to[1:] = y[1:] == x[:-1]
            else:
                next_to[:-1] = y[:-1] == x[1:]
            only = next_to & ~here
            if only.sum() < LEAST or only.sum() < 0.8 * (~here).sum():
                continue
            at = np.flatnonzero(only)
            text = (
                f"{at[0] + 1:,}번째 줄부터 '{b}' 이(가) 같은 줄의 '{a}' 과(와) 맞지 않고 바로 {side} 줄과 맞음"
                f"({len(at):,}줄). 한 열만 한 줄씩 밀려 적혔을 수 있음"
            )
            out.append(make_violation([b, a], "slipped", only, text))
            break
    return out


def find_copied_from_next(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """다음 줄의 값을 미리 적어 둔 열. 그 줄의 일이 벌어질 때는 아직 없는 값이다."""
    out, v = [], get_number_columns(df, columns)
    for a, b in permutations(v, 2):
        x, y = v[a][1:], v[b][:-1]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 100 or (x[ok] == y[ok]).mean() < 0.95 or (v[a] == v[b]).mean() > 0.5:
            continue
        text = f"'{b}' 은(는) 바로 다음 줄의 '{a}' 을(를) 미리 적은 값임. 그 줄의 일이 벌어질 때는 아직 모르는 값임"
        out.append({"column": b, "of": a, "text": text})
    return out


def _find_interval_changes(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """일정한 간격으로 적던 것이 어느 때부터 다른 간격이 된다."""
    out = []
    for c in _list_date_columns(df, columns):
        t = df[c].dropna()
        if len(t) < 100 or not t.is_monotonic_increasing or t.duplicated().mean() > 0.02:
            continue
        gap = t.diff().dt.total_seconds().to_numpy()[1:] / 3600
        usual = pd.Series(gap).round(3).value_counts(normalize=True)
        if len(usual) < 2 or usual.iloc[:2].sum() < 0.95 or usual.iloc[1] < 0.05:
            continue
        first_gap = usual.index[0]
        is_first = np.isclose(gap, first_gap, atol=0.001)
        if np.abs(np.diff(is_first.astype(int))).sum() > 4:  # 번갈아 나오는 간격(평일과 주말)은 바뀐 것이 아니다
            continue
        cut = int(np.flatnonzero(np.diff(is_first.astype(int)))[0]) + 1
        before, after = gap[cut - 1], gap[cut]
        mask = np.zeros(len(df), bool)
        mask[t.index[cut:]] = True
        text = (
            f"'{c}' 의 간격이 {cut + 1:,}번째 줄부터 {before:,.4g}시간마다에서 {after:,.4g}시간마다로 바뀜. "
            "줄 수로 평균 내면 촘촘히 적은 기간이 더 많이 세어짐"
        )
        out.append(make_violation([c], "steps_changed", mask, text))
    return out


def _find_overlapping_periods(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """같은 자리에서 앞의 것이 끝나기 전에 다음 것이 시작된다."""
    out, days = [], _list_date_columns(df, columns)
    for a, b in permutations(days, 2):
        ok = (df[a].notna() & df[b].notna()).to_numpy()
        if ok.sum() < 100 or (df[a][ok] <= df[b][ok]).mean() < 0.97 or (df[a][ok] == df[b][ok]).mean() > 0.5:
            continue
        if ((df[a][ok].dt.normalize() == df[a][ok]).mean()) > 0.9:  # 날짜만 적었으면 같은 날 이어진 것과 가를 수 없다
            continue
        for by in columns:
            if by in days or is_number(df[by]) and (df[by] % 1 != 0).any() or not 2 <= df[by].nunique() <= len(df) / 4:
                continue
            d = df.loc[ok, [by, a, b]].dropna().sort_values([by, a], kind="stable")
            same = (d[by] == d[by].shift()).to_numpy()
            early = same & (d[a] < d[b].shift()).to_numpy()
            if same.sum() < 100 or not 3 <= early.sum() <= 0.08 * same.sum():
                continue
            mixed = d.assign(**{by: np.random.default_rng(0).permutation(d[by].to_numpy())}).sort_values([by, a])
            chance = ((mixed[by] == mixed[by].shift()) & (mixed[a] < mixed[b].shift())).sum()
            if chance < 3 * early.sum():  # 아무렇게나 나눠도 겹치지 않으면 자리와 상관없는 일이다
                continue
            mask = np.zeros(len(df), bool)
            mask[d.index[early]] = True
            text = (
                f"같은 '{by}' 에서 앞의 '{b}' 이(가) 되기 전에 다음 '{a}' 이(가) 시작된 줄이 {int(early.sum()):,}줄 "
                "있음. 같은 자리의 기간이 서로 겹쳐, 끝난 때나 자리를 잘못 적었을 수 있음"
            )
            out.append(make_violation([b, a, by], "overlap", mask, text))
            break
    return out


def _find_neighbor_outliers(df: pd.DataFrame, columns: list[str], order: np.ndarray) -> list[dict[str, Any]]:
    """천천히 변하는 값이 몇 줄에서만 앞뒤 줄과 뚝 떨어져 있다. 전체 범위 안이라 한 열만 보면 멀쩡하다."""
    out = []
    for c, v in get_number_columns(df, columns).items():
        x = pd.Series(v[order])
        if x.isna().mean() > 0.05 or len(x) < 200:
            continue
        around = x.rolling(9, center=True, min_periods=5).median()
        gap = (x - around).abs().to_numpy()
        usual = 1.4826 * np.nanmedian(gap)
        if usual == 0 or usual > 0.15 * float(x.std()):  # 이웃끼리 비슷하게 이어지는 열만 본다
            continue
        far = gap > max(12 * usual, 0.5 * float(x.std()))
        # 앞뒤가 서로 비슷한데 그 줄만 다를 때만 튄 것이다. 값이 옮겨 가는 길목이면 앞뒤도 다르다
        sides = (x.shift(1) - x.shift(-1)).abs().to_numpy()
        far &= sides < 0.25 * gap
        rest = x[~far].dropna()
        if far.any():  # 전체 범위를 벗어난 값은 한 열만 보아도 드러난다. 여기서는 범위 안에서 튄 것만 말한다
            far &= x.between(rest.quantile(0.02), rest.quantile(0.98)).to_numpy()
        calm = x.mask(far)
        if calm.corr(calm.shift(1)) < 0.9:  # 앞뒤 줄이 서로 닮은 열이라야 차츰 변하는 값이다
            continue
        if not 3 <= far.sum() <= 0.03 * len(x) or (far & np.roll(far, 1)).sum() > 0.3 * far.sum():
            continue
        mask = np.zeros(len(df), bool)
        mask[order[far]] = True
        text = (
            f"'{c}' 은(는) 차츰 변하는 값인데 {int(far.sum()):,}줄만 앞뒤 줄과 동떨어져 튐. 전체 범위 안이라 한 열만 "
            "보면 멀쩡해 보이지만, 순간적으로 잘못 잰 값일 수 있음"
        )
        out.append(make_violation([c], "jump", mask, text))
    return out


def _find_shifted_clocks(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """다른 곳은 낮에만 적히는데 한 곳만 하루의 다른 때에 적힌다. 시계가 틀어져 있을 수 있다."""
    out, clocks = [], {}
    for c in columns:
        if is_date(df[c]):
            minutes = (df[c].dt.hour * 60 + df[c].dt.minute).to_numpy(dtype=float)
        else:
            minutes = None if is_number(df[c]) else convert_to_minutes(df[c])
        if minutes is not None and np.nanstd(minutes) > 0:
            clocks[c] = minutes
    kinds = [c for c in columns if not is_date(df[c]) and not is_number(df[c]) and 3 <= df[c].nunique() <= 30]
    for c, m in clocks.items():
        for by in (x for x in kinds if x not in clocks and convert_to_minutes(df[x]) is None):
            code, names = pd.factorize(df[by])
            use = np.isfinite(m) & (code >= 0)
            for k in range(len(names)):
                mine, rest = m[use & (code == k)], m[use & (code != k)]
                if len(mine) < LEAST or len(rest) < 3 * LEAST:
                    continue
                low, high = np.quantile(rest, [0.01, 0.99])
                if high - low > 960 or ((mine >= low) & (mine <= high)).mean() > 0.35:
                    continue
                turned = (mine + 720) % 1440  # 12시간 돌리면 나머지와 겹치는지
                half = ((turned >= low) & (turned <= high)).mean() > 0.9
                here = use & (code == k)
                span = f"{int(low) // 60}시~{int(high) // 60}시"
                text = (
                    f"'{by}' 이(가) {format_as_text(names[k])} 인 {len(mine):,}줄만 '{c}' 이(가) 다른 시간대에 "
                    "몰려 있음"
                    f"(나머지는 {span}). "
                    + ("12시간을 돌리면 나머지와 같아져 " if half else "")
                    + "그곳의 시계가 틀어졌을 수 있음"
                )
                out.append(make_violation([c, by], "clock", here, text))
    return out


def _find_days_from_fixed_date(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """날짜와 더하면 늘 같은 날이 되는 날수. 표를 뽑은 날에서 거꾸로 센 값이라 날짜와 같은 내용이다."""
    out = []
    for c in columns:
        if is_date(df[c]) or not is_number(df[c]) or df[c].nunique() < 20 or (df[c].dropna() % 1 != 0).any():
            continue
        for d in _list_date_columns(df, columns):
            ok = df[c].notna() & df[d].notna()
            if ok.sum() < 100 or df[c][ok].abs().max() > 40_000:
                continue
            end = df[d][ok].dt.normalize() + pd.to_timedelta(df[c][ok].astype(float), "D")
            top = end.value_counts(normalize=True)
            if top.iloc[0] < 0.95:
                continue
            text = (
                f"'{c}' 은(는) {top.index[0]:%Y-%m-%d} 에서 '{d}' 을(를) 뺀 날수임. 날짜와 같은 내용이고, "
                "표를 뽑은 날이 바뀌면 값도 달라짐"
            )
            out.append(make_violation([c, d], "from_day", ok.to_numpy(), text))
    return out


def find_time_oddities(df: pd.DataFrame, columns: list[str], order: np.ndarray) -> list[dict[str, Any]]:
    """column_pair_oddities 의 약속과 같은 꼴로 돌려준다. order: 때의 차례로 줄을 세운 자리."""
    return [
        *_find_shifted_columns(df, columns),
        *_find_interval_changes(df, columns),
        *_find_overlapping_periods(df, columns),
        *_find_neighbor_outliers(df, columns, order),
        *_find_shifted_clocks(df, columns),
        *_find_days_from_fixed_date(df, columns),
    ]
