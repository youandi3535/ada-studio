"""뜻으로 보아 한 줄에 있을 수 없는 것. 뜻은 AI 가 가리고, 그런 줄이 있는지는 여기서 센다.

- 함께 있을 수 없는 짝(남자 · 임신)
- 어떤 수의 일부인데 그 수보다 큰 것(합격자 수 > 응시자 수)
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from itertools import permutations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.rule_violations import get_number_columns, make_violation, spread_to_all_rows

FILLED = "적혀 있음"
_MOST_COLUMNS = 24
_BY_CHANCE = 0.6  # 두 값이 서로 상관없을 때 만날 줄 수의 이만큼을 넘으면, 실제로는 잘 만나는 짝이다(공휴일 · 비 예보)
_LEAST, _MOST = 3, 0.15  # 이보다 많으면 어쩌다 잘못 적은 것이 아니라 AI 가 뜻을 잘못 안 것이다

_MOST_OVER = 0.08


def list_values_to_pair(df: pd.DataFrame, columns: list[str]) -> dict[str, list[Any]]:
    """{열: 짝지어 볼 값}. 몇 가지 종류뿐인 열은 그 값, 일부 줄에만 적힌 열은 '적혀 있음'."""
    out: dict[str, list[Any]] = {}
    for c in columns:
        if is_date(df[c]):
            continue
        kinds = df[c].nunique()
        if 2 <= kinds <= 8 and not (is_number(df[c]) and kinds > 2):
            out[c] = list(df[c].value_counts().index)
        elif 0.03 <= df[c].isna().mean() <= 0.97 or is_number(df[c]) and 0.05 <= (df[c] == 0).mean() <= 0.95:
            out[c] = [FILLED]
    return dict(list(out.items())[:_MOST_COLUMNS])


def _find_value_rows(s: pd.Series, value: Any) -> np.ndarray:
    if value is not FILLED:
        return (s == value).to_numpy(dtype=bool, na_value=False)
    there = s.notna()
    return (there & (s != 0) if is_number(s) else there).to_numpy(dtype=bool)


def read_pairs(
    df: pd.DataFrame,
    said: Any,
    values: dict[str, list[Any]],
    show: Callable[[str, Any], str],
    skip: Collection[str] = (),
) -> list[dict[str, Any]]:
    """AI 가 적은 [[열, 값, 열, 값], …] 가운데 표에 실제로 몇 줄 있는 것. 값은 화면에 보이는 글자로 적혀 온다."""
    out: list[dict[str, Any]] = []
    for one in said if isinstance(said, list) else []:
        if not isinstance(one, list) or len(one) != 4 or one[0] == one[2]:
            continue
        pair = []
        for c, told in (one[:2], one[2:]):
            if c in values and c not in skip:
                pair += [(c, v) for v in values[c] if str(told).strip() == (FILLED if v is FILLED else show(c, v))][:1]
        if len(pair) < 2:
            continue
        first, second = (_find_value_rows(df[c], v) for c, v in pair)
        both, fewer = first & second, min(first.sum(), second.sum())
        if not _LEAST <= both.sum() <= _MOST * max(first.sum(), second.sum()) or fewer < 20:
            continue
        if both.sum() > _BY_CHANCE * first.sum() * second.sum() / len(df):
            continue
        if any({c for c, _ in pair} == set(x["columns"]) for x in out):
            continue
        out.append(
            {**make_violation([pair[0][0], pair[1][0]], "never", both, ""), "pair": pair, "rows": int(both.sum())}
        )
    return out


def find_usually_smaller(df: pd.DataFrame, columns: list[str], most: int = 4) -> list[dict[str, Any]]:
    """거의 늘 작은데 몇 줄만 더 큰 두 수. 일부라서 작은지, 그저 보통 작은지는 뜻을 알아야 가린다."""
    out, v = [], get_number_columns(df, columns, kinds=2, most=_MOST_COLUMNS)
    for a, b in permutations(v, 2):
        rows = np.flatnonzero((v[a] >= 0) & (v[b] >= 0))
        x, y = v[a][rows], v[b][rows]
        if len(rows) < 100 or not (x > 0).any() or not (y > 0).any():
            continue
        wrong = x > y
        if not _LEAST <= wrong.sum() <= _MOST_OVER * len(rows):
            continue
        by_chance = (np.random.default_rng(0).permutation(x) > y).mean()
        if by_chance < max(0.02, 1.5 * wrong.mean()) or np.median(y[y > 0]) > 50 * np.median(x[x > 0]):
            continue
        one = make_violation([a, b], "part_over", spread_to_all_rows(rows, wrong, len(df)), "", 1 - wrong.mean())
        out.append({**one, "rows": int(wrong.sum()), "rate": wrong.mean() / by_chance})
    return sorted(out, key=lambda x: x["rate"])[:most]
