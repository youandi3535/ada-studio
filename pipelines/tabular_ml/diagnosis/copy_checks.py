"""같은 내용이 두 번 든 행과 열 — 똑같은 행, 소수점 아래만 다른 행, 내용이 같은 열.

값 종류가 적어 우연히 겹친 것은 복사로 세지 않는다. 정해진 씨앗으로만 뽑으므로 같은 표면 언제나 같은 답이 나온다.
"""

from __future__ import annotations

from collections.abc import Collection
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import poisson

from pipelines.tabular_ml.diagnosis.calculation_cache import cache_by_content
from pipelines.tabular_ml.diagnosis.column_checks import has_decimals, is_number


@cache_by_content
def find_copies(df: pd.DataFrame, ignore: Collection[str]) -> dict[str, Any] | None:
    """복사된 행을 찾는다. 겹친 행이 하나도 없으면 None.

    돌려주는 것: rows(지워도 되는 행의 자리), same(똑같은 행 수), near(소수점 아래만 다른 행 수),
    by_chance(값 종류가 적어 우연히 겹친 것으로 보이는 행 수).
    ignore: 번호나 이어 붙인 시트 이름처럼, 달라도 같은 행으로 볼 열.
    """
    columns = [c for c in df.columns if c not in ignore]
    if not columns or len(df) < 2:
        return None
    # 내용이 같은 열(구매 횟수와 구매량 = 횟수 x 250)은 하나만 본다. 둘 다 세면 우연히 겹친 행이 복사로 보인다
    again = {c for group in find_same_columns(df, columns) for c in group[1:]}
    columns = [c for c in columns if c not in again]
    codes = encode_columns(df, columns)
    same = _find_same_rows(df, columns, codes)
    near = _find_near_rows(df, columns, codes)
    twice = 0 if len(same) else len(df) - len(np.unique(encode_rows(codes)))
    if not len(same) and not len(near) and not twice:
        return None
    return {"rows": np.union1d(same, near).astype(int), "same": len(same),
            "near": len(np.setdiff1d(near, same)), "by_chance": twice}  # fmt: skip


def find_same_columns(df: pd.DataFrame, columns: list[str]) -> list[list[str]]:
    """내용이 같은 열의 묶음 — 값이 같거나, 이름만 바꾼 것(남→M)이거나, 단위만 바꾼 것(kg→g)."""
    n = len(df)
    if n < 20:
        return []
    group: dict[str, list[str]] = {}
    by_codes: dict[int, str] = {}
    whole = []
    for c in columns:
        codes = pd.factorize(df[c])[0]
        kinds = int(codes.max()) + 1
        if kinds < 2:
            continue
        if is_number(df[c]) and kinds > 10:
            whole.append(c)
        if kinds > 0.5 * n:  # 값이 거의 다 다르면 '짝이 하나씩'이라는 사실은 뜻이 없다 — 값 그대로 견준다
            key = hash((True, pd.util.hash_array(df[c].astype(str).to_numpy(dtype=object)).tobytes()))
        else:
            key = hash((False, codes.tobytes()))
        group.setdefault(by_codes.setdefault(key, c), []).append(c)
    for a, b in _find_proportional_pairs(df, whole):
        one, two = (next(g for g in group.values() if c in g) for c in (a, b))
        if one is not two:
            one.extend(two)
            two.clear()
    return [g for g in group.values() if len(g) > 1]


def _find_proportional_pairs(df: pd.DataFrame, names: list[str]) -> list[tuple[str, str]]:
    """한쪽에 일정한 수를 곱하고 더하면 다른 쪽이 되는 숫자 열의 짝."""
    if len(names) < 2:
        return []
    part = df[names].iloc[:: max(1, len(df) // 2000)].astype(float).replace([np.inf, -np.inf], np.nan)
    x = part.fillna(part.median()).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        close = np.abs(np.corrcoef(x, rowvar=False)) > 0.999
    out = []
    for i, j in zip(*np.nonzero(np.triu(close, 1)), strict=True):
        a, b = (df[names[k]].to_numpy(dtype=float, na_value=np.nan) for k in (i, j))
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 20 or ok.sum() < 0.98 * max(np.isfinite(a).sum(), np.isfinite(b).sum()):
            continue
        slope, start = np.polyfit(a[ok], b[ok], 1)
        off = np.abs(b[ok] - slope * a[ok] - start)
        if np.quantile(off, 0.99) <= 0.005 * b[ok].std():  # 반올림한 만큼만 다르다
            out.append((names[i], names[j]))
    return out


# ---------------------------------------------------------------------------
# 똑같은 행
# ---------------------------------------------------------------------------
def encode_columns(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """열마다 값을 0,1,2… 번호로 바꾼 표(열 x 행). 빈 값은 -1. copies 와 hidden_entity 가 함께 쓴다."""
    return np.stack([pd.factorize(df[c])[0].astype(np.int32) for c in columns])


def encode_rows(codes: np.ndarray) -> np.ndarray:
    """행마다 숫자 하나 — 모든 열이 같은 행끼리만 같다."""
    total = np.zeros(codes.shape[1], dtype=np.uint64)
    for i, c in enumerate(codes):
        total += mix_column_codes(c, i)
    return total


def mix_column_codes(codes: np.ndarray, column: int) -> np.ndarray:
    """열 하나의 번호를 흩뜨린 64비트 값. 더하고 뺄 수 있어 '이 열만 뺀 행'의 값을 바로 얻는다."""
    z = (codes.astype(np.int64) + 2).astype(np.uint64) + np.uint64((column + 1) << 33)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def count_pairs(h: np.ndarray) -> int:
    """값이 같은 행 쌍의 수."""
    s = np.sort(h)
    edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    size = np.diff(edges)
    return int((size * (size - 1) // 2).sum())


def _count_chance_pairs(codes: np.ndarray, mixed: list[np.ndarray], total: np.ndarray) -> tuple[int, float]:
    """(모든 열이 같은 쌍, 그중 우연으로 설명되는 쌍).

    우연이면 (i 만 다른 쌍)x(j 만 다른 쌍)/(i,j 만 다른 쌍) 만큼은 모든 열이 같아진다. 복사는 이 값을 키우지 못한다.
    """
    n, same = len(total), count_pairs(total)
    only = [count_pairs(total - m) - same for m in mixed]
    top = sorted(range(len(mixed)), key=lambda i: -only[i])[:6]
    chance = 0.0
    for i in top:
        size = np.bincount(codes[i] + 1).astype(float)
        p = float((size * (size - 1)).sum() / max(n * (n - 1.0), 1))
        chance = max(chance, only[i] * p / max(1 - p, 1e-9))
    for i, j in combinations(top, 2):
        if only[i] and only[j]:
            both = count_pairs(total - mixed[i] - mixed[j]) - same - only[i] - only[j]
            chance = max(chance, only[i] * only[j] / (both + 1))
    return same, chance


def _find_same_rows(df: pd.DataFrame, columns: list[str], codes: np.ndarray) -> np.ndarray:
    """똑같은 행이 우연히 겹친 것보다 훨씬 많으면, 먼저 나온 것만 남기고 지울 행의 자리."""
    n, none = len(df), np.zeros(0, dtype=int)
    total = encode_rows(codes)
    _, first, group, size = np.unique(total, return_index=True, return_inverse=True, return_counts=True)
    again = np.flatnonzero(size > 1)
    if not len(again):
        return none
    # 흔한 값만 모인 행(모두 3점, 모두 0)은 몇 번을 겹쳐도 복사의 근거가 아니다 — 뺀 나머지로만 따진다
    plain = again[_measure_rarity(df[columns], codes, first[again]) <= np.log(n) + 1]
    keep = ~np.isin(group, plain)
    if len(plain) == len(again):
        return none
    codes = codes[:, keep]
    same, chance = _count_chance_pairs(codes, [mix_column_codes(c, i) for i, c in enumerate(codes)], total[keep])
    if same <= 3 * chance or poisson.sf(same - 1, 1.5 * chance + 0.05) > 1e-3:
        return none
    extra = keep & (first[group] != np.arange(n))
    return np.flatnonzero(extra)


def _measure_rarity(d: pd.DataFrame, codes: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """행마다 값 조합이 얼마나 드문지(-로그 확률의 합). 한 행에서 되풀이되는 같은 값은 한 번만 센다."""
    n = len(d)
    values = np.empty((len(rows), len(codes)), dtype=np.uint64)
    rare = np.empty((len(rows), len(codes)))
    for i, c in enumerate(d.columns):
        s = d[c].iloc[rows]
        if is_number(s):
            values[:, i] = (s.to_numpy(dtype=float, na_value=np.nan) + 0.0).view(np.uint64)
        else:
            values[:, i] = pd.util.hash_array(s.astype(str).to_numpy(dtype=object))
        values[codes[i][rows] < 0, i] = 1
        rare[:, i] = -np.log(np.bincount(codes[i] + 1)[codes[i][rows] + 1] / n)
    order = np.argsort(values, axis=1, kind="stable")
    v, r = np.take_along_axis(values, order, 1), np.take_along_axis(rare, order, 1)
    best_len, best_cut = np.ones(len(rows), dtype=int), np.zeros(len(rows))
    run_len, run_sum, run_max = np.ones(len(rows), dtype=int), r[:, 0].copy(), r[:, 0].copy()
    for j in range(1, v.shape[1] + 1):
        if j < v.shape[1]:
            same = v[:, j] == v[:, j - 1]
        else:
            same = np.zeros(len(rows), dtype=bool)
        done = ~same & (run_len > best_len)
        best_len[done], best_cut[done] = run_len[done], (run_sum - run_max)[done]
        if j < v.shape[1]:
            run_len = np.where(same, run_len + 1, 1)
            run_sum = np.where(same, run_sum + r[:, j], r[:, j])
            run_max = np.where(same, np.maximum(run_max, r[:, j]), r[:, j])
    return rare.sum(axis=1) - best_cut


# ---------------------------------------------------------------------------
# 조금 다른 행
# ---------------------------------------------------------------------------
def _find_near_rows(df: pd.DataFrame, columns: list[str], codes: np.ndarray) -> np.ndarray:
    """소수점 아래만 조금 다른 복제에서, 먼저 나온 것만 남기고 지울 행의 자리.

    종류를 적은 열은 모두 같고 재어 적은 열만 아주 조금 다른 짝을 센다. 간격을 좁혀도 짝이 줄지 않으면 복제다 —
    우연히 닮은 짝은 간격을 좁힌 만큼(열 수의 거듭제곱으로) 줄어든다.
    """
    none = np.zeros(0, dtype=int)
    measured = [i for i, c in enumerate(columns) if is_number(df[c]) and _is_measured(df[c])]
    if len(measured) < 2 or len(df) < 50:
        return none
    _, rows = np.unique(encode_rows(codes), return_index=True)  # 똑같은 행은 따로 셌다
    rows.sort()
    values, units = zip(
        *(_scale_to_unit(df[columns[i]].to_numpy(dtype=float, na_value=np.nan)[rows]) for i in measured), strict=True
    )
    x, blank = np.column_stack(values), np.isnan(np.column_stack(values))
    same_kind = [c[rows] for i, c in enumerate(codes) if i not in measured]
    kind = np.unique(encode_rows(np.vstack([*same_kind, *blank.T.astype(np.int32)])), return_inverse=True)[1]
    x = np.where(blank, 0.0, x)
    look = sorted(range(x.shape[1]), key=lambda i: units[i])[:6]  # 가장 잘게 적은 열부터 여섯 개로 찾는다
    tree = cKDTree(np.column_stack([x[:, look], kind * 10.0]))
    count = (tree.count_neighbors(tree, _NEAR, p=np.inf) - len(x)) // 2
    if not count[0] and not count[-1]:
        return none
    reach = np.array(_NEAR) + max(units[i] for i in look) / 2
    # 우연한 짝은 간격을 2배로 하면 적어도 2배가 된다. 넓힐 때 새로 생긴 짝에서, 좁은 간격에 있을 우연한 짝 수를 셈한다
    chance = [min((count[j] - count[k]) / (reach[j] / reach[k] - 1) for j in range(k + 1, len(_NEAR)))
              for k in range(len(_NEAR) - 2)]  # fmt: skip
    enough = max(5, 0.01 * len(x))
    good = [k for k, by in enumerate(chance) if enough <= count[k] <= 2 * len(x) and by <= 0.2 * count[k]]
    if not good:
        return none
    a, b = tree.query_pairs(_NEAR[good[-1]], p=np.inf, output_type="ndarray").T
    ok = (np.abs(x[a] - x[b]) <= 3 * _NEAR[good[-1]]).all(axis=1) & ((x[a] != x[b]).sum(axis=1) >= 2)
    if ok.sum() < enough:
        return none
    graph = coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(len(x), len(x)))
    group = connected_components(graph, directed=False)[1]
    if np.bincount(group).max() > 10:  # 한 행의 복제가 아니라, 값이 원래 몇 군데에 몰려 있다
        return none
    keep = np.unique(group, return_index=True)[1]
    return np.sort(rows[np.setdiff1d(np.arange(len(x)), keep)])


_NEAR = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]  # 짝을 셀 간격 — 표준편차를 1로 본 크기


def _is_measured(s: pd.Series) -> bool:
    """재어 적은 값인지(키·금액). 나이·개수처럼 종류가 적은 정수는 글자처럼 그대로 견준다."""
    if has_decimals(s):
        return s.nunique() > 20
    kinds = s.nunique()
    return kinds > 300 and s.max() - s.min() + 1 > 1.2 * kinds  # 1, 2, 3 … 으로 이어지는 것은 번호다


def _scale_to_unit(v: np.ndarray) -> tuple[np.ndarray, float]:
    """(퍼진 폭을 1로 맞춘 값, 그 크기로 본 적는 단위)."""
    v = np.where(np.isfinite(v), v, np.nan)
    seen = np.unique(v[~np.isnan(v)])
    low, mid, high = np.quantile(v[~np.isnan(v)], [0.05, 0.5, 0.95])
    if seen[0] > 0 and high - mid > 3 * (mid - low):  # 한쪽으로 길게 늘어진 금액·농도는 비율로 잰다
        v, seen = np.log(v), np.log(seen)
        low, high = np.log(low), np.log(high)
    width = (high - low) / 3.3 or 1.0
    return (v - seen[0]) / width, float(np.quantile(np.diff(seen), 0.1)) / width


def measure_correlation(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else 0.0


TWIN_CORR = 0.99  # 두 숫자 열이 이만큼 함께 움직이면 같은 양을 다른 단위·다른 이름으로 적은 것으로 본다
_MOST_TWIN_COLUMNS = 100


def find_twins(df: pd.DataFrame, columns: list[str]) -> list[list[Any]]:
    """거의 같은 양을 적은 숫자 열의 짝 [[열, 열, 상관]] — 발전량과 정산금처럼 한쪽이 다른 쪽의 몇 배쯤인 것.

    예측할 열이 이런 짝의 한쪽이면, 어느 쪽이 알고 싶은 결과인지는 값만으로 정할 수 없다.
    """
    numbers = [c for c in columns if c in df and is_number(df[c]) and df[c].nunique() > 10][:_MOST_TWIN_COLUMNS]
    if len(numbers) < 2 or len(df) < 20:
        return []
    corr = df[numbers].astype(float).replace([np.inf, -np.inf], np.nan).corr(min_periods=20).abs().to_numpy()
    out = []
    for i, j in zip(*np.triu_indices(len(numbers), 1), strict=True):
        if corr[i, j] >= TWIN_CORR:
            out.append([numbers[i], numbers[j], round(float(corr[i, j]), 3)])
    return out[:10]
