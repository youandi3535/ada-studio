"""시간이 지나며 값의 모양이 크게 달라진 열."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.date_and_number_patterns import is_broken


def find_drift(
    df: pd.DataFrame, time: pd.Series, columns: list[str], target: str | None = None, limit: float = 0.25
) -> list[dict[str, Any]]:
    """시간 앞 40% 와 뒤 40% 에서 모양이 크게 달라진 열. [{"column", "psi", "repeats", "target"}], 큰 것부터.

    repeats=True 는 오르내림이 되풀이되어(계절) 한 방향의 변화라고 말하기 어려운 열이다.
    """
    when = time.to_numpy()
    rows = np.flatnonzero(~pd.isna(when))
    rows = rows[np.argsort(when[rows], kind="stable")]
    if len(rows) < 100:
        return []
    rows = rows[np.linspace(0, len(rows) - 1, min(len(rows), 20000)).astype(int)]  # 순서대로 고르게 뽑는다
    n = len(rows)
    blocks = min(20, n // 25)
    block = np.arange(n) * blocks // n
    early, late = np.arange(n) < 0.4 * n, np.arange(n) >= 0.6 * n
    out = []
    for c in [*columns, *([target] if target and target not in columns else [])]:
        s = df[c].iloc[rows]
        bins, k = _split_into_bins(s)
        if k < 2 or (is_number(s) or is_date(s)) and _is_following_order(s):
            continue
        whole = ~is_broken(s).to_numpy()  # 깨진 글자가 어느 때에만 있으면 값이 달라진 것처럼 보인다
        if (whole & early).sum() < 20 or (whole & late).sum() < 20:
            continue
        p = np.bincount(bins[early & whole], minlength=k) / (early & whole).sum()
        q = np.bincount(bins[late & whole], minlength=k) / (late & whole).sum()
        p, q = (np.maximum(v, 0.5 / early.sum()) for v in (p, q))
        psi = float(((p - q) * np.log(p / q)).sum())
        if psi < limit + chi2.ppf(0.999, k - 1) * 2 / early.sum():
            continue
        share = np.zeros((blocks, k))
        np.add.at(share, (block[whole], bins[whole]), 1)
        share /= np.maximum(share.sum(axis=1, keepdims=True), 1)
        out.append(
            {
                "column": c,
                "psi": round(psi, 2),
                "repeats": _measure_one_way_change(share, n) < 0.5,
                "target": c == target,
            }
        )
    return sorted(out, key=lambda e: (not e["target"], e["repeats"], -e["psi"]))


def is_counting_up(df: pd.DataFrame, time: pd.Series, column: str) -> bool:
    """대상마다 때를 따라 줄지 않고 커지는 수(몇 번째 치료). 뒤로 갈수록 큰 것이 당연해 '달라졌다'고 하지 않는다."""
    if not is_number(df[column]):
        return False
    ordered = df.assign(_when=time)[df[column].notna() & time.notna()].sort_values("_when", kind="stable")
    for key in df.columns:
        if key == column or is_date(df[key]) or not 20 <= df[key].nunique() < 0.8 * len(df):
            continue
        step = ordered.groupby(key, sort=False)[column].diff().dropna()
        if len(step) >= 50 and (step >= 0).mean() >= 0.98 and (step > 0).mean() >= 0.5:
            return True
    return False


def _split_into_bins(s: pd.Series) -> tuple[np.ndarray, int]:
    """분포를 견줄 칸 — 숫자는 분위수 10칸, 글자는 흔한 값 9개와 나머지, 빈 값은 따로 한 칸."""
    if (is_number(s) or is_date(s)) and s.nunique() > 10:
        v = s.to_numpy(dtype="datetime64[ns]").astype(float) if is_date(s) else s.to_numpy(float, na_value=np.nan)
        cuts = np.unique(np.nanquantile(v[np.isfinite(v)], np.arange(1, 10) / 10))
        bins = np.searchsorted(cuts, v, side="right")
    else:
        codes = pd.factorize(s)[0]
        size = np.bincount(codes[codes >= 0]) if (codes >= 0).any() else np.zeros(1, dtype=int)
        place = np.full(len(size), 9)
        order = np.argsort(-size, kind="stable")[:9]
        place[order] = np.arange(len(order))
        bins = place[np.maximum(codes, 0)]
    bins = np.where(s.isna().to_numpy(), 10, bins)
    _, bins = np.unique(bins, return_inverse=True)
    return bins, int(bins.max()) + 1


def _is_following_order(s: pd.Series) -> bool:
    """시간과 함께 커지기만 하는 열(연번·연도·누적)은 변화로 세지 않는다."""
    v = s.dropna().to_numpy()
    v = v.astype("datetime64[ns]").astype(float) if is_date(s) else v.astype(float)
    up = np.diff(v[np.isfinite(v)])
    return len(up) > 0 and bool((up >= 0).mean() > 0.995 or (up <= 0).mean() > 0.995)


def _measure_one_way_change(share: np.ndarray, n: int) -> float:
    """구간별 분포의 움직임 가운데 '한 번 옮겨 감'(계단이나 비탈)으로 설명되는 비율."""
    middle, b = share.mean(axis=0), len(share)
    x = share - middle
    noise = (b - 1) * float(1 - (middle**2).sum()) * b / n  # 구간마다 행이 적어 생기는 흔들림은 뺀다
    whole = max(float((x**2).sum()) - noise, 1e-9)
    slope = np.linspace(-1, 1, b)
    best = float((slope @ x) @ (slope @ x) / (slope @ slope))
    for cut in range(2, b - 1):
        step = np.where(np.arange(b) < cut, -(b - cut) / b, cut / b)
        best = max(best, float((step @ x) @ (step @ x) / (step @ step)))
    return best / whole
