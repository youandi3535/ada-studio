"""표 구조 검사 — 한 행이 무엇인지, 행들이 서로 독립인지."""

from __future__ import annotations

import re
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


def find_entities(df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None) -> list[dict[str, Any]]:
    """같은 대상(사람·설비·매장)이 여러 행에 걸쳐 반복되는 열."""
    n = len(df)
    usable = [c for c in columns if c["role"] == "input" and c["name"] != target]
    codes = {c["name"]: pd.factorize(df[c["name"]])[0] for c in usable}
    has_row_id = any(c["role"] == "id" for c in columns)
    found: list[dict[str, Any]] = []
    for col in usable:
        name, k = col["name"], col["n_unique"]
        named = bool(ENTITY_NAME.search(name)) and name.lower() != "no"  # 'no' 는 낱말일 수도 있다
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
        if strong or named:
            found.append({"column": name, "count": k, "fixed": fixed, "named": named, "sure": strong or not has_row_id})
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


def find_grid(df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None) -> tuple[str, str] | None:
    """지역 x 월 처럼 두 항목의 모든 조합이 한 번씩만 나오는 표(집계표에 흔하다)."""
    n = len(df)
    cats = [
        c for c in columns
        if c["role"] == "input" and c["name"] != target and 2 < c["n_unique"] < n / 2
        and (c["kind"] == "category" or (c["kind"] == "number" and not has_decimals(df[c["name"]])))
    ]  # fmt: skip
    for i, p in enumerate(cats):
        for q in cats[i + 1 :]:
            if p["n_unique"] * q["n_unique"] == n and not df.duplicated([p["name"], q["name"]]).any():
                return p["name"], q["name"]
    return None


def find_year_columns(columns: list[dict[str, Any]]) -> list[str]:
    names = [c["name"] for c in columns if re.fullmatch(r"(?:19|20)\d\d년?", c["name"])]
    return names if len(names) >= 3 else []


def find_unlabeled_totals(df: pd.DataFrame) -> list[int]:
    """이름표 없는 합계 행 — 바로 앞 연속 3행 이상의 합과 숫자 열 두 개 이상이 동시에 같다."""
    if len(df) > 3000:
        return []
    nums: list[str] = []
    for c in df.columns:
        if len(nums) < 8 and is_number(df[c]) and df[c].nunique() > 20:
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
    return out


def _rows_equal_to_sum(values: np.ndarray) -> list[int]:
    cum = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    median = np.median(values, axis=0)
    out = []
    for i in range(3, len(values)):
        if (values[i] > 2 * median).sum() < 2:
            continue
        hit = np.isclose(cum[i] - cum[: i - 2], values[i], rtol=1e-9, atol=1e-6) & (values[i] > 2 * median)
        if (hit.sum(axis=1) >= 2).any():
            out.append(i)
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
