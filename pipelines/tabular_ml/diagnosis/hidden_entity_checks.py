"""대상 번호가 없는데도 같은 사람·설비가 되풀이되는지 — 떨어져서 나와도 찾는다."""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from pipelines.tabular_ml.diagnosis.column_checks import has_decimals, is_number
from pipelines.tabular_ml.diagnosis.copy_checks import (
    count_pairs,
    encode_columns,
    measure_correlation,
    mix_column_codes,
)


def find_running_entity(df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None) -> dict[str, Any] | None:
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


_WITH_TURN = re.compile(r"(.*\d.*?)[-_./ ](\d{1,3})\Z")
_DAY = re.compile(r"(?:19|20)\d\d[-/.]?\d\d[-/.]?\d\d")


def find_numbered_turns(df: pd.DataFrame, columns: list[dict[str, Any]]) -> dict[str, Any] | None:
    """번호 열이 'S01_1, S01_2 …' 처럼 '대상 번호 + 몇 번째'로 적혔는지. {"columns", "count"} 또는 None."""
    for c in columns:
        if c["role"] != "id" or c["kind"] == "number":
            continue
        parts = df[c["name"]].dropna().astype(str).str.extract(_WITH_TURN).dropna()
        if len(parts) < 0.95 * len(df) or parts[0].str.contains(_DAY).mean() > 0.5:  # 날짜 + 그날의 일련번호
            continue
        turns = parts[1].astype(int).groupby(parts[0]).agg(["size", "min", "max"])
        restart = (turns["min"] <= 1) & (turns["max"] <= 2 * turns["size"])  # 대상마다 1 부터 다시 센다
        if 10 <= len(turns) <= len(df) / 2 and restart.mean() >= 0.8:
            return {"columns": [c["name"]], "count": len(turns)}
    return None


def find_scattered_entity(df: pd.DataFrame, columns: list[str], look: int = 30) -> dict[str, Any] | None:
    """번호 없이 되풀이되는 대상. {"columns": 고정된 열, "count": 대상 수, "kind", "key"} 또는 None.

    kind: 'entity' = 사람·설비 같은 대상 / 'attributes' = 열끼리 서로 정해지는 제품 속성.
    key: 혼자서 나머지를 정하는 열.
    두 열이 같은 행끼리 다른 열도 유난히 자주 같은 조합에서 출발해, 함께 고정되는 열을 하나씩 더한다.
    """
    n, width = len(df), len(columns)
    if n < 60 or width < 4:
        return None
    codes = encode_columns(df, columns)
    codes = codes[:, np.random.default_rng(0).permutation(n)]  # 이웃한 행끼리 닮은 것에 속지 않게 섞는다
    kinds = np.array([int(c.max()) + 1 for c in codes])
    base = np.array([float(((np.bincount(c + 1) / n) ** 2).sum()) for c in codes])
    usable = np.flatnonzero((kinds >= 2) & (kinds <= n / 2) & (base < 0.9))
    if len(usable) < 3:
        return None
    mixed = {int(i): mix_column_codes(codes[i], int(i)) for i in usable}
    table = codes.T.copy()

    def measure_agreement(h: np.ndarray, pairs: int = 3000) -> tuple[np.ndarray, int]:
        """h 가 같은 행 쌍에서 열마다 값이 같은 정도(우연 0, 언제나 1)와 쌍의 수."""
        every = max(1, n // (2 * pairs))
        row = np.flatnonzero(h % np.uint64(every) == 0) if every > 1 else np.arange(n)
        row = row[np.argsort(h[row], kind="stable")][: 4 * pairs]
        hit = np.flatnonzero(h[row[1:]] == h[row[:-1]])[:pairs]
        if len(hit) < 20:
            return np.zeros(width), 0
        same = (table[row[hit]] == table[row[hit + 1]]).mean(axis=0)
        return (same - base) / np.maximum(1 - base, 1e-9), len(hit)

    varied = [int(i) for i in usable[np.argsort(base[usable], kind="stable")][:look]]
    alone = {i: measure_agreement(mixed[i])[0] for i in mixed}
    starts = []
    for a, b in combinations(varied, 2):
        if alone[a][b] > 0.9 or alone[b][a] > 0.9:
            continue
        lift, m = measure_agreement(mixed[a] + mixed[b], 2000)
        if m < 20:
            continue
        gain = lift - np.maximum(alone[a], alone[b])
        gain[[a, b]] = 0
        gain[base > 0.9] = 0
        starts.append((float(np.sort(gain)[-2:].sum()) - 4 / np.sqrt(m), a, b))
    tried: set[frozenset[int]] = set()
    for _, a, b in sorted(starts, reverse=True)[: 10 if n <= 20000 else 5]:
        group = _grow_fixed_columns([a, b], measure_agreement, alone, mixed, base)
        if frozenset(group) in tried:
            continue
        tried.add(frozenset(group))
        found = _judge_entity(df, columns, codes, mixed, group, base)
        if found:
            return found
    return None


def _grow_fixed_columns(group: list[int], agree: Any, alone: dict[int, np.ndarray], mixed: dict[int, np.ndarray],
          base: np.ndarray) -> list[int]:  # fmt: skip
    """함께 고정되는 열을 가장 뚜렷한 것부터 더한다."""
    total = sum(mixed[i] for i in group)
    while len(group) < 12:
        lift, m = agree(total)
        rest = [c for c in mixed if c not in group and max(alone[g][c] for g in group) < 0.9]
        if m < 20 or not rest:
            break
        best = max(rest, key=lambda c: lift[c])
        if lift[best] < 0.1 + 3 * np.sqrt(base[best] / m) and len(group) > 2 or lift[best] < 0.02:
            break
        group = [*group, best]
        total = total + mixed[best]
    return group


def _count_chance_pairs(mixed: list[np.ndarray], total: np.ndarray) -> tuple[int, list[int], np.ndarray]:
    """(모든 열이 같은 쌍, 열마다 '그 열만 다른 쌍', 열마다 같은 쌍 가운데 우연의 몫).

    서로 얽힌 열이라도 우연히 같아진 것이면 우연의 몫이 1 에 가깝다.
    """
    same, k = count_pairs(total), len(mixed)
    only = [count_pairs(total - m) - same for m in mixed]
    part = np.full((k, k), np.nan)
    for i, j in combinations(range(k), 2):
        both = count_pairs(total - mixed[i] - mixed[j]) - same - only[i] - only[j]
        part[i, j] = part[j, i] = only[i] * only[j] / ((both + 1) * max(same, 1))
    return same, only, np.nanmedian(part, axis=1)


def _count_next_door_pairs(s: pd.Series, codes: np.ndarray, column: int, others: np.ndarray) -> int:
    """나머지 열은 같고 이 숫자 열만 바로 옆 값인 쌍. 얽힌 측정값이면 같은 쌍의 두 배쯤, 같은 대상이면 거의 없다."""
    if not is_number(s) or s.nunique() < 5:
        return 0
    rank = np.r_[rankdata(pd.unique(s.dropna())).astype(np.int32), -9]  # 빈 값(-1)은 마지막 칸
    here, count = np.unique(others + mix_column_codes(rank[codes], column), return_counts=True)
    up, up_count = np.unique(others + mix_column_codes(rank[codes] + 1, column), return_counts=True)
    _, a, b = np.intersect1d(here, up, assume_unique=True, return_indices=True)
    return int((count[a] * up_count[b]).sum())


def _judge_entity(df: pd.DataFrame, columns: list[str], codes: np.ndarray, mixed: dict[int, np.ndarray],
           group: list[int], base: np.ndarray) -> dict[str, Any] | None:  # fmt: skip
    """묶음이 정말 되풀이되는 대상인지 — 우연히 겹친 쌍보다 훨씬 많고, 어느 열을 빼도 나머지가 그 열을 정해야 한다."""
    n = codes.shape[1]
    while len(group) >= 3:
        total = sum(mixed[i] for i in group)
        # 흔한 조합 하나(모두 0)에 몰린 행은 뺀다 — 대상이라면 되풀이 수가 서로 비슷하다
        _, owner, size = np.unique(total, return_inverse=True, return_counts=True)
        few = size[owner] <= 4 * np.median(size[size > 1]) if (size > 1).any() else np.zeros(n, dtype=bool)
        if few.sum() < 0.5 * n or size[size > 1].sum() < 0.2 * n:
            group = group[:-1]
            continue
        parts = [mixed[i][few] for i in group]
        same, only, chance = _count_chance_pairs(parts, total[few])
        beside = [_count_next_door_pairs(df[columns[i]], codes[i][few], i, (total - mixed[i])[few]) for i in group]
        chance = np.maximum(chance, np.array(beside) / max(2 * same, 1))
        held = np.array([(same / max(same + o, 1) - base[i]) / (1 - base[i]) for i, o in zip(group, only, strict=True)])
        if same and chance.max() <= 0.3 and held.min() >= 0.04:
            break
        drop = int(chance.argmax() if chance.max() > 0.3 else held.argmin())
        group = [g for k, g in enumerate(group) if k != drop]
    if len(group) < 3:
        return None
    _, first, owner, size = np.unique(total, return_index=True, return_inverse=True, return_counts=True)
    if len(size) < 10 or size[size > 1].sum() < 0.5 * n or not 2 <= np.median(size[owner]) <= 60:
        return None
    one = codes[:, first]
    for a, b in combinations(group, 2):
        cells = len(np.unique(mixed[a][first] + mixed[b][first]))
        if cells >= 0.9 * max(len(np.unique(one[a])) * len(np.unique(one[b])), len(size)):
            return None  # 두 열의 모든 조합이 곧 대상이면 달력(월·일)이나 실험 계획표다
    order = np.argsort(owner, kind="stable")
    inside = owner[order][1:] == owner[order][:-1]
    fixed = [
        i for i in range(len(codes))
        if i in group or base[i] < 0.9
        and (codes[i][order][1:] == codes[i][order][:-1])[inside].mean() >= base[i] + 0.9 * (1 - base[i])
    ]  # fmt: skip
    if len(fixed) == len(columns):
        return None  # 모든 열이 같으면 대상의 반복이 아니라 복사다
    key = next((i for i in sorted(fixed, key=lambda i: -one[i].max()) if _is_deciding_all(one, i, fixed)), None)
    linked = _is_linked(df, columns, one, group)
    decimal = key is not None and has_decimals(df[columns[key]])
    attributes = linked or (key is not None and not decimal)
    return {
        "columns": [columns[i] for i in fixed],
        "count": len(size),
        "kind": "attributes" if attributes else "entity",
        "key": columns[key] if key is not None else None,
        "by_chance": round(float(chance.max()), 2),
    }


def _is_deciding_all(one: np.ndarray, key: int, fixed: list[int]) -> bool:
    """열 하나가 나머지 고정 열을 모두 정하는지(대상마다 한 줄씩 남긴 표에서)."""
    return len(np.unique(one[key])) >= 0.9 * one.shape[1] and len(fixed) > 1


def _is_linked(df: pd.DataFrame, columns: list[str], one: np.ndarray, group: list[int]) -> bool:
    """대상마다 한 줄씩 놓고 보아도 열끼리 서로 정해지는지(배기량 → 연비). 사람의 나이·키·혈액형은 그렇지 않다."""
    strength = []
    for a, b in combinations(group, 2):
        tie = []
        for p, q in ((a, b), (b, a)):
            order = np.argsort(one[p], kind="stable")
            same = one[p][order][1:] == one[p][order][:-1]
            if same.sum() >= 20:
                base = float(((np.bincount(one[q] + 1) / one.shape[1]) ** 2).sum())
                tie.append(((one[q][order][1:] == one[q][order][:-1])[same].mean() - base) / max(1 - base, 1e-9))
        if is_number(df[columns[a]]) and is_number(df[columns[b]]):
            va, vb = (pd.unique(df[columns[i]].dropna()) for i in (a, b))
            ok = (one[a] >= 0) & (one[b] >= 0)
            tie.append(abs(measure_correlation(rankdata(va[one[a][ok]]), rankdata(vb[one[b][ok]]))))
        strength.append(max(tie, default=0.0))
    return float(np.median(strength)) > 0.6
