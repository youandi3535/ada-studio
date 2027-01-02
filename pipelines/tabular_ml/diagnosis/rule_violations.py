"""거의 모든 줄에서 지켜지는 약속을 스스로 찾고, 그 약속을 어긴 몇 줄을 적는다.

약속의 꼴은 다섯 가지뿐이다: 짝이 정해짐, 넘지 않음, 셈이 맞음, 한쪽만 적음, 구간이 정해짐.
어떤 열에 어떤 약속이 있는지는 정해 두지 않는다. 모든 짝에서 재고, 뒤섞어도 지켜지면 약속으로 치지 않는다.
값은 하나도 바꾸지 않는다.
"""

from __future__ import annotations

import re
from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text
from pipelines.tabular_ml.diagnosis.value_part_oddities import POINTS_AT, split_into_parts

FEW, LEAST, BY_CHANCE = 0.06, 3, 0.15  # 이보다 많이 어기면 약속이 아니고, 뒤섞어도 이만큼은 어겨야 우연이 아니다
_SOME = 3000  # 짝이 많아 먼저 이만큼만 보고, 약속으로 보이는 짝만 모든 줄에서 다시 잰다
_CLOCK = re.compile(r"([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?")


def make_violation(
    columns: list[str], how: str, mask: np.ndarray, text: str, kept: float = 1.0, **more: Any
) -> dict[str, Any]:
    """훑기들이 함께 쓰는 결과의 꼴. columns 의 첫째가 말하려는 열이다."""
    return {"columns": columns, "how": how, "mask": mask, "text": text, "kept": kept, **more}


def spread_to_all_rows(rows: np.ndarray, wrong: np.ndarray, size: int) -> np.ndarray:
    """살펴본 줄(rows) 가운데 어긴 것(wrong)을 표 전체 길이의 가리개로 옮긴다."""
    here = np.zeros(size, bool)
    here[rows[wrong]] = True
    return here


def get_number_columns(df: pd.DataFrame, columns: list[str], kinds: int = 12, most: int = 16) -> dict[str, np.ndarray]:
    """{숫자 열: 값}. 가짓수가 적은 열은 우연히 맞는 일이 많아 뺀다."""
    names = [c for c in columns if is_number(df[c]) and df[c].nunique() > kinds][:most]
    return {c: df[c].to_numpy(dtype=float, na_value=np.nan) for c in names}


def _get_usual_partner(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """x 마다 가장 흔한 y 로 바꾼 것."""
    table = np.zeros((x.max() + 1, y.max() + 1), dtype=np.int64)
    np.add.at(table, (x, y), 1)
    return table.argmax(axis=1)[x]


def _list_pieces(df: pd.DataFrame, columns: list[str]) -> dict[str, tuple[str, str, pd.Series]]:
    """종류가 많지 않은 열과, 날짜·번호에서 떼어 낸 조각. {부를 이름: (열, 조각 이름, 값)}."""
    out: dict[str, tuple[str, str, pd.Series]] = {}
    for c in columns:
        s = df[c]
        if is_date(s):
            out[f"'{c}' 의 연·월"] = (c, "연·월", s.dt.year * 100 + s.dt.month)
            continue
        if 3 <= s.nunique() <= 60:
            out[f"'{c}'"] = (c, "", s)
        elif not is_number(s) and s.nunique() > 60:
            for name, part in split_into_parts(s).items():
                if "자리" not in name and part.nunique() >= 3:
                    out[f"'{c}' 의 {name}"] = (c, name, part)
    return out


def _find_broken_pairs(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한쪽을 알면 다른 쪽이 정해지는 짝(지점 → 본부, 번호 속 달 → 날짜의 달)인데 몇 줄만 다르다."""
    out, n = [], len(df)
    sides = _list_pieces(df, columns)
    code = {k: pd.factorize(v[2])[0] for k, v in sides.items()}
    some = np.random.default_rng(0).choice(n, min(n, _SOME), replace=False)
    told: set[frozenset[str]] = set()
    for a, b in permutations(sides, 2):
        (ca, pa, sa), (cb, pb, sb) = sides[a], sides[b]
        if ca == cb or frozenset((ca, cb)) in told or is_number(sa) and is_number(sb) and not (pa or pb):
            continue
        if is_number(sa) and not POINTS_AT.search(ca):  # 기온이 같다고 같은 것을 가리키지 않는다
            continue
        if is_date(df[ca]) and is_date(df[cb]):  # 며칠 뒤에 끝난 일은 달이 넘어가며 저절로 어긋난다
            continue
        ka, kb = code[a].max() + 1, code[b].max() + 1
        if ka * 8 > n or kb > ka * 1.5:
            continue
        for rows in (some, np.arange(n)):
            rows = rows[(code[a][rows] >= 0) & (code[b][rows] >= 0)]
            if len(rows) < 100:
                break
            x, y = code[a][rows], code[b][rows]
            wrong = _get_usual_partner(x, y) != y
            if wrong.mean() > FEW * (1.5 if len(rows) < n else 1):
                break
        else:
            mixed = np.random.default_rng(0).permutation(y)
            if (_get_usual_partner(x, mixed) != mixed).mean() < 0.3:
                continue
            # 한 갈래에서만 많이 다르면 잘못 적은 것이 아니라 그 갈래에 본디 두 가지가 있는 것이다
            size = np.bincount(x)
            if wrong.sum() < LEAST or (np.bincount(x, wrong) / np.maximum(size, 1))[size >= 10].max(initial=0) > 0.25:
                continue
            told.add(frozenset((ca, cb)))
            i = int(rows[wrong][0])
            should = sb.iloc[int(rows[(x == x[wrong][0]) & ~wrong][0])]
            text = (
                f"{a} 이(가) 같으면 {b} 도 거의 늘 같은데 {int(wrong.sum()):,}줄만 다름(예: "
                f"{format_as_text(sa.iloc[i])} 은 "
                f"{format_as_text(should)} 인데 {i + 1:,}번째 줄만 {format_as_text(sb.iloc[i])}). 둘 가운데 "
                "하나가 틀렸을 수 있음"
            )
            out.append(make_violation([cb, ca], "pair", spread_to_all_rows(rows, wrong, n), text, 1 - wrong.mean()))
    return out


def _find_unit_in_name(name: str) -> str:
    end = name.rsplit("_", 1)[-1].strip().casefold() if "_" in name else ""
    return "" if end.isdigit() else end


def _find_part_over_whole(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """같은 단위로 적은 두 수에서, 있기만 하면 늘 작은 쪽(돌려준 돈)이 몇 줄만 더 크다."""
    out, v = [], get_number_columns(df, columns)
    for a, b in permutations(v, 2):
        if not _find_unit_in_name(a) or _find_unit_in_name(a) != _find_unit_in_name(b):
            continue
        rows = np.flatnonzero((v[a] > 0) & (v[b] > 0))
        # 0 이 드문 짝은 column_pair_oddities 의 '늘 작은 수' 가 이미 본다
        if len(rows) < 60 or len(rows) > 0.8 * len(df):
            continue
        x, y = v[a][rows], v[b][rows]
        wrong = x > y
        if not LEAST <= wrong.sum() <= 0.08 * len(rows) or np.corrcoef(x, y)[0, 1] < 0.4:
            continue
        if (np.random.default_rng(0).permutation(x) > y).mean() < BY_CHANCE:
            continue
        text = f"'{a}' 이(가) 적힌 줄에서는 거의 늘 '{b}' 을(를) 넘지 않는데 {int(wrong.sum()):,}줄만 더 큼"
        out.append(make_violation([a, b], "order", spread_to_all_rows(rows, wrong, len(df)), text, 1 - wrong.mean()))
    return out


def _find_broken_sums(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """네 열의 셈(처음 + 들어온 것 − 나간 것 = 남은 것, 셋을 더한 것 = 합)이 몇 줄만 안 맞는다."""
    v, out, n = get_number_columns(df, columns, most=14), [], len(df)
    if len(v) < 4:
        return out
    whole = np.all([np.isfinite(x) for x in v.values()], axis=0)
    base = np.flatnonzero(whole)
    if len(base) < 100:
        return out
    some = base[np.random.default_rng(0).choice(len(base), min(len(base), 200), replace=False)]
    names, used = list(v), set()
    pair = {(a, b): v[a][some] + v[b][some] for a, b in combinations(names, 2)}
    shapes = [((a, b), (c, d)) for (a, b), (c, d) in combinations(pair, 2) if len({a, b, c, d}) == 4]
    tries = [(abs(pair[p] - pair[q]), p, q) for p, q in shapes]
    tries += [
        (abs(pair[p] + v[c][some] - v[d][some]), (*p, c), (d,))
        for p in pair for c in names if names.index(c) > names.index(p[1]) for d in names if d not in (*p, c)
    ]  # fmt: skip
    for gap, left, right in tries:
        if (gap < 0.011).mean() < 0.85 or used & {frozenset((*left, *right))}:
            continue
        rows = np.flatnonzero(np.all([np.isfinite(v[c]) for c in (*left, *right)], axis=0))
        off = sum(v[c][rows] for c in left) - sum(v[c][rows] for c in right)
        wrong = np.abs(off) > 0.011
        if not LEAST <= wrong.sum() <= 0.12 * len(rows):
            continue
        used.add(frozenset((*left, *right)))
        rule = f"{' + '.join(left)} = {' + '.join(right)}"
        if len(right) == 2:  # 남은 것(맨 뒤의 열)을 앞에 두면 읽기 쉽다
            last = max((*left, *right), key=columns.index)
            here, there = (left, right) if last in left else (right, left)
            other = next(c for c in here if c != last)
            rule = f"{last} = {' + '.join(there)} − {other}"
        size = np.median(np.abs(off[wrong]))
        text = f"'{rule}' 이(가) 거의 늘 맞는데 {int(wrong.sum()):,}줄만 계산이 안 맞음(보통 {size:,.4g} 만큼 어긋남)"
        head = max((*left, *right), key=columns.index)
        rest = [c for c in (*left, *right) if c != head]
        out.append(make_violation([head, *rest], "sum", spread_to_all_rows(rows, wrong, n), text, 1 - wrong.mean()))
    return out


def convert_to_minutes(s: pd.Series) -> np.ndarray | None:
    """시각을 분으로. 날짜와 시각이 함께 적힌 열과 '09:30' 만 적힌 열."""
    if is_date(s):
        return np.where(s.isna(), np.nan, s.astype("int64") / 6e10) if (s.dt.hour > 0).mean() > 0.5 else None
    if is_number(s):
        return None
    got = s.astype(str).str.strip().str.fullmatch(_CLOCK)
    if got.sum() < 0.9 * max(1, s.notna().sum()) or got.sum() < 100:
        return None
    parts = s.astype(str).str.extract(_CLOCK).astype(float)
    return (parts[0] * 60 + parts[1]).to_numpy()


def _find_broken_spans(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """끝난 시각에서 시작한 시각을 뺀 것과 걸린 시간이 몇 줄만 다르다."""
    out, v = [], get_number_columns(df, columns)
    when = {c: m for c in columns if (m := convert_to_minutes(df[c])) is not None}
    for a, b in permutations(when, 2):
        for c, took in v.items():
            rows = np.flatnonzero(np.isfinite(when[a]) & np.isfinite(when[b]) & np.isfinite(took))
            if len(rows) < 100:
                continue
            gap = when[b][rows] - when[a][rows]
            gap = np.where(gap < 0, gap + 1440, gap) if not is_date(df[a]) else gap
            for unit, size, near in (("분", 1, 0.51), ("시간", 60, 0.0101)):
                off = took[rows] - gap / size
                wrong = np.abs(off) > near
                if not LEAST <= wrong.sum() <= 0.15 * len(rows):
                    continue
                usual = np.median(np.abs(off[wrong]))
                text = (
                    f"'{b}' 에서 '{a}' 을(를) 빼면 '{c}' 과(와) 거의 늘 맞는데 {int(wrong.sum()):,}줄만 다름"
                    f"(보통 {usual:,.4g}{unit} 차이)"
                )
                out.append(
                    make_violation([c, a, b], "span", spread_to_all_rows(rows, wrong, len(df)), text, 1 - wrong.mean())
                )
    return out


def _find_both_or_neither(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """늘 둘 가운데 한쪽만 적는 칸인데 몇 줄은 둘 다 적혔거나 둘 다 비었다."""
    out = []
    filled = {c: df[c].notna().to_numpy() for c in columns if 0.05 < df[c].isna().mean() < 0.95}
    for a, b in combinations(filled, 2):
        one = filled[a] ^ filled[b]
        if not LEAST <= (~one).sum() <= FEW * len(df):
            continue
        mixed = np.random.default_rng(0).permutation(filled[a])
        if (mixed == filled[b]).mean() < BY_CHANCE:
            continue
        two = int((filled[a] & filled[b]).sum())
        text = (
            f"'{a}' 과(와) '{b}' 은(는) 거의 늘 둘 중 하나만 적혀 있는데 {two:,}줄은 둘 다 적혔고 "
            f"{int((~one).sum()) - two:,}줄은 둘 다 비어 있음"
        )
        out.append(make_violation([a, b], "only_one", ~one, text, float(one.mean())))
    return out


def find_band_cuts(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[float], np.ndarray]:
    """x 를 몇 군데서 잘라 종류 y 를 맞힐 때 (맞힌 종류, 자른 곳, 작은 쪽부터의 종류 차례)."""
    order = np.array(sorted(range(y.max() + 1), key=lambda k: np.median(x[y == k])))
    cuts = []
    for low, high in zip(order[:-1], order[1:], strict=True):
        two = (y == low) | (y == high)
        at = np.argsort(x[two], kind="stable")
        xs, is_high = x[two][at], (y[two][at] == high).astype(int)
        wrong = np.append(0, np.cumsum(is_high)) + (is_high == 0).sum() - np.append(0, np.cumsum(is_high == 0))
        can = np.append(True, np.append(np.diff(xs) > 0, True))  # 같은 값 사이는 자를 수 없다
        i = int(np.argmin(np.where(can, wrong, len(xs) + 1)))
        cuts.append(float((xs[max(0, i - 1)] + xs[min(i, len(xs) - 1)]) / 2))
    cuts = np.maximum.accumulate(cuts).tolist() if cuts else cuts
    return order[np.searchsorted(cuts, x, side="left")], cuts, order


def _find_broken_bands(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """점수를 구간으로 자른 등급인데 몇 줄만 구간이 다르다."""
    out, v = [], get_number_columns(df, columns)
    for g in (c for c in columns if not is_date(df[c]) and 2 <= df[c].nunique() <= 8):
        code, kinds = pd.factorize(df[g])
        if len(kinds) < 2 or np.bincount(code[code >= 0]).min() < 5:
            continue
        for c, x in v.items():
            if c == g:
                continue
            rows = np.flatnonzero((code >= 0) & np.isfinite(x))
            if len(rows) < 100 or np.bincount(code[rows], minlength=len(kinds)).min() < 5:
                continue
            guess, cuts, order = find_band_cuts(x[rows], code[rows])
            wrong = guess != code[rows]
            most = np.bincount(code[rows]).max() / len(rows)
            if not LEAST <= wrong.sum() <= FEW * len(rows) or 1 - most < 0.1:
                continue
            # 잘못 적은 줄은 아무 데나 있고, 본디 겹치는 두 무리의 줄은 가르는 곳 바로 곁에만 있다
            away = np.min([np.abs(x[rows] - k) for k in cuts], axis=0)
            if np.median(away[wrong]) < np.quantile(away, 0.2):
                continue
            names = " < ".join(format_as_text(kinds[k]) for k in order)
            text = (
                f"'{g}' 은(는) '{c}' 의 크기로 거의 정해지는데({names}) {int(wrong.sum()):,}줄만 그 기준과 어긋남. "
                "둘 가운데 하나를 잘못 적었을 수 있음"
            )
            out.append(make_violation([g, c], "band", spread_to_all_rows(rows, wrong, len(df)), text, 1 - wrong.mean()))
    return out


def _fit_line(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """멀리 벗어난 줄에 끌려가지 않게 그은 곧은 선에서 벗어난 만큼과, 보통 벗어나는 만큼."""
    keep = np.ones(len(x), bool)
    for _ in range(6):
        slope, base = np.polyfit(x[keep], y[keep], 1)
        off = y - slope * x - base
        usual = 1.4826 * float(np.median(np.abs(off[keep] - np.median(off[keep]))))
        keep = np.abs(off) <= max(4 * usual, 1e-9 * np.ptp(y))
        if keep.sum() < 0.8 * len(x):
            break
    return off, usual


def _find_off_line_rows(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한 수가 다른 수를 따라 곧은 선 위에 있는데(섭씨와 화씨, 두 번 잰 값) 몇 줄만 멀리 벗어났다."""
    out, v = [], get_number_columns(df, columns, kinds=20)
    for a, b in combinations(v, 2):
        rows = np.flatnonzero(np.isfinite(v[a]) & np.isfinite(v[b]))
        if len(rows) < 100:
            continue
        x, y = v[a][rows], v[b][rows]
        if np.ptp(x) == 0 or np.ptp(y) == 0 or abs(pd.Series(x).corr(pd.Series(y), method="spearman")) < 0.8:
            continue
        off, usual = _fit_line(x, y)
        far = np.abs(off) > max(8 * usual, 0.02 * np.std(y))
        near = ~far
        if not LEAST <= far.sum() <= FEW * len(rows) or abs(np.corrcoef(x[near], y[near])[0, 1]) < 0.985:
            continue
        # 큰 값일수록 더 흩어지는 두 수에서는 먼 줄이 저절로 생긴다. 선과 먼 줄 사이가 비어 있어야 한다
        middle = (np.abs(off) > max(5 * usual, 0.0125 * np.std(y))) & near
        if middle.sum() > 0.5 * far.sum():
            continue
        i = int(rows[far][0])
        text = (
            f"'{a}' 을(를) 알면 '{b}' 도 거의 정해지는데 {int(far.sum()):,}줄만 멀리 벗어남"
            f"({i + 1:,}번째 줄은 {format_as_text(v[a][i])} 인데 {format_as_text(v[b][i])}). "
            "둘 가운데 하나를 잘못 적었거나 다른 단위로 적었을 수 있음"
        )
        out.append(make_violation([b, a], "line", spread_to_all_rows(rows, far, len(df)), text, 1 - far.mean()))
    return out


def find_rule_violations(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """column_pair_oddities 의 약속과 같은 꼴로 돌려준다."""
    return [
        *_find_broken_pairs(df, columns),
        *_find_part_over_whole(df, columns),
        *_find_broken_sums(df, columns),
        *_find_broken_spans(df, columns),
        *_find_both_or_neither(df, columns),
        *_find_broken_bands(df, columns),
        *_find_off_line_rows(df, columns),
    ]
