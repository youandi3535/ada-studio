"""두 열 사이에 거의 늘 지켜지는 약속을 모두 찾고, 그 약속을 어긴 몇 줄을 적는다.

어떤 약속이 있어야 하는지 미리 정해 두지 않는다. 앞뒤 순서·늘 같은 짝·일정한 배수, 세 가지를 모든 짝에서 재 본다.
우연히 지켜질 만한 짝은 뺀다 — 값을 뒤섞어도 지켜지면 약속이 아니다. 값은 하나도 바꾸지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.category_oddities import find_category_oddities, find_subject_oddities
from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.column_set_oddities import find_row_links, find_set_oddities
from pipelines.tabular_ml.diagnosis.row_order_oddities import find_order_oddities, sort_by_time
from pipelines.tabular_ml.diagnosis.rule_violations import find_rule_violations
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text
from pipelines.tabular_ml.diagnosis.time_oddities import find_time_oddities
from pipelines.tabular_ml.diagnosis.value_part_oddities import POINTS_AT, find_part_oddities

FEW, LEAST = 0.05, 3  # 어긴 줄이 이보다 많으면 약속이 아니고, 이보다 적으면 한두 번의 실수다
BY_CHANCE = 0.15  # 뒤섞었을 때 이만큼도 어기지 않으면 원래 겹치지 않는 두 열이다
MOST_COLUMNS = 40
MOST_ROWS = 60_000  # 표가 이보다 길면 차례를 보지 않는 훑기는 골고루 고른 줄로 본다


def _get_last_word(name: str) -> str:
    """이름 끝의 단위나 끝말 — '실제깊이_m' → 'm', '내려받은수' → '수'. 같은 것을 센 두 열인지 본다."""
    end = name.rsplit("_", 1)[-1].strip().casefold()
    return end[-1:] if re.fullmatch(r"[가-힣]+", end) else end if "_" in name and not end.isdigit() else ""


def _shuffle_values(v: np.ndarray) -> np.ndarray:
    return np.random.default_rng(0).permutation(v)


def _find_reversed_pairs(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """늘 앞선 날짜·늘 작은 수인데 몇 줄만 뒤집힌 짝."""
    out = []
    dates = [c for c in columns if is_date(df[c])]
    numbers = [c for c in columns if is_number(df[c]) and df[c].nunique() > 12]
    for group in (dates, numbers):
        v = {
            c: (df[c].astype("int64") if group is dates else df[c]).to_numpy(dtype=float, na_value=np.nan)
            for c in group
        }
        if group is dates:
            v = {c: np.where(df[c].isna(), np.nan, x) for c, x in v.items()}
        for a, b in permutations(group, 2):
            both = np.isfinite(v[a]) & np.isfinite(v[b])
            x, y = v[a][both], v[b][both]
            if len(x) < 100:
                continue
            wrong = x > y
            if not LEAST <= wrong.sum() <= FEW * len(x) or (_shuffle_values(x) > y).mean() < BY_CHANCE:
                continue
            if group is numbers:  # 같은 단위로 적고 함께 움직이는 두 수만 견준다
                word = _get_last_word(a)
                if not word or word != _get_last_word(b) or wrong.mean() > 0.01 or np.corrcoef(x, y)[0, 1] < 0.5:
                    continue
            here = np.zeros(len(df), bool)
            here[np.flatnonzero(both)[wrong]] = True
            kept = "늦지 않은데" if group is dates else "크지 않은데"
            broken = "늦음" if group is dates else "큼"
            text = f"'{a}' 이(가) '{b}' 보다 거의 늘 {kept} {int(wrong.sum()):,}줄만 더 {broken}"
            out.append({"columns": [a, b], "how": "order", "mask": here, "text": text, "kept": 1 - wrong.mean()})
    return out


def _find_broken_mapping(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """같은 것이면 늘 같은 값이 적히는 짝('집번호 → 집종류')인데, 몇 줄만 다르게 적혔다."""
    out = []
    code = {c: pd.factorize(df[c])[0] for c in columns}
    kinds = {c: int(code[c].max()) + 1 for c in columns}
    for a, b in permutations(columns, 2):
        if not 8 <= kinds[a] <= 0.5 * len(df) or not 2 <= kinds[b] <= kinds[a] * 1.5:
            continue
        if not POINTS_AT.search(a):
            continue
        both = (code[a] >= 0) & (code[b] >= 0)
        x, y = code[a][both], code[b][both]
        if len(x) < 100:
            continue
        usual, seen = _find_usual_partner(x, y, kinds[a], kinds[b])
        wrong = usual[x] != y
        if not LEAST <= wrong.sum() <= FEW * len(x) or seen < 8:
            continue
        mixed = _shuffle_values(y)
        if (_find_usual_partner(x, mixed, kinds[a], kinds[b])[0][x] != mixed).mean() < BY_CHANCE:
            continue
        broken = np.unique(x[wrong])
        if len(broken) > 0.2 * seen:  # 여러 곳에서 어긋나면 약속이 아니라 경향이다
            continue
        here = np.zeros(len(df), bool)
        here[np.flatnonzero(both)[wrong]] = True
        example = format_as_text(df[a][np.flatnonzero(here)[0]])
        text = (
            f"같은 '{a}' 이면 '{b}' 도 거의 늘 같은데, {len(broken):,}개('{example}' 등)의 "
            f"{int(wrong.sum()):,}줄만 다르게 적힘"
        )
        out.append({"columns": [a, b], "how": "fixed", "mask": here, "text": text, "kept": 1 - wrong.mean()})
    return out


def _find_usual_partner(x: np.ndarray, y: np.ndarray, many: int, kinds: int) -> tuple[np.ndarray, int]:
    """x 마다 가장 흔한 y 와, 두 줄 넘게 나온 x 의 수."""
    pair, count = np.unique(x.astype(np.int64) * kinds + y, return_counts=True)
    order = np.argsort(count, kind="stable")
    usual = np.zeros(many, dtype=np.int64)
    usual[pair[order] // kinds] = pair[order] % kinds
    return usual, int((np.bincount(x, minlength=many) >= 2).sum())


def _find_broken_multiples(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한 열이 다른 열의 일정한 배수인데 몇 줄만 배수가 다른 짝 — 단위나 세금을 달리 적었을 수 있다."""
    out = []
    numbers = [c for c in columns if is_number(df[c]) and df[c].nunique() > 12]
    for a, b in combinations(numbers, 2):
        x, y = (df[c].to_numpy(dtype=float, na_value=np.nan) for c in (a, b))
        both = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
        if both.sum() < 100:
            continue
        ratio = y[both] / x[both]
        usual = float(np.median(ratio))
        if not usual:
            continue
        wrong = np.abs(ratio / usual - 1) > 0.005
        if not LEAST <= wrong.sum() <= 0.3 * len(ratio):
            continue
        other = float(np.median(ratio[wrong]))  # 어긴 줄도 저희끼리 한 배수여야 단위를 달리 적은 것이다
        if (np.abs(ratio[wrong] / other - 1) <= 0.005).mean() < 0.7 or np.std(x) < 0.02 * abs(np.mean(x)):
            continue
        here = np.zeros(len(df), bool)
        here[np.flatnonzero(both)[wrong]] = True
        text = f"'{b}' 은(는) 거의 늘 '{a}' 의 {usual:,.4g}배인데 {int(wrong.sum()):,}줄만 {other:,.4g}배임"
        out.append({"columns": [a, b], "how": "times", "mask": here, "text": text, "kept": 1 - wrong.mean()})
    return out


def _find_flat_groups(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """보통은 줄마다 다른 수가, 어떤 날·어떤 묶음에서만 모두 똑같다 — 나누어 적었거나 한 번에 채운 값일 수 있다."""
    out = []
    numbers = [c for c in columns if is_number(df[c]) and df[c].nunique() > 5]
    for a in columns:
        if is_number(df[a]):
            continue
        size = df.groupby(a)[a].transform("size")
        many = df[size >= 5]
        if many[a].nunique() < 8:
            continue
        kinds = many.groupby(a)[numbers].nunique()
        for b in numbers:
            flat = kinds.index[kinds[b] == 1]
            if not 3 <= len(flat) <= 0.4 * len(kinds) or (kinds[b] <= 2).mean() > 0.5:
                continue
            here = (df[a].isin(flat) & df[b].notna()).to_numpy()
            told = df.loc[here, b]
            # 한 값뿐이면 '쉰 날의 0' 처럼 그 값의 일이다. 흔한 값이면 우연히도 모두 같을 수 있다
            by_chance = df[b].value_counts(normalize=True).iloc[0] ** (here.sum() / len(flat) - 1) * len(kinds)
            if told.nunique() < 2 or by_chance > 0.01 or here.sum() < 10 * len(flat):
                continue
            text = (
                f"'{b}' 은(는) 보통 줄마다 다른데, '{a}' {len(flat):,}곳({format_as_text(flat[0])} 등)의 "
                f"{int(here.sum()):,}줄은 "
                "그 안에서 모두 똑같음. 하나씩 잰 값이 아니라 똑같이 나누었거나 한꺼번에 적은 값일 수 있음"
            )
            out.append({"columns": [b, a], "how": "flat", "mask": here, "text": text, "kept": 1 - here.mean()})
    return out


def _find_level_steps(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """어느 날부터 값이 한 번에 옮겨 앉은 숫자 열 — 재는 기계나 기준이 바뀌었을 수 있다. 차츰 변한 열은 아니다."""
    out: list[dict[str, Any]] = []
    dates = [c for c in columns if is_date(df[c]) and df[c].notna().mean() > 0.9]
    if not dates:
        return out
    when = df[dates[0]].dt.floor("D")
    for c in (c for c in columns if is_number(df[c]) and df[c].nunique() > 12):
        some = pd.DataFrame({"t": when, "v": df[c].astype(float)}).dropna().sort_values("t", kind="stable")
        v, n = some["v"].to_numpy(), len(some)
        wide = min(200, max(60, n // 20))
        if n < 5 * wide:
            continue
        v = np.clip(v, *np.quantile(v, [0.01, 0.99]))
        first = np.flatnonzero(np.append(True, np.diff(some["t"].to_numpy()) > np.timedelta64(0)))
        edge = max(wide, 0.05 * n)
        first = first[(first >= edge) & (first <= n - edge)]
        if len(first) < 10:
            continue
        total = np.append(0, np.cumsum(v))
        before, after = total[first] / first, (total[n] - total[first]) / (n - first)
        i = int(np.argmax(np.abs(after - before) * np.sqrt(first * (n - first))))
        k = first[i]
        # 봄까지 적다가 가을에 다시 적기 시작했다면 그 사이에 차츰 변한 것이다
        if some["t"].iloc[k] - some["t"].iloc[k - 1] > max(
            pd.Timedelta(days=14), (some["t"].iloc[-1] - some["t"].iloc[0]) / 20
        ):
            continue
        left, right = v[max(0, k - wide) : k], v[k : k + wide]
        spread = float(np.sqrt((left.var() + right.var()) / 2)) or 1e-9
        jump, whole = right.mean() - left.mean(), after[i] - before[i]
        # 바로 앞뒤에서도 전체만큼 뛰어야 한 번에 옮겨 앉은 것이다. 앞쪽·뒤쪽 안에서는 흐름이 없어야 한다
        if abs(jump) < spread or not 0.6 <= jump / whole <= 1.5:
            continue
        # 물결처럼 오르내린 값은 앞뒤 구간 안에서도 같은 쪽으로 흐른다. 옮겨 앉은 값은 구간 안이 평평하다
        flow = sum(x[len(x) // 2 :].mean() - x[: len(x) // 2].mean() for x in (left, right))
        if flow / jump > 0.6:
            continue
        halves = [x.mean() for part in (v[:k], v[k:]) for x in np.array_split(part, 2)]
        if max(abs(halves[1] - halves[0]), abs(halves[3] - halves[2])) > 0.35 * abs(jump):
            continue
        day = some["t"].iloc[k]
        here = (when >= day).to_numpy()
        old, new = (format_as_text(float(f"{np.median(x):.4g}")) for x in (v[:k], v[k:]))
        text = (
            f"'{c}' 은(는) {day:%Y-%m-%d} 부터 가운데 값이 {old} 에서 {new} (으)로 한 번에 옮겨 앉음"
            f"({int(here.sum()):,}줄). "
            "차츰 변한 것이 아니라 재는 기계나 기준이 바뀌었을 수 있음"
        )
        out.append({"columns": [c, dates[0]], "how": "step", "mask": here, "text": text, "kept": 1.0})
    return out


def _find_category_multiples(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """다른 종류끼리는 거의 같은 수가 한 종류의 줄에서만 두세 배다 — 둘을 더해 적었거나 재는 법이 다를 수 있다.

    다섯 배가 넘는 차이는 find_scale_by_kind 가 본다. 퍼진 모양까지 같아야 같은 것을 배로 적은 것이다.
    """
    out = []
    numbers = [c for c in columns if is_number(df[c]) and df[c].nunique() > 12 and df[c].min() >= 0]
    for by in (c for c in columns if not is_number(df[c]) and not is_date(df[c]) and 3 <= df[c].nunique() <= 30):
        for c in numbers:
            groups = {k: g.dropna().astype(float) for k, g in df[c].groupby(df[by], observed=True)}
            groups = {k: g for k, g in groups.items() if len(g) >= 20}
            middle = pd.Series({k: g.median() for k, g in groups.items()}, dtype=float)
            if len(middle) < 3 or middle.min() <= 0:
                continue
            for k in middle.index:
                rest = middle.drop(k)
                times = float(middle[k] / rest.median())
                whole = max(times, 1 / times)
                if rest.max() > 1.25 * rest.min() or not 1.9 <= whole < 5 or abs(whole / round(whole) - 1) > 0.05:
                    continue
                a, b = groups[k], pd.concat([g for j, g in groups.items() if j != k])
                low, high = (b, a) if times > 1 else (a, b)
                spread = (a.std() / a.mean()) / max(1e-9, b.std() / b.mean())
                if low.quantile(0.9) >= high.quantile(0.1) or not 0.6 <= spread <= 1.6:
                    continue
                if _is_different_elsewhere(df, by, k, [d for d in numbers if d != c]):  # 원래 다른 종류(다크 초콜릿)다
                    continue
                here = ((df[by] == k) & df[c].notna()).to_numpy()
                size = f"{round(whole)}배" if times > 1 else f"{round(whole)}분의 1"
                text = (
                    f"'{by}' 이(가) {format_as_text(k)} 인 {int(here.sum()):,}줄만 '{c}' 이(가) 나머지의 약 {size}임"
                    f"(가운데 값 {a.median():,.4g}, 나머지는 {b.median():,.4g}). "
                    "나머지 종류끼리는 거의 같음. 여러 번 잰 값을 더했거나 재는 방법이 다를 수 있음"
                )
                out.append({"columns": [c, by], "how": "scaled", "mask": here, "text": text, "kept": 1.0})
    return out


def _is_different_elsewhere(df: pd.DataFrame, by: str, kind: Any, columns: list[str]) -> bool:
    """이 종류의 줄은 다른 숫자 열에서도 나머지와 거의 겹치지 않는지."""
    here = df[by] == kind
    for c in columns:
        a, b = df.loc[here, c].dropna(), df.loc[~here & df[by].notna(), c].dropna()
        if len(a) >= 20 and (a.quantile(0.1) > b.quantile(0.9) or a.quantile(0.9) < b.quantile(0.1)):
            return True
    return False


def find_restarted_numbers(
    df: pd.DataFrame, columns: Collection[str], dates: Collection[str]
) -> dict[str, dict[str, Any]]:
    """해마다·곳마다 1 부터 다시 매긴 번호. {열: {"by": 무엇마다, "groups": 몇 번}}. 번호만으로 한 줄을 못 가린다."""
    out: dict[str, dict[str, Any]] = {}
    for c in columns:
        v = df[c]
        if not is_number(v) or v.isna().any() or (v % 1 != 0).any() or v.min() not in (0, 1) or v.is_unique:
            continue
        sides = {}
        for d in (d for d in dates if d in df.columns and is_date(df[d]) and df[d].notna().all()):
            sides |= {f"'{d}' 의 해": df[d].dt.year, f"'{d}' 의 달": df[d].dt.to_period("M")}
        # '그해 몇째 날'은 번호가 아니라 날짜를 달리 적은 것이다
        days = [df[d].dt for d in dates if d in df.columns and is_date(df[d])]
        if any((v == x).mean() > 0.9 for t in days for x in (t.day, t.dayofyear, t.month)):
            continue
        sides |= {f"'{d}'": df[d] for d in df.columns if d != c and d not in dates and 2 <= df[d].nunique() <= 60}
        for name, by in sides.items():
            size = v.groupby(by, observed=True).agg(["size", "nunique", "min", "max"])
            # 곳마다 겹치지 않고 1 부터 빠짐없이 이어진다. 한 곳에 몇 줄뿐이면 '몇 번째 방문'처럼 뜻이 있는 차례다
            if len(size) < 2 or size["size"].min() < 20 or by.isna().any():
                continue
            if (size["size"] == size["nunique"]).all() and (size["max"] - size["min"] + 1 <= 1.05 * size["size"]).all():
                if (size["min"] <= 1).all():
                    out[c] = {"by": name, "groups": len(size)}
                    break
    return out


def convert_to_group(x: dict[str, Any]) -> dict[str, Any]:
    """찾은 약속 하나를 odd_row_groups 가 돌려주는 꼴로."""
    a, *rest = x["columns"]
    here = {"column": a, "how": ":".join([x["how"], *rest[:1]]), "rows": int(x["mask"].sum())}
    empty = {"also": rest, "merged": [], "score": 2.0, "example": [], "usual": [], "where": [], "result": None}
    return {**x, **here, **empty}


def find_pair_oddities(df: pd.DataFrame, hidden: Collection[str] = ()) -> list[dict[str, Any]]:
    """어긴 줄이 같은 약속은 하나로 묶는다. odd_row_groups 와 같은 꼴이라 함께 적고 함께 묻는다."""
    df = df.set_axis([str(c) for c in df.columns], axis=1).reset_index(drop=True)
    columns = [c for c in df.columns if c not in hidden and df[c].nunique() > 1][:MOST_COLUMNS]
    found = [
        *_find_level_steps(df, columns),
        *_find_category_multiples(df, columns),
        *find_order_oddities(df, columns),
        *find_subject_oddities(df, columns),
        *find_time_oddities(df, columns, sort_by_time(df, columns)),
        *find_row_links(df, columns),
    ]
    # 기준이 바뀌어 옮겨 앉은 열은 앞뒤 줄이 다른 것이 당연하다. 같은 까닭을 '튄 값'이라고 또 말하지 않는다
    moved = {x["columns"][0] for x in found if x["how"] == "step"}
    found = [x for x in found if not (x["how"] == "jump" and x["columns"][0] in moved)]
    some, picked = df, None
    if len(df) > MOST_ROWS:
        picked = np.sort(np.random.default_rng(0).choice(len(df), MOST_ROWS, replace=False))
        some = df.iloc[picked].reset_index(drop=True)
    pairs = [
        *find_set_oddities(some, columns),  # 까닭까지 말하는 것이 먼저다. 같은 줄을 두고 한 말은 앞의 것에 묶인다
        *_find_broken_multiples(some, columns),
        *_find_reversed_pairs(some, columns),
        *_find_broken_mapping(some, columns),
        *_find_flat_groups(some, columns),
        *find_part_oddities(some, columns),
        *find_rule_violations(some, columns),
        *find_category_oddities(some, columns),
    ]
    for x in pairs if picked is not None else ():
        whole = np.zeros(len(df), bool)
        whole[picked[x["mask"]]] = True
        x |= {"mask": whole, "text": f"{len(df):,}줄에서 고른 {MOST_ROWS:,}줄을 보면 {x['text']}"}
    found += pairs
    out: list[dict[str, Any]] = []
    for x in sorted(found, key=lambda x: -x["kept"]):
        same = next((o for o in out if _is_same_story(o, x)), None)
        if same is None:
            out.append(convert_to_group(x))
        else:
            more = [c for c in x["columns"] if c not in (same["column"], *same["also"])]
            same["also"] += more
            same["merged"] += more
    return out


def _is_same_story(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """같은 줄을 두고 한 말인지. 거의 모든 줄에 걸친 말끼리는 같은 줄이라는 것이 뜻이 없어, 열까지 같아야 한다."""
    both = (a["mask"] & b["mask"]).sum() >= 0.5 * (a["mask"] | b["mask"]).sum()
    broad = min(a["mask"].mean(), b["mask"].mean()) > 0.4
    return bool(both) and (
        not broad or a["how"].partition(":")[0] == b["how"] and set(b["columns"]) <= {a["column"], *a["also"]}
    )
