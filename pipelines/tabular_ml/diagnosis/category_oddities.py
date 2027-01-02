"""나머지와 견주어 한 종류·한 대상에서만 다른 것과, 값의 끝자리·몰린 자리가 말해 주는 적은 버릇.

사람·기계·곳·같은 대상의 여러 줄을 나누어 같은 것을 재고, 하나만 다르게 움직이면 적는다. 값은 하나도 바꾸지 않는다.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.row_order_oddities import sort_by_time
from pipelines.tabular_ml.diagnosis.rule_violations import (
    find_band_cuts,
    get_number_columns,
    make_violation,
    spread_to_all_rows,
)
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text
from pipelines.tabular_ml.diagnosis.value_part_oddities import POINTS_AT, split_into_parts

LEAST = 20
_OVER = re.compile(
    r"해지|탈퇴|퇴원|퇴사|퇴직|폐업|폐기|폐차|사망|종료|졸업|closed|cancel|terminat|deceased|retired",
    re.IGNORECASE,
)
_MONEY = re.compile(r"원$|값$|가$|금액|가격|단가|요금|비용|price|amount|amt|cost|fee|won|usd|krw|eur", re.IGNORECASE)


def _list_category_columns(df: pd.DataFrame, columns: list[str], most: int) -> list[str]:
    return [c for c in columns if not is_date(df[c]) and not is_number(df[c]) and 3 <= df[c].nunique() <= most]


def _list_subject_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """한 대상이 여러 번 나오는 번호 열."""
    out = []
    for c in columns:
        if is_date(df[c]) or is_number(df[c]) and ((df[c] % 1 != 0).any() or not POINTS_AT.search(c)):
            continue
        size = df[c].value_counts()
        numbered = is_number(df[c]) or bool(df[c].dropna().astype(str).str.contains(r"\d").mean() > 0.9)
        if numbered and 20 <= len(size) <= len(df) / 2 and size.median() >= 2:
            out.append(c)
    return out[:3]


def _find_reversed_relation(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """두 수의 관계가 다른 종류에서는 모두 같은 쪽인데 한 종류에서만 거꾸로다."""
    out, v = [], get_number_columns(df, columns, most=12)
    for by in _list_category_columns(df, columns, 30):
        code, names = pd.factorize(df[by])
        for a, b in combinations(v, 2):
            both = np.isfinite(v[a]) & np.isfinite(v[b]) & (code >= 0)
            r = {}
            for k in range(len(names)):
                here = both & (code == k)
                if here.sum() >= LEAST and np.std(v[a][here]) > 0 and np.std(v[b][here]) > 0:
                    r[k] = float(np.corrcoef(v[a][here], v[b][here])[0, 1])
            if len(r) < 3:
                continue
            sign = np.sign(np.median(list(r.values())))
            other = [k for k in r if r[k] * sign < -0.4]
            if len(other) != 1 or min(r[k] * sign for k in r if k not in other) < 0.5:
                continue
            k = other[0]
            usual = "함께 커지는데" if sign > 0 else "한쪽이 커지면 다른 쪽이 작아지는데"
            text = (
                f"'{a}' 과(와) '{b}' 은(는) 다른 '{by}' 에서는 모두 {usual} {format_as_text(names[k])} 에서만 거꾸로임"
                f"({int((both & (code == k)).sum()):,}줄). 그 종류만 칸이 뒤바뀌었거나 다르게 적었을 수 있음"
            )
            out.append(make_violation([a, b, by], "turned", both & (code == k), text))
    return out


def _find_different_rule(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한 열이 다른 열로 정해지는데, 그 기준(자르는 점수나 곱하는 수)이 곳마다 다르다."""
    out, v = [], get_number_columns(df, columns, most=12)
    for by in _list_category_columns(df, columns, 12):
        code, names = pd.factorize(df[by])
        if np.bincount(code[code >= 0]).min() < LEAST:
            continue
        for a, b in combinations(v, 2):
            use = np.isfinite(v[a]) & np.isfinite(v[b]) & (v[a] != 0) & (code >= 0)
            # 위도와 경도처럼 거의 변하지 않는 두 수는 무엇을 나누어도 늘 같은 배로 보인다
            if use.sum() < 100 or np.std(v[a][use]) < 0.05 * abs(np.mean(v[a][use])):
                continue
            ratio = np.where(use, v[b] / np.where(v[a] == 0, 1, v[a]), np.nan)
            mid = np.array([np.nanmedian(ratio[use & (code == k)]) if (use & (code == k)).any() else np.nan
                            for k in range(len(names))])  # fmt: skip
            if np.isnan(mid).any() or (mid == 0).any():
                continue
            fits = np.abs(ratio[use] / mid[code[use]] - 1) < 0.01
            levels = len(np.unique(np.round(mid / mid.min(), 2)))
            if fits.mean() < 0.97 or levels < 2:
                continue
            listed = ", ".join(f"{format_as_text(n)} {m:,.3g}배" for n, m in list(zip(names, mid, strict=True))[:5])
            text = f"'{b}' 은(는) '{a}' 에 정해진 수를 곱한 값인데 그 수가 '{by}' 마다 다름({listed})"
            out.append(make_violation([b, a, by], "own_rule", use, text))
        for g in (c for c in columns if c != by and not is_date(df[c]) and df[c].nunique() == 2):
            y = pd.factorize(df[g])[0]
            for a, x in v.items():
                use = np.isfinite(x) & (code >= 0) & (y >= 0)
                if use.sum() < 100 or min(np.bincount(y[use], minlength=2)) < LEAST:
                    continue
                if (find_band_cuts(x[use], y[use])[0] != y[use]).mean() < 0.03:  # 한 기준으로도 다 갈린다
                    continue
                cut, wrong = {}, 0
                for k in range(len(names)):
                    here = use & (code == k)
                    if min(np.bincount(y[here], minlength=2)) < 5:
                        break
                    guess, cuts, _ = find_band_cuts(x[here], y[here])
                    wrong += int((guess != y[here]).sum())
                    cut[k] = cuts[0]
                if len(cut) < len(names) or wrong > 0.005 * use.sum():
                    continue
                listed = ", ".join(f"{format_as_text(names[k])} {c:,.4g}" for k, c in list(cut.items())[:5])
                text = f"'{g}' 은(는) '{a}' 이(가) 기준을 넘는지로 정해지는데 그 기준이 '{by}' 마다 다름({listed})"
                out.append(make_violation([g, a, by], "own_rule", use, text))
    return out


def _find_copied_in_one_place(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """따로 적는 두 열이 어느 달이나 한 종류에서만 줄마다 똑같다. 재지 않고 옆 칸을 옮겨 적은 것일 수 있다."""
    sides = {f"'{c}'": pd.factorize(df[c])[0] for c in _list_category_columns(df, columns, 60)}
    names = {f"'{c}'": df[c] for c in _list_category_columns(df, columns, 60)}
    for c in (c for c in columns if is_date(df[c])):
        month = df[c].dt.strftime("%Y-%m")
        sides[f"'{c}' 의 달"], names[f"'{c}' 의 달"] = pd.factorize(month)[0], month
    groups: dict[str, list[str]] = {"수": [], "날짜": [], "글자": []}
    for c in columns:
        if df[c].nunique() > 3:
            groups["날짜" if is_date(df[c]) else "수" if is_number(df[c]) else "글자"].append(c)
    out = []
    for group in groups.values():
        for a, b in combinations(group[:16], 2):
            both = (df[a].notna() & df[b].notna()).to_numpy()
            if group is groups["수"]:  # 둘 다 0 인 줄은 옮겨 적은 것이 아니라 아무 일도 없던 줄이다
                both &= ~((df[a] == 0) & (df[b] == 0)).to_numpy()
            same = (df[a].astype(object) == df[b].astype(object)).to_numpy() & both
            if same.sum() < LEAST or same.sum() > 0.6 * both.sum():
                continue
            for by, code in sides.items():
                if by.startswith((f"'{a}'", f"'{b}'")) and "달" not in by:
                    continue
                here = both & (code >= 0)
                size = np.bincount(code[here], minlength=code.max() + 1)
                share = np.bincount(code[here], same[here], minlength=code.max() + 1) / np.maximum(size, 1)
                full = np.flatnonzero((size >= LEAST) & (share >= 0.97))
                rest = here & ~np.isin(code, full)
                if not 1 <= len(full) <= max(1, (size > 0).sum() // 3) or rest.sum() < 3 * LEAST:
                    continue
                usual = float(same[rest].mean())
                mask = here & np.isin(code, full)
                if usual > 0.4 or df[a][mask].nunique() < 4:
                    continue
                # 승인이면 늘 같고 아니면 늘 다른 것은 옮겨 적은 것이 아니라 정해진 규칙이다
                if usual == 0 and "달" not in by:
                    continue
                # 날짜만 알면 둘 다 정해지는 값(며칠과 그해의 몇째 날)은 1월에만 저절로 같다
                days = [c for c in columns if is_date(df[c]) and c not in (a, b)]
                if any(df[mask].groupby(c)[[a, b]].nunique().max().max() <= 1 for c in days):
                    continue
                at = ", ".join(format_as_text(names[by][code == k].iloc[0]) for k in full[:3])
                text = (
                    f"'{a}' 과(와) '{b}' 이(가) {by} {at} 에서만 {int(mask.sum()):,}줄 모두 똑같음"
                    f"(나머지에서는 {usual:.0%}). 따로 적지 않고 한쪽을 그대로 옮겨 적은 값일 수 있음"
                )
                out.append(make_violation([b, a, by.split("'")[1]], "same_here", mask, text))
                break
    return out


def _find_copied_from_previous(df: pd.DataFrame, columns: list[str], order: np.ndarray) -> list[dict[str, Any]]:
    """잴 때마다 달라지는 값인데, 같은 대상의 바로 앞 값과 똑같은 줄이 유난히 많다."""
    out, v = [], get_number_columns(df, columns, kinds=30, most=12)
    dates = [c for c in columns if is_date(df[c])]
    day = df[dates[0]].dt.floor("D").astype("int64").to_numpy() if dates else None
    for by in _list_subject_columns(df, columns):
        code = pd.factorize(df[by])[0]
        rows = order[np.argsort(code[order], kind="stable")]
        rows = rows[code[rows] >= 0]
        who = code[rows]
        for c, x in v.items():
            if c == by:
                continue
            y = x[rows]
            near = (who[1:] == who[:-1]) & np.isfinite(y[1:]) & np.isfinite(y[:-1])
            if day is not None:  # 같은 날의 기온이 같은 것은 옮겨 적은 것이 아니다
                near &= day[rows][1:] != day[rows][:-1]
            same = near & (y[1:] == y[:-1])
            far = (who[3:] == who[:-3]) & np.isfinite(y[3:]) & np.isfinite(y[:-3])
            if near.sum() < 100 or far.sum() < 50:
                continue
            by_chance = float((y[3:] == y[:-3])[far].mean())  # 세 번 앞의 값과 같은 정도
            share = same.sum() / near.sum()
            if share < 0.1 or share < 3 * by_chance + 0.05 or by_chance > 0.3:
                continue
            here = np.zeros(len(df), bool)
            here[rows[1:][same]] = True
            text = (
                f"같은 '{by}' 의 바로 앞 '{c}' 과(와) 똑같은 값이 {int(same.sum()):,}줄({share:.0%})로 유난히 많음. "
                "새로 재지 않고 지난번 값을 그대로 옮겨 적었을 수 있음"
            )
            out.append(make_violation([c, by], "carried", here, text))
    return out


def _find_missing_turns(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """대상마다 1 부터 세는 회차인데 중간이 빠졌다."""
    out = []
    for by in _list_subject_columns(df, columns):
        for c in columns:
            if c == by or not is_number(df[c]) or df[c].isna().any() or (df[c] % 1 != 0).any() or df[c].min() != 1:
                continue
            g = df.groupby(by)[c].agg(["min", "max", "nunique", "size"])
            many = g[g["size"] >= 2]
            if len(many) < 10 or (many["min"] == 1).mean() < 0.8 or (many["nunique"] == many["size"]).mean() < 0.9:
                continue
            holes = many[many["max"] > many["nunique"]]
            # 대상마다 하나씩 느는 열이어야 한다. 빠진 곳이 더 많으면 회차가 아니라 다른 수다
            if len(holes) < 3 or (many["max"] - many["nunique"]).sum() > 0.15 * many["size"].sum():
                continue
            lost = int((holes["max"] - holes["nunique"]).sum())
            text = (
                f"'{c}' 은(는) '{by}' 마다 1 부터 차례로 세는데 {len(holes):,}곳에서 중간이 빠짐(모두 {lost:,}개). "
                "그 회차의 기록이 표에 없다는 뜻임"
            )
            out.append(make_violation([c, by], "holes", df[by].isin(holes.index).to_numpy(), text))
    return out


def _find_records_after_end(df: pd.DataFrame, columns: list[str], order: np.ndarray) -> list[dict[str, Any]]:
    """해지·퇴원처럼 끝났다고 적은 뒤에도 같은 대상의 기록이 이어진다."""
    out = []
    ends = [
        c
        for c in _list_category_columns(df, columns, 12)
        + [c for c in columns if df[c].nunique() == 2 and not is_number(df[c])]
        if not is_date(df[c]) and any(_OVER.search(str(x)) for x in df[c].dropna().unique())
    ]
    for by in _list_subject_columns(df, columns) if ends else ():
        for c in dict.fromkeys(ends):
            t = pd.DataFrame({"by": df[by].to_numpy()[order], "v": df[c].astype(str).to_numpy()[order]})
            over = t["v"].str.contains(_OVER)
            seen = over.groupby(t["by"]).cumsum() - over
            late = (seen > 0) & ~over & t["by"].notna()
            who = t.loc[late, "by"].nunique()
            if who < 3 or over.mean() > 0.5:
                continue
            here = np.zeros(len(df), bool)
            here[order[late.to_numpy()]] = True
            word = format_as_text(t.loc[over, "v"].iloc[0])
            text = (
                f"'{c}' 이(가) '{word}' 인 줄 뒤에도 같은 '{by}' 의 기록이 이어지는 것이 {who:,}개"
                f"({int(late.sum()):,}줄). "
                "되돌린 것인지 번호를 다시 쓴 것인지 알 수 없음"
            )
            out.append(make_violation([c, by], "after_end", here, text))
    return out


def _convert_to_integers(v: np.ndarray) -> np.ndarray | None:
    """끝자리를 볼 수 있게 정수로 맞춘 값(12.3 → 123, 34,000 → 34). 맞출 수 없으면 None."""
    v = v[np.isfinite(v)]
    for scale in (1, 10, 100):
        w = np.round(v * scale)
        if np.allclose(w, v * scale, atol=1e-6):
            while len(w) and (w % 10 == 0).all() and w.any():
                w = w / 10
            return w
    return None


def _find_rounding_habit(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한 사람만 어림해 적었거나, 모두가 0·5 로 어림해 적은 숫자."""
    out = []
    for c, v in get_number_columns(df, columns, kinds=20).items():
        v = np.where(v == 0, np.nan, v)  # 없었다는 0 은 어림한 것이 아니다
        if len(np.unique(v[np.isfinite(v)])) > 0.9 * np.isfinite(v).sum() and not (v[np.isfinite(v)] % 1).any():
            continue  # 줄마다 다른 번호다
        w = _convert_to_integers(v)
        if w is None or len(w) < 200 or np.ptp(w) < 25:
            continue
        rows, tens = np.flatnonzero(np.isfinite(v)), w % 10 == 0
        lone = False
        for by in _list_category_columns(df, columns, 30) if tens.mean() < 0.7 else ():
            code, names = pd.factorize(df[by].iloc[rows])
            size = np.bincount(code[code >= 0], minlength=len(names))
            share = np.bincount(code[code >= 0], tens[code >= 0], minlength=len(names)) / np.maximum(size, 1)
            only = np.flatnonzero((share >= 0.97) & (size >= LEAST))
            rest = share[(size >= LEAST) & (share < 0.97)]
            if len(only) != 1 or len(rest) < 2 or rest.max() > 0.4:
                continue
            k, lone = int(only[0]), True
            text = (
                f"'{by}' 이(가) {format_as_text(names[k])} 인 {int(size[k]):,}줄만 '{c}' 의 끝자리가 모두 0 임"
                f"(나머지는 {rest.max():.0%} 아래). 그쪽만 반올림해 적은 값일 수 있음"
            )
            out.append(make_violation([c, by], "rounded", spread_to_all_rows(rows, code == k, len(df)), text))
            break
        five = w % 5 == 0
        if lone or not 0.45 <= five.mean() < 0.97 or _MONEY.search(c):  # 값은 500원·5,000원처럼 매기는 것이 보통이다
            continue
        text = (
            f"'{c}' 의 {five.mean():.0%} 가 끝자리 0 이나 5 임(고르게 적었다면 20%쯤). "
            "눈대중으로 어림해 적은 값이 섞여 있어, 적힌 만큼 정밀하지 않을 수 있음"
        )
        out.append(make_violation([c], "heaped", spread_to_all_rows(rows, five, len(df)), text))
    return out


def _find_pile_below_limit(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """딱 떨어지는 기준(100만) 바로 아래에만 값이 몰렸다."""
    out = []
    for c, v in get_number_columns(df, columns, kinds=40).items():
        x = v[np.isfinite(v) & (v > 0)]
        if len(x) < 200:
            continue
        top = 10 ** int(np.floor(np.log10(x.max())))
        for line in sorted({m * top / d for m in (1, 2, 3, 5) for d in (1, 10)}, reverse=True):
            # 견줄 구간이 값이 있는 범위 안이어야 한다. 태어난 해가 2000 보다 작은 것은 몰린 것이 아니다
            if not np.quantile(x, 0.05) < 0.9 * line or x.max() <= 1.05 * line:
                continue
            here = (v >= 0.95 * line) & (v < line)
            under, over = ((x >= 0.9 * line) & (x < 0.95 * line)).sum(), ((x >= line) & (x < 1.05 * line)).sum()
            values, many = np.unique(v[here], return_counts=True)
            if len(values) < 8 or many.max() > 0.3 * many.sum():  # 같은 곳의 같은 값이 되풀이된 것이다
                continue
            if here.sum() < 25 or min(over, under) < 3 or here.sum() < 2 * max(under, over) + 10:
                continue
            text = (
                f"'{c}' 의 {int(here.sum()):,}줄이 {format_as_text(line)} 바로 "
                f"아래({format_as_text(0.95 * line)}~)에 몰려 있음"
                f"(그 앞 같은 폭에는 {int(under):,}줄, 바로 위에는 {int(over):,}줄). "
                "기준을 넘지 않으려고 맞추거나 나누어 적었을 수 있음"
            )
            out.append(make_violation([c], "just_below", here, text))
            break
    return out


def _find_meaningful_codes(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """줄마다 다른 번호이지만 조각마다 뜻이 있는 것으로 보이는 번호."""
    out = []
    dates = [c for c in columns if is_date(df[c])]
    for c in columns:
        if is_date(df[c]) or is_number(df[c]) or df[c].nunique() < 0.5 * len(df):
            continue
        text = df[c].dropna().astype(str)
        if text.str.contains(r"\s|\d:\d|^\d{1,4}[-./]\d{1,2}[-./]\d{1,4}$").mean() > 0.2:  # 주소나 때는 번호가 아니다
            continue
        parts = {k: p for k, p in split_into_parts(df[c]).items() if "토막" in k}
        month = next(
            (
                (k, d)
                for k, p in parts.items()
                for d in dates
                for fmt in ("%y%m", "%Y%m", "%Y", "%m")
                if p.nunique() > 2 and (p == df[d].dt.strftime(fmt)).mean() > 0.9
            ),
            None,
        )
        if len(parts) < 2 and not month:
            continue
        listed = ", ".join(
            f"{k}({', '.join(map(str, p.dropna().unique()[:3]))}{' 등' if p.nunique() > 3 else ''})"
            for k, p in list(parts.items())[:4]
        )
        text = f"'{c}' 은(는) 줄마다 다른 번호이지만 조각마다 뜻이 있어 보임: {listed}"
        text += f". {month[0]}은 '{month[1]}' 의 달과 같음" if month else ""
        out.append(make_violation([c], "pieces", df[c].notna().to_numpy(), text))
    return out


def find_category_oddities(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한 종류에서만 다른 것과 끝자리의 버릇. column_pair_oddities 의 약속과 같은 꼴로 돌려준다."""
    return [
        *_find_reversed_relation(df, columns),
        *_find_different_rule(df, columns),
        *_find_copied_in_one_place(df, columns),
        *_find_rounding_habit(df, columns),
        *_find_pile_below_limit(df, columns),
        *_find_meaningful_codes(df, columns),
    ]


def find_subject_oddities(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """같은 대상의 여러 줄을 이어 보아야 드러나는 것. 줄을 골라 보면 이어지지 않아 모든 줄을 본다."""
    order = sort_by_time(df, columns)
    return [
        *_find_copied_from_previous(df, columns, order),
        *_find_missing_turns(df, columns),
        *_find_records_after_end(df, columns, order),
    ]
