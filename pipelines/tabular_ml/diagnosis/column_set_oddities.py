"""여러 열을 한 묶음으로 보아야 드러나는 것 — 나란한 문항, 같은 보기에서 고른 두 답, 품고 품기는 이름, 되풀이해 센 줄.

한 열씩 보면 모두 멀쩡하다. 값은 하나도 바꾸지 않는다.
"""

from __future__ import annotations

import re
from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.rule_violations import get_number_columns, make_violation
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text
from pipelines.tabular_ml.diagnosis.value_part_oddities import POINTS_AT

LEAST = 20
_NUMBERED = re.compile(r"(.*?)[\s_]*(\d{1,3})\Z")
_NOT_MEASURED = re.compile(r"추정|어림|짐작|보정값|대체값|예상값|estimat|imput|approx|interpolat", re.IGNORECASE)
# 수량이 많아 금액이 큰 것은 당연하다. 여러 건을 합쳤다는 이름일 때만 말한다
_PUT_TOGETHER = re.compile(
    r"건수|포함|묶음|합친|합산|합배송|merged|bundled|combined|n_?(?:items|orders)", re.IGNORECASE
)
_LASTS = re.compile(r"\d+\s?(?:년|개월|달|주|일|시간|분|초|h|m|s)\b")  # '1년 1개월'은 '1년' 안에 든 것이 아니다
_TURNS = re.compile(r"방향|방위|각도|풍향|heading|bearing|azimuth|direction|wind_?dir|angle", re.IGNORECASE)


def _find_question_sets(df: pd.DataFrame, columns: list[str]) -> list[list[str]]:
    """이름이 번호만 다르고 같은 점수로 답한 문항들."""
    sets: dict[str, list[str]] = {}
    for c in columns:
        if (m := _NUMBERED.fullmatch(c)) and m.group(1) and is_number(df[c]) and 3 <= df[c].nunique() <= 11:
            sets.setdefault(m.group(1), []).append(c)
    return [s for s in sets.values() if len(s) >= 4]


def _find_careless_answers(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """모든 문항에 같은 답을 찍은 줄, 한 문항만 거꾸로 움직이는 것, 어느 문항부터 끝까지 빈 줄."""
    out = []
    for names in _find_question_sets(df, columns):
        v = df[names].to_numpy(dtype=float, na_value=np.nan)
        blank, name = np.isnan(v), f"{names[0]}~{names[-1]}"
        whole = ~blank.any(axis=1)
        if whole.sum() < 100:
            continue
        flat = whole & (np.nanmax(np.where(blank, -np.inf, v), axis=1) == np.nanmin(np.where(blank, np.inf, v), axis=1))
        rest = v[whole & ~flat]
        # 서로 닮은 문항이라 저절로 모두 같아졌다면, 하나만 다른 줄이 모두 같은 줄보다 많다
        middle = np.nanmedian(np.where(whole[:, None], v, 0), axis=1)
        nearly = whole & ((v != middle[:, None]).sum(axis=1) == 1)
        if flat.sum() >= LEAST and flat.sum() > nearly.sum():
            text = (
                f"{name} {len(names)}문항에 모두 똑같은 답을 적은 줄이 {int(flat.sum()):,}줄 있음. "
                "읽지 않고 한 번호로 찍은 답일 수 있어, 문항끼리 실제보다 가까워 보임"
            )
            out.append(make_violation(list(names), "straight", flat, text))
        r = np.corrcoef(rest.T)
        others = (r.sum(axis=1) - 1) / (len(names) - 1)
        for i in np.flatnonzero(others < -0.15):
            left = np.delete(np.arange(len(names)), i)
            if (r[np.ix_(left, left)][np.triu_indices(len(left), 1)]).mean() > 0.2 and (others < -0.15).sum() == 1:
                text = (
                    f"'{names[i]}' 만 나머지 {len(names) - 1}문항과 거꾸로 움직임. 반대로 뒤집어 물은 문항일 수 있어, "
                    "그대로 더하거나 평균 내면 점수가 서로 지워짐"
                )
                out.append(make_violation([names[i], *(names[j] for j in left)], "reversed", whole, text))
        some = blank.any(axis=1) & ~blank.all(axis=1)
        tail = some & (np.diff(blank.astype(int), axis=1) >= 0).all(axis=1)  # 한 번 비면 끝까지 빈다
        if tail.sum() >= LEAST and tail.sum() >= 0.8 * some.sum():
            text = (
                f"{name} 가운데 어느 문항부터 끝까지 모두 빈 줄이 {int(tail.sum()):,}줄 있음. "
                "중간에 그만둔 답일 수 있어, 뒤쪽 문항은 끝까지 남은 사람만의 답임"
            )
            out.append(make_violation(list(names), "gave_up", tail, text))
    return out


def _find_same_picks(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """같은 보기에서 하나씩 고른 두 열(1순위 · 2순위)은 거의 늘 다른데 몇 줄만 같다."""
    out = []
    names = [c for c in columns if not is_date(df[c]) and not is_number(df[c]) and 3 <= df[c].nunique() <= 60]
    kinds = {c: set(df[c].dropna().astype(str)) for c in names}
    for a, b in combinations(names, 2):
        if len(kinds[a] & kinds[b]) < 0.8 * len(kinds[a] | kinds[b]):
            continue
        x, y = df[a].astype(str), df[b].astype(str)
        both = (df[a].notna() & df[b].notna()).to_numpy()
        same = both & (x == y).to_numpy()
        chance = sum((x[both] == k).mean() * (y[both] == k).mean() for k in kinds[a])
        share = same.sum() / max(1, both.sum())
        if both.sum() < 100 or same.sum() < 3 or share > 0.4 * chance:
            continue
        text = (
            f"'{a}' 과(와) '{b}' 은(는) 같은 보기에서 고르는데 거의 늘 서로 다르고 {int(same.sum()):,}줄만 똑같음. "
            "같은 것을 두 번 고를 수 없는 물음이면 잘못 적은 줄임"
        )
        out.append(make_violation([b, a], "same_pick", same, text, 1 - share))
    return out


def _find_nested_names(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """'서울' 과 '서울 강남구' 가 한 열에 있다. 큰 묶음이 작은 묶음을 품고 있어 서로 견주면 겹쳐 센다."""
    out = []
    for c in columns:
        if is_date(df[c]) or is_number(df[c]) or not 4 <= df[c].nunique() <= 300:
            continue
        kinds = [k for k in df[c].dropna().astype(str).unique() if len(k) >= 2]
        if len(df) < 5 * len(kinds) or any(len(k) > 40 for k in kinds):  # 되풀이되는 이름이 아니라 글이다
            continue
        kinds = [k for k in kinds if not _LASTS.match(k)]
        wide = {k: [x for x in kinds if re.match(rf"{re.escape(k)}[\s>/\-·]+\S", x)] for k in kinds}
        wide = {k: x for k, x in wide.items() if x and len(k) <= 20}
        inside = {x for v in wide.values() for x in v}
        if (
            max(map(len, wide.values()), default=0) < 2
            or len(wide) < 2
            or len(inside) < 3
            or len(inside) + len(wide) < 0.4 * len(kinds)
        ):
            continue
        k, x = next(iter(wide.items()))
        here = df[c].astype(str).isin(set(wide)).to_numpy()
        text = (
            f"'{c}' 에 '{k}' 처럼 큰 묶음과 '{x[0]}' 처럼 그 안에 든 작은 묶음이 섞여 있음({int(here.sum()):,}줄은 큰 "
            "묶음만 적음). 그대로 견주면 겹쳐 셈"
        )
        out.append(make_violation([c], "levels", here, text))
    return out


def _find_double_counted_rows(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """다른 줄을 가리키는 번호(윗주문번호)가 있고, 가리킨 줄들의 금액을 더하면 그 줄의 금액이 된다."""
    out = []
    ids = [c for c in columns if not is_date(df[c]) and df[c].is_unique and df[c].notna().all()]
    amounts = get_number_columns(df, columns)
    for own, up in permutations(ids[:3] + [c for c in columns if c not in ids and POINTS_AT.search(c)][:8], 2):
        if own not in ids or up in ids:
            continue
        there = df[up].notna().to_numpy()
        if there.sum() < LEAST or there.all() or not df[up][there].astype(str).isin(set(df[own].astype(str))).all():
            continue
        parent = df[own].astype(str).isin(set(df[up][there].astype(str))).to_numpy()
        text = ""
        for c, v in amounts.items():
            parts = pd.Series(v[there]).groupby(df[up][there].astype(str).to_numpy()).sum()
            mine = pd.Series(v[parent], index=df[own][parent].astype(str))
            if np.isclose(parts.reindex(mine.index), mine, rtol=0.01).mean() > 0.9:
                text = f", 그 줄들의 '{c}' 을(를) 더하면 윗줄의 '{c}' 과(와) 같음. 모두 더하면 두 번 세게 됨"
                break
        text = (
            f"'{up}' 은(는) 같은 표의 '{own}' 을(를) 가리킴. {int(there.sum()):,}줄은 다른 {int(parent.sum()):,}줄에 "
            f"딸린 줄(구성품)임{text or '. 함께 세면 겹칠 수 있음'}"
        )
        out.append(make_violation([up, own], "part_of", there | parent, text))
    return out


def _find_merged_rows(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """보통은 1 인 수(포함 건수)가 몇 줄에서만 크고, 그만큼 금액도 커진다. 여러 건을 한 줄로 합친 것이다."""
    out = []
    for c in columns:
        if is_date(df[c]) or not is_number(df[c]) or not _PUT_TOGETHER.search(c):
            continue
        n = df[c].to_numpy(dtype=float, na_value=np.nan)
        one, more = n == 1, n > 1
        if not 0.5 <= one.mean() <= 0.97 or one.sum() + more.sum() < 0.99 * len(df) or more.sum() < LEAST:
            continue
        for a, v in get_number_columns(df, [x for x in columns if x != c]).items():
            if np.nanmin(v) <= 0:
                continue
            usual = np.nanmedian(v[one])
            each = v[more] / n[more] / usual
            if np.nanmean(np.abs(each - 1) < 0.3) < 0.8 or np.nanmedian(n[more]) < 2:
                continue
            text = (
                f"'{c}' 이(가) 2 이상인 {int(more.sum()):,}줄은 '{a}' 도 그 수만큼 비례해 큼. 여러 건을 합친 줄이라 "
                f"한 줄의 크기가 다르며, 견주려면 '{c}' 으로 나눈 한 건당 값을 봐야 함"
            )
            out.append(make_violation([c, a], "merged", more, text))
            break
    return out


def _find_reversed_in_groups(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """통틀어 보면 함께 커지는데 묶음마다 나눠 보면 모두 거꾸로다."""
    out, v = [], get_number_columns(df, columns)
    for by in (c for c in columns if not is_date(df[c]) and not is_number(df[c]) and 2 <= df[c].nunique() <= 12):
        code = pd.factorize(df[by])[0]
        size = np.bincount(code[code >= 0])
        if size.min() < 30:
            continue
        for a, b in combinations(v, 2):
            ok = np.isfinite(v[a]) & np.isfinite(v[b]) & (code >= 0)
            if ok.sum() < 100 or np.std(v[a][ok]) == 0 or np.std(v[b][ok]) == 0:
                continue
            whole = np.corrcoef(v[a][ok], v[b][ok])[0, 1]
            if abs(whole) < 0.3:
                continue
            inside = []
            for k in range(len(size)):
                x, y = v[a][ok & (code == k)], v[b][ok & (code == k)]
                inside.append(np.corrcoef(x, y)[0, 1] if len(x) >= 30 and np.std(x) and np.std(y) else np.nan)
            if not np.nanmax(np.array(inside) * np.sign(whole)) < -0.3 or np.isnan(inside).any():
                continue
            way = ("함께 커지는데", "작아짐") if whole > 0 else ("거꾸로인데", "함께 커짐")
            text = (
                f"'{a}' 과(와) '{b}' 은(는) 통틀어 보면 {way[0]} '{by}' 마다 나눠 보면 모두 반대로 {way[1]}. "
                f"'{by}' 을(를) 함께 보지 않으면 결론이 뒤집힘"
            )
            out.append(make_violation([a, b, by], "flips", ok, text))
    return out


def _find_ratio_outliers(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """거리와 시간처럼 함께 커지는 두 수를 나눈 값이 몇 줄에서만 뚝 떨어져 있다. 하나씩 보면 흔한 값이다."""
    out, v = [], get_number_columns(df, columns)
    for a, b in combinations(v, 2):
        ok = np.isfinite(v[a]) & np.isfinite(v[b]) & (v[a] > 0) & (v[b] > 0)
        if ok.sum() < 200 or ok.sum() < 0.9 * np.isfinite(v[a]).sum():
            continue
        x, y = np.log(v[a][ok]), np.log(v[b][ok])
        r = x - y
        mid = np.median(r)
        wide = 1.4826 * np.median(np.abs(r - mid))
        # 두 수가 저마다 흩어진 것보다 나눈 값이 훨씬 고르다. 서로 매인 수라야 나눈 값에 뜻이 있다
        if wide == 0 or wide > 0.6 * min(np.std(x), np.std(y)) or np.corrcoef(x, y)[0, 1] < 0.5:
            continue
        far = np.abs(r - mid) > max(4.5 * wide, np.log(2.5))
        near = np.abs(r - mid)[~far].max()
        if not 3 <= far.sum() <= 0.06 * ok.sum() or np.abs(r - mid)[far].min() < 1.15 * near:
            continue
        one_side = np.sign(r[far] - mid)
        if abs(one_side.mean()) < 0.8:
            continue
        inside = [(q[far] >= np.quantile(q[~far], 0.005)) & (q[far] <= np.quantile(q[~far], 0.995)) for q in (x, y)]
        if min(m.mean() for m in inside) < 0.7:  # 한 열만 보아도 먼 값이면 이미 드러난다
            continue
        mask = np.zeros(len(df), bool)
        mask[np.flatnonzero(ok)[far]] = True
        times = float(np.exp(abs(np.median(r[far]) - mid)))
        side = "배" if one_side[0] > 0 else "분의 1"
        text = (
            f"'{a}' 을(를) '{b}' (으)로 나눈 값이 {int(far.sum()):,}줄만 보통의 {times:,.1f}{side}"
            "로 동떨어짐. 하나씩 보면 흔한 값이지만 함께 보면 있기 어려운 짝이라, 둘 가운데 하나가 틀렸을 수 있음"
        )
        out.append(make_violation([a, b], "ratio", mask, text))
    return out


def _find_copied_targets(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """목표와 잰 값은 조금씩 다르기 마련인데, 꼭 같은 줄만 유난히 많다. 재지 않고 옮겨 적은 것일 수 있다."""
    out, v = [], get_number_columns(df, columns, kinds=1)
    for a, b in permutations(v, 2):
        if df[a].nunique() > df[b].nunique() or df[b].nunique() < 20:
            continue
        ok = np.isfinite(v[a]) & np.isfinite(v[b]) & (v[a] != 0)  # 0 끼리 같은 것은 옮겨 적은 것이 아니다
        if ok.sum() < 200 or not 0.8 < np.median(v[b][ok]) / (np.median(v[a][ok]) or np.nan) < 1.25:
            continue
        if np.std(v[a][ok]) == 0 or np.std(v[b][ok]) == 0 or np.corrcoef(v[a][ok], v[b][ok])[0, 1] < 0.5:
            continue
        gap = (v[b] - v[a])[ok]
        steps = np.diff(np.unique(np.round(v[b][np.isfinite(v[b])], 6)))
        if len(gap) < 200 or not len(steps):
            continue
        step, same = float(steps.min()), int((gap == 0).sum())
        if same < LEAST or not 0.03 <= same / len(gap) <= 0.8:
            continue
        near = int(((np.abs(gap) > 0) & (np.abs(gap) <= 5.5 * step)).sum()) / 10  # 바로 옆 값 하나에 있는 줄 수
        if same < 8 * max(near, 1) or (gap[gap != 0] > 0).mean() in (0.0, 1.0):  # 한쪽으로만 다르면 막힌 값이다
            continue
        mask = ok & (v[b] == v[a])
        text = (
            f"'{b}' 이(가) '{a}' 과(와) 끝자리까지 똑같은 줄이 {same:,}줄로 유난히 많음(조금 다른 값은 저마다 "
            f"{near:,.0f}줄쯤). 재지 않고 '{a}' 을(를) 그대로 옮겨 적은 값일 수 있음"
        )
        out.append(make_violation([b, a], "same_as", mask, text))
    return out


def _find_flat_places(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """다른 곳에서는 오르내리는 숫자가 한 곳에서만 늘 같은 값이거나, 0 이 한 곳에서만 나온다."""
    out, v = [], get_number_columns(df, columns)
    for by in (c for c in columns if not is_date(df[c]) and not is_number(df[c]) and 3 <= df[c].nunique() <= 60):
        code, names = pd.factorize(df[by])
        for c, x in v.items():
            ok = np.isfinite(x) & (code >= 0)
            size = np.bincount(code[ok], minlength=len(names))
            if (size >= LEAST).sum() < 3:
                continue
            kinds = pd.Series(x[ok]).groupby(code[ok]).nunique().reindex(range(len(names)), fill_value=0).to_numpy()
            flat = np.flatnonzero((size >= LEAST) & (kinds == 1))
            others = kinds[(size >= LEAST) & (kinds > 1)]
            year = ok.any() and 1900 <= np.nanmin(x) and np.nanmax(x) <= 2100 and not (x[ok] % 1).any()
            if len(flat) == 1 and len(others) >= 2 and others.min() >= 10 and not year:
                here = ok & (code == flat[0])
                value = format_as_text(float(x[here][0]))
                if value != "0":
                    text = (
                        f"'{by}' 이(가) {format_as_text(names[flat[0]])} 인 {int(here.sum()):,}줄만 '{c}' "
                        f"이(가) 늘 {value} "
                        "(으)로 같음. 재지 않고 정해 둔 값을 적었을 수 있음"
                    )
                    out.append(make_violation([c, by], "one_flat", here, text))
                    continue
            zero = ok & (x == 0)
            if zero.sum() >= 5 and np.nanmin(x[ok & ~zero]) > 0:
                at = np.flatnonzero(np.bincount(code[zero], minlength=len(names)))
                share = zero.sum() / size[at[0]]
                if len(at) != 1 or share > 0.9 or (size[at[0]] / size.sum()) ** zero.sum() > 1e-4:
                    continue
                low = np.quantile(x[ok & ~zero], 0.01)
                if low < 0.15 * np.median(x[ok & ~zero]):  # 0 가까이까지 이어지는 값이면 진짜 0 일 수 있다
                    continue
                text = (
                    f"'{c}' 의 0 은 '{by}' 이(가) {format_as_text(names[at[0]])} 인 줄에서만 "
                    f"{int(zero.sum()):,}번 나옴. "
                    "그 종류에는 해당하지 않아 0 이거나, 재지 못한 것을 0 으로 적었을 수 있음"
                )
                out.append(make_violation([c, by], "one_zero", zero, text))
    return out


def _find_estimated_rows(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """'추정' 이라고 따로 표시해 둔 줄."""
    out = []
    for c in columns:
        if is_date(df[c]) or is_number(df[c]) or not 2 <= df[c].nunique() <= 8:
            continue
        kinds = [k for k in df[c].dropna().unique() if _NOT_MEASURED.search(str(k))]
        here = df[c].isin(kinds).to_numpy()
        if kinds and here.sum() >= 3 and here.mean() < 0.9:
            text = (
                f"'{c}' 이(가) {format_as_text(kinds[0])} 인 {int(here.sum()):,}줄은 실제로 잰 값이 아니라 "
                "어림한 값이라고 "
                "적혀 있음. 잰 값과 섞어 쓰면 흩어진 정도가 틀림"
            )
            out.append(make_violation([c], "guessed", here, text))
    return out


def _find_mixed_signs(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한 종류(환급)만 어떤 줄은 빼기로, 어떤 줄은 더하기로 적었다. 크기는 서로 비슷하다."""
    out = []
    for c, v in get_number_columns(df, columns).items():
        ok = np.isfinite(v) & (v != 0)
        size = np.median(np.abs(v[ok])) if ok.any() else 0
        # 0 을 사이에 두고 이어지는 값(증감률)이면 부호가 섞이는 것이 당연하다
        if (v[ok] < 0).sum() < LEAST or (np.abs(v[ok]) < 0.1 * size).mean() > 0.08:
            continue
        for by in (x for x in columns if not is_date(df[x]) and not is_number(df[x]) and 2 <= df[x].nunique() <= 8):
            code, names = pd.factorize(df[by])
            share = [
                (v[ok & (code == k)] < 0).mean() if (ok & (code == k)).sum() >= LEAST else 0 for k in range(len(names))
            ]
            mixed = [k for k, x in enumerate(share) if 0.03 <= x <= 0.97]
            if len(mixed) != 1 or not any(x in (0, 1) for x in share):
                continue
            here = ok & (code == mixed[0])
            less, more = here & (v < 0), here & (v > 0)
            if min(less.sum(), more.sum()) < 5 or not 0.5 < -np.median(v[less]) / np.median(v[more]) < 2:
                continue
            text = (
                f"'{by}' 이(가) {format_as_text(names[mixed[0]])} 인 줄은 '{c}' 의 부호가 제각각임(음수 "
                f"{int(less.sum()):,}줄, 양수 {int(more.sum()):,}줄, 크기는 비슷함). 그대로 더하면 서로 지워짐"
            )
            out.append(make_violation([c, by], "signs", less if less.sum() < more.sum() else more, text))
            break
    return out


def _find_none_conflicts(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """'없음' 표시는 나머지 표시가 모두 0 일 때만 1 인데, 몇 줄은 둘 다 1 이다."""
    marks = [c for c in columns if is_number(df[c]) and df[c].notna().all() and set(df[c].unique()) == {0, 1}][:20]
    out = []
    if len(marks) < 4:
        return out
    m = df[marks].to_numpy() == 1
    for i, c in enumerate(marks):
        one = m[:, i]
        if one.sum() < LEAST:
            continue
        # 이 표시가 1 이면 거의 켜지지 않는 다른 표시들
        rest = [j for j in range(len(marks)) if j != i and m[one, j].mean() < 0.35 * m[~one, j].mean()]
        if len(rest) < 3:
            continue
        others = m[:, rest].any(axis=1)
        both, neither = one & others, ~one & ~others
        if not 3 <= both.sum() <= 0.25 * one.sum() or neither.sum() > 0.05 * len(df):
            continue
        names = ", ".join(marks[j] for j in rest[:4])
        text = (
            f"'{c}' 은(는) {names} 이(가) 모두 0 일 때만 1 인 표시인데 {int(both.sum()):,}줄은 다른 것과 함께 1 임. "
            "둘이 동시에 맞을 수 없어 하나는 잘못 표시한 것임"
        )
        out.append(make_violation([c, *(marks[j] for j in rest)], "none_too", both, text))
    return out


def _find_verdict_conflicts(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """아래 기준과 위 기준 사이면 정상이라고 적는데, 몇 줄은 값과 판정이 맞지 않는다."""
    out, v = [], get_number_columns(df, columns, kinds=1)
    words = [c for c in columns if not is_date(df[c]) and df[c].nunique() == 2]
    for low, high in permutations(v, 2):
        ok = np.isfinite(v[low]) & np.isfinite(v[high])
        if not words or ok.sum() < 100 or not (v[low][ok] < v[high][ok]).all():
            continue
        if max(df[low].nunique(), df[high].nunique()) > 30:  # 기준은 몇 가지뿐이다. 줄마다 다른 두 수는 기준이 아니다
            continue
        for x in (c for c in v if c not in (low, high) and df[c].nunique() > 20):
            use = ok & np.isfinite(v[x])
            inside = (v[x] >= v[low]) & (v[x] <= v[high])
            above, below = use & (v[x] > v[high]), use & (v[x] < v[low])
            if min(above.sum(), below.sum(), (inside & use).sum()) < 10:
                continue
            for c in (w for w in words if w not in (low, high, x)):
                known = use & df[c].notna().to_numpy()
                first = (df[c] == df[c].dropna().iloc[0]).to_numpy()
                match = (first == inside)[known].mean()
                first, match = (first, match) if match > 0.5 else (~first, 1 - match)
                sides = [(~first)[known & side].mean() for side in (above, below)]
                usual = max(first[known].mean(), 1 - first[known].mean())  # 늘 한쪽으로만 답해도 이만큼은 맞는다
                # 위로도 아래로도 벗어났다고 적어야 두 기준으로 가른 것이다
                if not max(0.9, 1 - (1 - usual) / 3) <= match < 1 or min(sides) < 0.7:
                    continue
                wrong = known & (first != inside)
                if wrong.sum() < 3:
                    continue
                text = (
                    f"'{c}' 은(는) '{x}' 이(가) '{low}' 과(와) '{high}' 사이인지로 정해지는데 {int(wrong.sum()):,}줄은 "
                    "범위와 판정이 반대임. 값이나 판정 가운데 하나를 잘못 적었을 수 있음"
                )
                out.append(make_violation([c, x, low, high], "verdict", wrong, text, float(match)))
    return out


def _find_transformed_numbers(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한 바퀴 도는 각도, 이미 평균 0 · 흩어짐 1 로 바꾼 값, 끝자리가 지워진 긴 번호."""
    out = []
    for c in columns:
        if is_date(df[c]):
            continue
        if not is_number(df[c]):
            text = df[c].dropna().astype(str)
            long = text[text.str.fullmatch(r"\d{16,}")]
            if len(long) >= max(LEAST, 0.9 * len(text)):
                ends = long.str.len() - long.str.rstrip("0").str.len()
                need = (long.str.len() - 15).clip(lower=1)
                if ((ends >= need) & (ends > 0)).mean() > 0.95 and long.str.len().max() > 15:
                    twice = int(long.duplicated().sum())
                    say = (
                        f"'{c}' 의 16자리가 넘는 번호가 모두 0 으로 끝남. 엑셀은 15자리까지만 기억해 뒤를 "
                        f"0 으로 바꾸므로, 뒷자리가 지워져 다른 번호와 같아졌을 수 있음(겹치는 번호 {twice:,}줄)"
                    )
                    out.append(make_violation([c], "lost_digits", df[c].notna().to_numpy(), say))
            continue
        x = df[c].dropna().astype(float)
        if len(x) < 200:
            continue
        if _TURNS.search(c) and x.min() >= 0 and 300 < x.max() <= 360 and (x < 30).any() and (x > 330).any():
            say = (
                f"'{c}' 은(는) 한 바퀴 도는 각도로 보임. 0도와 359도는 바로 옆인데 숫자로는 양 끝이라, 그대로 "
                "평균 내면 엉뚱한 방향이 나옴"
            )
            out.append(make_violation([c], "turns", df[c].notna().to_numpy(), say))
        elif abs(x.mean()) < 0.01 and abs(x.std() - 1) < 0.01 and x.nunique() > 50:
            say = f"'{c}' 은(는) 평균이 0, 흩어진 정도가 1 임. 이미 표준화한 값이라 원래 단위의 크기는 알 수 없음"
            out.append(make_violation([c], "standard", df[c].notna().to_numpy(), say))
    return out


def find_set_oddities(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """column_pair_oddities 의 약속과 같은 꼴로 돌려준다."""
    return [
        *_find_careless_answers(df, columns),
        *_find_same_picks(df, columns),
        *_find_none_conflicts(df, columns),
        *_find_verdict_conflicts(df, columns),
        *_find_mixed_signs(df, columns),
        *_find_nested_names(df, columns),
        *_find_merged_rows(df, columns),
        *_find_reversed_in_groups(df, columns),
        *_find_ratio_outliers(df, columns),
        *_find_copied_targets(df, columns),
        *_find_flat_places(df, columns),
        *_find_estimated_rows(df, columns),
        *_find_transformed_numbers(df, columns),
    ]


def find_row_links(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """줄이 다른 줄을 가리키는 것. 줄을 골라 보면 짝이 사라져 모든 줄을 본다."""
    return _find_double_counted_rows(df, columns)
