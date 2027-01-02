"""자료의 기본 사실 — 한 줄을 구별하는 번호, 기간, 되풀이되는 대상, 계산으로 나온 열, 서로 맞지 않는 값.

누가 보아도 같은 답이 나오는 것만 계산해 적는다. 뜻을 헤아려야 하는 것은 AI 가, 고치는 것은 전처리 단계가 한다.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.calculation_cache import cache_by_content
from pipelines.tabular_ml.diagnosis.column_checks import ENTITY_NAME, ID_NAME, has_decimals, is_date, is_number
from pipelines.tabular_ml.diagnosis.column_names import get_readable_name, is_named_like
from pipelines.tabular_ml.diagnosis.diagnosis_format import ColumnFact, Plan
from pipelines.tabular_ml.diagnosis.diagnosis_report import DiagnosisReport, join_names

Facts = dict[str, Any]

_MOST_NUMBERS = 60  # 서로 견줄 숫자 열의 수. 60개라도 400줄만 보아 1초 안에 끝난다
_FITS = 0.95  # 이만큼의 줄에서 맞으면 그 식으로 만든 열이다
_BIRTH = re.compile(  # 자료를 모은 때가 아니라 그 대상이 생긴 때
    r"(?i)생년|생일|출생|birth|dob|(?:제조|생산|건축|준공|설립|개업|창업|연식|모델)\s*(?:일|연도|년도|년|월)"
    r"|연식|(?:built|model|found|made|manufactur|establish|construct)\w*[_\s]*(?:year|yr|date|in)|(?:year|yr)[_\s]*(?:built|made|found)"
)
_YEAR_NAME = re.compile(r"(?i)연도|년도|^년$|year|yyyy")
_LOW_HIGH = (
    ("최저", "최고"), ("최소", "최대"), ("하한", "상한"), ("이완기", "수축기"), ("minimum", "maximum"), ("min", "max"),
    ("lower", "upper"), ("low", "high"), ("diastolic", "systolic"), ("dbp", "sbp"),
)  # fmt: skip
_UNITS = (  # 한 열이 이 가운데 한 묶음의 말로만 되어 있으면 단위를 적은 열이다. 수는 서로의 크기
    {"원": 1, "천원": 1e3, "만원": 1e4, "십만원": 1e5, "백만원": 1e6, "천만원": 1e7, "억원": 1e8, "억": 1e8},
    {"mg": 1e-3, "g": 1, "kg": 1e3, "t": 1e6, "ton": 1e6, "톤": 1e6, "lb": 453.6, "lbs": 453.6, "oz": 28.35,
     "밀리그램": 1e-3, "그램": 1, "킬로그램": 1e3, "근": 600},
    {"mm": 1, "cm": 10, "m": 1e3, "km": 1e6, "in": 25.4, "inch": 25.4, "ft": 304.8, "yd": 914.4, "mi": 1.609e6,
     "mile": 1.609e6, "밀리미터": 1, "센티미터": 10, "미터": 1e3, "킬로미터": 1e6, "인치": 25.4},
    {"ml": 1, "cc": 1, "㎖": 1, "dl": 100, "l": 1e3, "ℓ": 1e3, "kl": 1e6, "gal": 3785, "밀리리터": 1, "리터": 1e3},
    {"ms": 1e-3, "초": 1, "sec": 1, "분": 60, "min": 60, "시간": 3600, "hr": 3600, "hour": 3600, "일": 86400,
     "day": 86400, "주": 604800, "week": 604800, "개월": 2.63e6, "month": 2.63e6, "년": 3.16e7, "year": 3.16e7},
    {"wh": 1, "kwh": 1e3, "mwh": 1e6, "gwh": 1e9},
    {"w": 1, "kw": 1e3, "mw": 1e6, "gw": 1e9},
)  # fmt: skip
_CURRENCY = frozenset(
    "krw usd eur jpy cny gbp hkd twd sgd thb vnd idr inr aud cad chf nzd php myr rub brl mxn sek nok dkk pln try aed"
    " sar 원 달러 엔 유로 위안 파운드 원화 엔화 미국달러 ₩ $ € ¥ £ us$".split()
)
_APART = 20  # 단위에 따라 보통 값이 이만큼 다르면 같은 잣대로 잰 값이 아니다
_LIKE_UNITS = 1.4  # 보통 값의 차이가 두 단위의 크기 차이와 이 배율 안에서 같으면 그 단위로 적은 값이다
_PAIR = 0.2  # 어긋난 줄이 이보다 많으면 최저·최고의 짝이 아니라 이름만 비슷한 열이다


def collect_facts(
    work: pd.DataFrame, columns: list[ColumnFact], plan: Plan, pii: dict[str, str], computed: list[dict[str, Any]]
) -> Facts:
    """표 하나의 기본 사실. 없는 것은 열쇠가 없다. computed: ``find_computed`` 가 찾은 것."""
    open_columns = [c for c in columns if c["name"] not in pii and c["kind"] != "empty"]
    found = {
        "key": find_key(work, open_columns, plan),
        "period": find_period(work, open_columns, plan),
        "repeats": _count_repeats(work, plan),
        "computed": computed,
        "upside_down": find_upside_down(work, open_columns),
        "split_answer": find_split_answer(work, open_columns),
        "whole": find_whole(work, open_columns),
        "nested": find_nested(work, open_columns),
        "units": plan.get("unit_by") or None,
        "same_order": find_same_order(work, open_columns),
    }
    return {k: v for k, v in found.items() if v}


SAME_ORDER = 0.98  # 두 열의 순서가 이만큼 같으면 한 값을 달리 적은 것이다(임금과 로그 임금, 섭씨와 화씨)
_ORDER_COLUMNS, _ORDER_ROWS = 200, 5000


def find_same_order(work: pd.DataFrame, columns: list[ColumnFact]) -> list[list[str]]:
    """값의 순서가 거의 같은 숫자 열 쌍. 하나가 결과이면 다른 하나는 같은 결과를 달리 적은 것이다."""
    names = [c["name"] for c in columns if c["kind"] == "number" and c["n_unique"] > 2][:_ORDER_COLUMNS]
    if len(names) < 2:
        return []
    ranks = work[names].head(_ORDER_ROWS).apply(pd.to_numeric, errors="coerce").rank()
    ranks = ranks.loc[:, ranks.notna().mean() > 0.5]
    if ranks.shape[1] < 2:
        return []
    rho = ranks.fillna(ranks.mean()).corr().abs().to_numpy()
    cols = list(ranks.columns)
    pairs = [[cols[i], cols[j]] for i in range(len(cols)) for j in range(i + 1, len(cols)) if rho[i, j] >= SAME_ORDER]
    return pairs[:50]


# ---------------------------------------------------------------------------
# 줄과 때
# ---------------------------------------------------------------------------
def find_key(work: pd.DataFrame, columns: list[ColumnFact], plan: Plan) -> dict[str, Any] | None:
    """한 줄을 구별하는 열. {"columns": [...], "twice": 번호가 겹친 줄 수, "clash": 그중 내용이 다른 줄 수}."""
    n = len(work)
    marks = [
        c for c in columns
        if c["n_unique"] >= 0.9 * max(1, n - c["n_missing"]) and c["missing"] <= 0.05 and c["kind"] != "date"
        and (c["role"] == "id" or is_named_like(ENTITY_NAME, c["name"]) or is_named_like(ID_NAME, c["name"]))
        and not (c["kind"] == "number" and has_decimals(work[c["name"]]))
    ]  # fmt: skip
    if len(marks) > 1:  # 행 번호(rownames · index 의 1, 2, 3 …)는 진짜 번호 열이 있으면 그 열에 자리를 내준다
        # 대상 번호라고 이름에 적힌 열(customer_id 1, 2, 3 …)은 차례대로 매겼어도 행 번호가 아니다
        marks = [
            c for c in marks if is_named_like(ENTITY_NAME, c["name"]) or not _is_row_number(work[c["name"]])
        ] or marks
    if marks:
        best = max(marks, key=lambda c: (is_named_like(ENTITY_NAME, c["name"]) or is_named_like(ID_NAME, c["name"]),
                                         c["n_unique"]))  # fmt: skip
        names = [best["name"]]
    else:
        names = [c for c in (plan.get("group_column"), plan.get("time_column")) if c in work]
        if len(names) < 2 or work.duplicated(names).mean() > 0.1:
            return None
    known = work[work[names].notna().all(axis=1)]
    again = known.duplicated(names)
    clash = int((again & ~known.duplicated()).sum()) if again.any() else 0
    return {"columns": names, "twice": int(again.sum()), "clash": clash}


def _is_row_number(s: pd.Series) -> bool:
    """행 번호처럼 1씩 늘어나는 정수인지."""
    if not is_number(s) or has_decimals(s) or len(s) < 3:
        return False
    return bool((s.diff().dropna() == 1).mean() >= 0.99)


def find_period(work: pd.DataFrame, columns: list[ColumnFact], plan: Plan) -> dict[str, Any] | None:
    """자료가 다루는 기간. {"column", "from", "to", "step"}."""
    dates = [c["name"] for c in columns if is_date(work[c["name"]]) and not is_named_like(_BIRTH, c["name"])]
    if dates:
        name = plan["time_column"] if plan.get("time_column") in dates else dates[0]
        times = work[name].dropna()
        if times.empty:
            return None
        ends = [times.min().strftime("%Y-%m-%d"), times.max().strftime("%Y-%m-%d")]
        return {"column": name, "from": ends[0], "to": ends[1], "step": _describe_time_step(times)}
    for c in columns:
        s = work[c["name"]]
        if is_number(s) and is_named_like(_YEAR_NAME, c["name"]) and not is_named_like(_BIRTH, c["name"]):
            if not has_decimals(s) and 1900 <= s.min() and s.max() <= 2100:
                return {"column": c["name"], "from": f"{s.min():.0f}년", "to": f"{s.max():.0f}년", "step": ""}
    return None


def _describe_time_step(times: pd.Series) -> str:
    """기록의 간격. 때마다 줄 수가 고르고 간격이 대부분 같을 때만 말한다(하루에 여러 번 일어나는 거래는 간격이 없다)."""
    rows = times.value_counts()
    if len(rows) < 4 or rows.value_counts(normalize=True).iloc[0] < 0.8:
        return ""
    gaps = pd.Series(rows.index).sort_values().diff().dropna().dt.total_seconds() / 60
    usual = float(gaps.mode().iloc[0])
    if usual < 1440 and np.isclose(gaps, usual).mean() >= 0.8:
        unit = ("초", usual * 60) if usual < 1 else ("분", usual) if usual < 60 else ("시간", usual / 60)
        return f"{unit[1]:g}{unit[0]}"
    for low, high, word in ((1, 1, "하루"), (7, 7, "한 주"), (28, 31, "한 달"), (89, 92, "석 달"), (365, 366, "한 해")):
        if (gaps / 1440).between(low, high).mean() >= 0.8:
            return word
    return ""


def _count_repeats(work: pd.DataFrame, plan: Plan) -> dict[str, Any] | None:
    """되풀이되는 대상마다 몇 줄인지."""
    name = plan.get("group_column")
    if name not in work:
        return None
    sizes = work[name].value_counts()
    return {"column": name, "count": int(len(sizes)), "usual": int(sizes.median()), "most": int(sizes.max())}


# ---------------------------------------------------------------------------
# 계산으로 나온 열
# ---------------------------------------------------------------------------
@cache_by_content
def find_computed(work: pd.DataFrame, columns: list[ColumnFact]) -> list[dict[str, Any]]:
    """다른 열로 계산해 적은 열들. [{"column", "parts", "text": '금액 = 수량 × 단가', "off": 어긋난 줄 수}]."""
    numbers = [
        c["name"] for c in columns
        if c["kind"] == "number" and c["role"] == "input" and c["n_unique"] >= 5 and is_number(work[c["name"]])
    ][:_MOST_NUMBERS]  # fmt: skip
    if len(numbers) < 3 or len(work) < 50:
        return []
    sample = work[numbers] if len(work) <= 400 else work[numbers].sample(400, random_state=0)
    table = sample.astype(float).replace([np.inf, -np.inf], np.nan).to_numpy()
    places = np.array([_count_decimal_places(work[c]) for c in numbers])
    usual = np.array([_find_usual_value(work[c]) for c in numbers])
    found: dict[frozenset[int], dict[str, Any]] = {}
    for how, parts, values in _list_formulas(table):
        for c in np.flatnonzero(_measure_formula_fit(values, table, usual, places, how) >= _FITS - 0.02):
            used = frozenset([int(c), *parts])
            if int(c) in parts or used in found or any(_is_same_column(table[:, c], table[:, p]) for p in parts):
                continue
            rule = {"column": numbers[c], "parts": [numbers[p] for p in parts], "how": how[0], "times": how[1]}
            off, share = _count_broken_rows(work, rule, int(places[c]), usual[c])
            if share >= _FITS:
                found[used] = {**rule, "text": f"{numbers[c]} = {_write_formula(rule)}", "off": off}
    return list(found.values())[:6]


def _list_formulas(table: np.ndarray) -> Any:
    """(어떻게, 재료 열, 계산한 값). 곱과 합을 먼저 보아, 같은 관계를 나눗셈·뺄셈으로 또 적지 않는다."""
    k = table.shape[1]
    pairs = list(combinations(range(k), 2))
    with np.errstate(all="ignore"):
        for times in (1.0, 0.01):
            for a, b in pairs:
                yield ("product", times), (a, b), table[:, a] * table[:, b] * times
        for a, b in pairs:
            yield ("sum", 1.0), (a, b), table[:, a] + table[:, b]
        for size in range(3, min(9, k)):
            for a in range(k - size + 1):
                yield ("sum", 1.0), tuple(range(a, a + size)), table[:, a : a + size].sum(axis=1)
        for times in (1.0, 100.0, 1000.0, 100_000.0):
            for a, b in pairs:
                yield ("ratio", times), (a, b), table[:, a] / table[:, b] * times
                yield ("ratio", times), (b, a), table[:, b] / table[:, a] * times
        for times in (1.0, 10_000.0):  # 몸무게 ÷ 키²
            for a, b in pairs:
                yield ("square", times), (a, b), table[:, a] / table[:, b] ** 2 * times
                yield ("square", times), (b, a), table[:, b] / table[:, a] ** 2 * times


def _find_usual_value(s: pd.Series) -> float:
    """절반 넘게 되풀이되는 값. 없으면 0."""
    often = s.value_counts(normalize=True)
    return float(often.index[0]) if len(often) and often.iloc[0] > 0.5 else 0.0


def _measure_formula_fit(
    values: np.ndarray, table: np.ndarray, usual: np.ndarray, places: np.ndarray, how: Any
) -> np.ndarray:
    """열마다, 이 계산 값과 같은 줄의 비율.

    0 이거나 늘 같은 값(usual)인 줄은 근거로 세지 않는다 — 거의 한 값뿐인 열은 무엇과도 맞는 것처럼 보인다.
    """
    fine = np.isfinite(values) & (values != 0)
    if fine.sum() < 30:
        return np.zeros(table.shape[1])
    told = np.isfinite(table[fine]) & (table[fine] != 0) & (table[fine] != usual)
    near = told & (
        np.abs(table[fine] - values[fine, None]) <= _calculate_rounding_gap(values[fine, None], places, how[0])
    )
    both = told.sum(axis=0)
    return np.where(both >= 30, near.sum(axis=0) / np.maximum(both, 1), 0.0)


def _calculate_rounding_gap(values: Any, places: Any, how: str) -> Any:
    """반올림해 적은 만큼의 차이."""
    if how == "sum":
        return np.where(places > 0, 1.6 * 10.0**-places, 0.0) + 1e-9 * np.abs(values)
    return 0.51 * 10.0**-places + 1e-4 * np.abs(values)


def _count_broken_rows(work: pd.DataFrame, rule: dict[str, Any], places: int, usual: float) -> tuple[int, float]:
    """(식과 어긋나는 줄 수, 맞는 비율) — 표 전체에서."""
    d = work[[rule["column"], *rule["parts"]]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    parts = [d[p] for p in rule["parts"]]
    with np.errstate(all="ignore"):
        if rule["how"] == "sum":
            values = sum(parts[1:], parts[0])
        elif rule["how"] == "product":
            values = parts[0] * parts[1] * rule["times"]
        else:
            values = parts[0] / parts[1] ** (2 if rule["how"] == "square" else 1) * rule["times"]
    fine = np.isfinite(values)
    if not fine.any():
        return 0, 0.0
    near = (d[rule["column"]] - values).abs()[fine] <= _calculate_rounding_gap(
        values[fine], np.float64(places), rule["how"]
    )
    told = near[~d[rule["column"]][fine].isin([0, usual])]
    return int((~near).sum()), float(told.mean()) if len(told) else 0.0


def _write_formula(rule: dict[str, Any]) -> str:
    parts, times = rule["parts"], rule["times"]
    if rule["how"] == "sum":
        return " + ".join(parts)
    if rule["how"] == "product":
        return f"{parts[0]} × {parts[1]}" + (" ÷ 100" if times != 1 else "")
    over = f"{parts[0]} ÷ {parts[1]}" + ("²" if rule["how"] == "square" else "")
    return over + (f" × {times:,.0f}" if times != 1 else "")


def _is_same_column(a: np.ndarray, b: np.ndarray) -> bool:
    ok = np.isfinite(a) & np.isfinite(b)
    return bool(ok.any()) and float(np.isclose(a[ok], b[ok]).mean()) >= 0.9


def _count_decimal_places(s: pd.Series) -> int:
    """소수점 아래 몇 자리까지 적었는지(6자리까지)."""
    if not has_decimals(s):
        return 0
    v = s.dropna().head(500).to_numpy(dtype=float)
    return next((k for k in range(1, 6) if np.isclose(v, np.round(v, k), rtol=0, atol=1e-9).all()), 6)


# ---------------------------------------------------------------------------
# 서로 맞지 않는 값, 나눠 적은 답, 단위
# ---------------------------------------------------------------------------
def find_upside_down(work: pd.DataFrame, columns: list[ColumnFact]) -> list[dict[str, Any]]:
    """최저가 최고보다 큰 줄. [{"low", "high", "count"}]."""
    numbers = {get_readable_name(c["name"]).lower(): c["name"] for c in columns if is_number(work[c["name"]])}
    out, seen = [], set()
    for text, low in numbers.items():
        for small, large in _LOW_HIGH:
            high = numbers.get(text.replace(small, large)) if small in text else None
            if high is None or high == low or (low, high) in seen:
                continue
            seen.add((low, high))
            count = int((work[low] > work[high]).sum())
            if 0 < count <= _PAIR * len(work):
                out.append({"low": low, "high": high, "count": count})
    return out


def find_split_answer(work: pd.DataFrame, columns: list[ColumnFact]) -> list[str] | None:
    """한 가지 답을 예/아니오 여러 열로 나눠 적은 묶음 — 줄마다 꼭 하나만 1 이다(등급_A · 등급_B · 등급_C)."""
    groups: dict[str, list[str]] = {}
    for c in columns:
        s = work[c["name"]]
        stem = re.split(r"[_\s.\-:=]", str(c["name"]))[0]
        if c["n_unique"] == 2 and is_number(s) and not c["n_missing"] and set(s.unique()) == {0, 1}:
            groups.setdefault(stem, []).append(c["name"])
    return next((g for g in groups.values() if len(g) >= 3 and (work[g].sum(axis=1) == 1).all()), None)


def find_whole(work: pd.DataFrame, columns: list[ColumnFact]) -> dict[str, Any] | None:
    """줄마다 더하면 늘 같은 값(100 또는 1)이 되는 이웃한 열들 — 전체를 나눈 몫이다. {"columns", "total"}."""
    numbers = [c["name"] for c in columns if c["role"] == "input" and is_number(work[c["name"]])][:_MOST_NUMBERS]
    if len(numbers) < 3 or len(work) < 50:
        return None
    sample = work[numbers].head(2000).astype(float)
    table = sample[sample.notna().all(axis=1)].to_numpy()
    if len(table) < 50:
        return None
    for size in range(len(numbers), 2, -1):
        for a in range(len(numbers) - size + 1):
            part = table[:, a : a + size]
            total = part.sum(axis=1)
            for whole, slack in ((100.0, 0.3), (1.0, 0.003)):
                if np.mean(np.abs(total - whole) <= slack) >= _FITS and not np.isin(part, (0.0, whole)).all():
                    return {"columns": numbers[a : a + size], "total": whole}
    return None


def find_nested(work: pd.DataFrame, columns: list[ColumnFact]) -> list[str] | None:
    """큰 묶음에서 작은 묶음으로 이어지는 열(시도 → 시군구 → 읍면동). 큰 것부터."""
    n = len(work)
    groups = [c for c in columns if c["kind"] == "category" and c["role"] == "input" and 3 <= c["n_unique"] <= n / 5]
    groups = sorted(groups, key=lambda c: c["n_unique"])[:12]
    best: list[str] = []
    for i, top in enumerate(groups):
        chain = [top]
        for c in groups[i + 1 :]:
            if c["n_unique"] < 1.5 * chain[-1]["n_unique"]:
                continue
            owners = work.groupby(c["name"], observed=True)[chain[-1]["name"]].nunique()
            if owners.max() <= 1:
                chain.append(c)
        best = max(best, [c["name"] for c in chain], key=len)
    return best if len(best) >= 2 else None


def find_unit_column(work: pd.DataFrame, columns: list[ColumnFact]) -> str | None:
    """통화나 단위를 적은 열. 두 가지 이상 섞였을 때만."""
    for c in columns:
        if c["kind"] == "category" and 2 <= c["n_unique"] <= 30:
            words = {str(v).strip().lower() for v in work[c["name"]].dropna().unique()}
            if any(words <= set(family) for family in (_CURRENCY, *_UNITS)):
                return c["name"]
    return None


def split_by_unit(work: pd.DataFrame, by: str, names: list[str]) -> list[str]:
    """단위에 따라 크기가 크게 다른 숫자 열. 숫자만 보고 한 잣대로 견주거나 배율을 맞추면 안 된다."""
    size = next((u for u in _UNITS if {str(v).strip().lower() for v in work[by].dropna().unique()} <= set(u)), {})
    out = []
    for name in names:
        middle = work[name].where(work[name] > 0).groupby(work[by]).agg(["median", "count"])
        middle = middle.loc[middle["count"] >= 5, "median"].dropna()
        if len(middle) >= 2 and (middle.max() >= _APART * middle.min() or _is_unit_ratio(middle, size)):
            out.append(name)
    return out


def _is_unit_ratio(middle: pd.Series, size: dict[str, float]) -> bool:
    """보통 값이 단위의 크기만큼 다른지 — 킬로그램 값과 파운드 값은 2.2배 다르다."""
    sizes = pd.Series({k: size.get(str(k).strip().lower(), np.nan) for k in middle.index})
    if sizes.isna().any() or sizes.max() < 1.8 * sizes.min():
        return False
    same = middle * sizes  # 같은 크기로 바꾸면 값이 비슷해진다
    return bool(same.max() <= _LIKE_UNITS * same.min())


# ---------------------------------------------------------------------------
# 글로 적기
# ---------------------------------------------------------------------------
def note_facts(r: DiagnosisReport, facts: Facts, target: str | None) -> None:
    """살펴봐야 할 것만 찾은 것으로 남긴다. 나머지는 ``write_fact_lines`` 가 알린다."""
    key = facts.get("key")
    if key and key["twice"]:
        differ = f" 그중 {key['clash']:,}개 줄은 나머지 내용이 서로 다릅니다." if key["clash"] else ""
        r.add_finding(
            2, "key_twice", "caution",
            f"거의 한 줄에 하나씩인 {join_names(key['columns'])} 이(가) 겹친 줄이 {key['twice']:,}개 있습니다.{differ}",
            "같은 대상이 여러 번 나올 수 있는 자료면 그대로 두면 되고, 아니면 번호를 잘못 적었는지 확인해 주세요.",
            key["columns"],
        )  # fmt: skip
    for x in facts.get("computed") or []:
        r.add_finding(
            3, "computed_off" if x["off"] else "computed", "caution" if x["off"] else "info",
            f"계산으로 이어진 열입니다: {x['text']}."
            + (f" 식과 맞지 않는 줄이 {x['off']:,}개 있습니다." if x["off"] else ""),
            "어느 값을 잘못 적었는지 확인해 주세요." if x["off"] else "", [x["column"], *x["parts"]],
        )  # fmt: skip
    for x in facts.get("upside_down") or []:
        r.add_finding(
            5, "upside_down", "caution",
            f"'{x['low']}' 이(가) '{x['high']}' 보다 큰 줄이 {x['count']:,}개 있습니다.",
            "두 값을 바꿔 적었거나 잘못 적은 줄인지 확인해 주세요.", [x["low"], x["high"]],
        )  # fmt: skip
    split = facts.get("split_answer")
    if split:
        r.add_finding(
            3, "split_answer", "strong" if target in split else "info",
            f"{join_names(split)} 은(는) 한 가지 답을 여러 열로 나눠 적은 것입니다(줄마다 하나만 1).",
            "이 답을 맞히려면 한 열로 합쳐 다시 올려 주세요." if target in split else "", split,
        )  # fmt: skip
    for x in facts.get("units") or []:
        r.add_finding(
            5, "unit_by_column", "strong" if target in x["columns"] else "caution",
            f"{join_names(x['columns'])} 은(는) '{x['by']}' 에 따라 단위가 다릅니다({', '.join(x['values'])}).",
            "한 가지 단위로 바꾸거나 단위마다 나눠 보아야 합니다.", x["columns"],
        )  # fmt: skip


def write_fact_lines(facts: Facts) -> list[str]:
    """기본 사실을 짧은 글로. 사람과 AI 가 같은 글을 본다."""
    out = []
    key, period, again = facts.get("key"), facts.get("period"), facts.get("repeats")
    if key:
        twice = f" (겹친 줄 {key['twice']:,}개)" if key["twice"] else ""
        label = "거의 한 줄에 하나씩인 열" if key["twice"] else "한 줄을 구별하는 열"
        out.append(f"{label}: {' + '.join(key['columns'])}{twice}")
    if period:
        step = f", {period['step']} 간격" if period["step"] else ""
        ends = dict.fromkeys((period["from"], period["to"]))  # 처음과 끝이 같으면 한 번만 적는다
        out.append(f"자료의 기간: {' ~ '.join(ends)}{step} ({period['column']})")
    if again:
        out.append(f"되풀이되는 대상: {again['column']} {again['count']:,}가지, 보통 {again['usual']:,}줄씩"
                   f"(많으면 {again['most']:,}줄)")  # fmt: skip
    if facts.get("computed"):
        out.append("계산으로 이어진 열: " + " / ".join(x["text"] for x in facts["computed"][:4]))
    if facts.get("followed"):
        length, event = facts["followed"]
        out.append(f"대상을 지켜본 기간과, 그동안 그 일(사망·고장·이탈 등)이 일어났는지를 적은 열: {length}, {event}")
    if facts.get("split_answer"):
        out.append(f"한 답을 나눠 적은 열: {', '.join(facts['split_answer'][:6])}")
    if facts.get("whole"):
        whole = facts["whole"]
        out.append(f"더하면 늘 {whole['total']:g} 인 열: {', '.join(whole['columns'][:6])}")
    if facts.get("nested"):
        out.append(f"큰 묶음에서 작은 묶음으로 이어지는 열: {' > '.join(facts['nested'])}")
    for x in facts.get("units") or []:
        out.append(f"단위가 섞인 열: {', '.join(x['columns'][:4])} — {x['by']}에 따라 다름")
    for x in facts.get("upside_down") or []:
        out.append(f"맞지 않는 값: {x['low']} > {x['high']} 인 줄 {x['count']:,}개")
    return out
