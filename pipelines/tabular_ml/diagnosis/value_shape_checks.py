"""값의 모양을 보는 계산 탐지기 — 점검 장부(check_ledger)의 칸을 채운다. AI 를 부르지 않는다.

모두 일반 규칙이다(특정 표·낱말 목록에 맞춘 규칙이 아니다). 같은 값은 한 번만 본다(유일값 기준, 상한 있음).
각 함수는 판정할 수 있으면 (찾음 여부, 근거 글)을, 이 열에 해당하지 않으면 None 을 돌려준다.
"""

from __future__ import annotations

import math
import re
import unicodedata
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

MAX_UNIQUES = 5000  # 유일값을 이만큼만 본다(많이 나온 값부터)
_SEPARATORS = (";", "|", "/", ",")
_SERIAL = re.compile(r"[A-Za-z]{1,2}[\s_-]?\d+\Z")  # P1 · S-07: 무엇의 번호인지 말해 주지 않는 부호
_NUMBERISH = re.compile(r"[-+]?[\d.,%\s]+\Z")
_DIGIT_CODE = re.compile(r"\d{1,3}\Z")
_WORDISH = re.compile(r"[^\W\d_]+(?:[\s\-][^\W\d_]+)*\Z")  # 숫자 없는 낱말(한글·영문)
_SPLIT_WORDS = {
    "train", "training", "test", "testing", "valid", "validation", "val", "dev", "holdout", "eval", "evaluation",
    "학습", "훈련", "평가", "검증", "시험", "테스트",
}  # fmt: skip
_HORIZON = re.compile(
    r"(\d+)\s*(일|주|개월|달|년|시간|분|d|day|days|w|wk|week|weeks|m|mo|month|months|y|yr|year|years|h|hr|hour|hours)"
    r"(?![a-z])",
    re.I,
)
_DAYS_PER = {"일": 1, "d": 1, "day": 1, "days": 1, "주": 7, "w": 7, "wk": 7, "week": 7, "weeks": 7,
             "개월": 30, "달": 30, "m": 30, "mo": 30, "month": 30, "months": 30,
             "년": 365, "y": 365, "yr": 365, "year": 365, "years": 365,
             "시간": 1 / 24, "h": 1 / 24, "hr": 1 / 24, "hour": 1 / 24, "hours": 1 / 24, "분": 1 / 1440}  # fmt: skip

Result = tuple[bool, str] | None
_FEWEST_PAIRED = 5  # 짝지은 표로 볼 가장 적은 대상 수


def as_time(s: pd.Series) -> pd.Series:
    """날짜로 읽은 열은 그대로, 글자면 날짜로 읽어 본다(못 읽는 값은 빈 값)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce", format="mixed")


def _uniques(s: pd.Series) -> pd.Series:
    """많이 나온 값부터 유일값과 그 횟수(글자). 빈 값은 뺀다."""
    counts = s.dropna().astype(str).str.strip()
    counts = counts[counts != ""].value_counts()
    return counts.head(MAX_UNIQUES)


def multi_value(s: pd.Series) -> Result:
    """한 칸에 여러 값을 구분자로 이어 적었나 — 나눈 조각이 다른 칸에서도 되풀이되어 나와야 한다."""
    u = _uniques(s)
    if len(u) < 5:  # 값 종류가 이만큼 적으면 조각이 되풀이되는 모양이 나올 수 없다
        return False, ""
    vals = list(u.index)
    if np.mean([len(v) for v in vals]) > 60:  # 긴 글은 문장부호가 섞여 있을 뿐이다
        return False, ""
    total = int(u.sum())
    for sep in _SEPARATORS:
        parts = [[p.strip() for p in v.split(sep)] for v in vals]
        joined = [i for i, p in enumerate(parts) if len(p) >= 2 and all(p) and all(not _NUMBERISH.match(x) for x in p)]
        if not joined:
            continue
        share = sum(int(u.iloc[i]) for i in joined) / total
        tokens: dict[str, int] = {}
        for i in joined:
            for x in set(parts[i]):
                tokens[x] = tokens.get(x, 0) + 1
        again = [x for x, n in tokens.items() if n >= 2]
        need = 0.3 if sep in (",", "/") else 0.15
        if share >= need and len(again) >= 3 and len(again) >= 0.5 * len(tokens):
            example = vals[joined[0]][:40]
            return True, f"{share:.0%}의 칸에 여러 값이 '{sep}' 로 이어 적혀 있습니다(예: {example!r})."
    return False, ""


def code_label_mix(s: pd.Series) -> Result:
    """같은 열에 숫자 코드('01')와 글 이름('건강보험')이 함께 쓰였나."""
    u = _uniques(s)
    if len(u) < 2:  # 값이 한 가지면 섞일 것이 없다
        return False, ""
    total = int(u.sum())
    codes = [v for v in u.index if _DIGIT_CODE.match(v)]
    words = [v for v in u.index if _WORDISH.match(v)]
    n_code, n_word = int(u[codes].sum()) if codes else 0, int(u[words].sum()) if words else 0
    if not codes or not words:
        return False, ""
    if n_code >= max(2, 0.03 * total) and n_word >= max(2, 0.03 * total) and len(codes) <= 30:
        return True, f"숫자 코드({', '.join(codes[:3])})와 글 이름({', '.join(words[:3])})이 한 열에 섞여 있습니다."
    return False, ""


def label_variants(s: pd.Series) -> Result:
    """같은 값을 대소문자·띄어쓰기·기호·전각만 다르게 적었나(정규화 키가 겹침). 숫자 모양 값은 보지 않는다."""
    u = _uniques(s)
    if len(u) < 2:  # 값이 한 가지면 섞일 것이 없다
        return False, ""
    keys: dict[str, list[str]] = {}
    for v in u.index:
        if _NUMBERISH.match(v):
            continue
        k = re.sub(r"[\s_.\-·/]", "", unicodedata.normalize("NFKC", v).casefold())
        if k:
            keys.setdefault(k, []).append(v)
    same = [vs for vs in keys.values() if len(vs) > 1]
    if same:
        return True, f"같은 값을 다르게 적은 것으로 보입니다: {', '.join(repr(x) for x in same[0][:3])}."
    return False, ""


def pct_mix(x: pd.Series) -> Result:
    """비율을 0~1 과 0~100 두 방식으로 섞어 적었나 — 두 무리가 100배 관계이고 그 사이(1~3)가 비어 있다."""
    v = pd.to_numeric(x, errors="coerce").dropna()
    v = v[np.isfinite(v)]
    if len(v) < 30:
        return None
    if v.min() < 0 or v.max() > 100.5:  # 0~100 밖 값이 있으면 비율 열이 아니다
        return False, ""
    small, big = v[(v > 0) & (v < 1)], v[(v > 3) & (v <= 100.5)]
    middle = int(((v >= 1) & (v <= 3)).sum())
    if len(small) < 0.1 * len(v) or len(big) < 0.1 * len(v) or middle > 0.01 * len(v):
        return False, ""
    ratio = float(big.median()) / max(float(small.median()) * 100, 1e-9)
    if 0.5 <= ratio <= 2:
        return True, f"0~1 로 적은 값 {len(small):,}개와 0~100 으로 적은 값 {len(big):,}개가 섞여 있습니다."
    return False, ""


_SHIFTS = (("×10", lambda a: a * 10), ("×100", lambda a: a * 100), ("×1000", lambda a: a * 1000),
           ("섭씨→화씨(×1.8+32)", lambda a: a * 1.8 + 32))  # fmt: skip


def unit_shift(x: pd.Series, order: pd.Series | None = None, chunks: int = 20) -> Result:
    """시간(또는 행) 순서를 따라 어느 지점부터 값의 수준이 단위가 바뀐 것처럼(×10·×100·×1000·°C→°F) 뛰었나."""
    v = pd.to_numeric(x, errors="coerce")
    if order is not None:
        v = v.iloc[np.argsort(order.to_numpy(), kind="stable")]
    v = v.dropna()
    v = v[np.isfinite(v)]
    if len(v) < chunks * 10:
        return None
    if v.nunique() < 10:  # 몇 가지 값만 쓰는 열(점수·개수)은 수준이 '단위만큼' 뛰는 모양을 가릴 수 없다
        return False, ""
    meds = np.array([float(np.median(part)) for part in np.array_split(v.to_numpy(), chunks)])
    for j in range(3, chunks - 2):
        left, right = float(np.median(meds[:j])), float(np.median(meds[j:]))
        gap = abs(right - left)
        if gap == 0:
            continue
        steady = max(np.abs(meds[:j] - left).max(), np.abs(meds[j:] - right).max()) < 0.25 * gap
        if not steady:
            continue
        lo, hi = (left, right) if left < right else (right, left)
        for name, f in _SHIFTS:
            want = f(lo)
            if want and abs(hi - want) <= 0.12 * abs(want):
                where = f"{j * 100 // chunks}% 지점"
                return (
                    True,
                    f"순서상 {where}부터 값의 수준이 {name} 만큼 바뀝니다(중앙값 {lo:.4g} → {hi:.4g}). "
                    "단위가 바뀌었을 수 있습니다.",
                )
    return False, ""


def swapped_pairs(df: pd.DataFrame, names: list[str]) -> dict[str, tuple[bool, str]]:
    """일부 행에서 두 숫자 열의 값이 서로 뒤바뀌었나 — 그 행은 지금은 두 값 모두 튀고, 맞바꾸면 둘 다 흔한 값이 된다.

    두 열의 값 분포가 비슷하면 맞바꿔도 달라지는 것이 없어 찾지 않는다(가릴 수 없다).
    """
    nums, scale = {}, {}
    for n in names[:40]:
        v = pd.to_numeric(df[n], errors="coerce")
        if v.notna().sum() < 50 or v.nunique() < 10:
            continue
        med = float(v.median())
        mad = float((v - med).abs().median()) * 1.4826
        if mad > 0:
            nums[n], scale[n] = v, (med, mad)
    out: dict[str, tuple[bool, str]] = {}
    keys = list(nums)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            (ma, sa), (mb, sb) = scale[a], scale[b]
            x, y = nums[a], nums[b]
            now = (x - ma).abs() / sa + (y - mb).abs() / sb
            swapped = (y - ma).abs() / sa + (x - mb).abs() / sb
            hit = (now >= 6) & (swapped <= 3) & (swapped * 3 < now)
            n, both = int(hit.sum()), int((x.notna() & y.notna()).sum())
            if n >= max(5, 0.005 * both):
                why = f"'{a}' 와 '{b}' 의 값이 {n:,}행({n / both:.0%})에서 서로 뒤바뀐 것으로 보입니다."
                out[a] = out[b] = (True, why)
    return out


def numeric_code(x: pd.Series) -> Result:
    """숫자로 읽었지만 번호(코드)일 수 있나 — 몇십 가지 이하의 세 자리 이상 정수, 띄엄띄엄, 10의 배수가 드묾."""
    v = pd.to_numeric(x, errors="coerce").dropna()
    if len(v) < 50:  # 값이 이만큼 적으면 크기인지 번호인지 모양으로 가릴 수 없다 — 다른 근거에 맡긴다
        return False, ""
    if not np.allclose(v, v.round()):
        return False, ""
    u = np.sort(v.unique())
    if not 3 <= len(u) <= 50 or u.min() < 100:
        return False, ""
    sparse = (u.max() - u.min()) / len(u) > 10
    round_share = float(np.mean(u % 10 == 0))
    if sparse and round_share < 0.5:
        return (
            True,
            f"값이 {len(u)}가지 정수(예: {', '.join(str(int(a)) for a in u[:3])})뿐이라 "
            "크기가 아닌 번호(코드)일 수 있습니다.",
        )
    return False, ""


def split_marker(s: pd.Series) -> Result:
    """학습/평가 나눔을 적은 열인가(값이 모두 나눔을 뜻하는 낱말)."""
    u = _uniques(s)
    if not 2 <= len(u) <= 4:  # 나눔 표시는 2~4 가지 값뿐이다
        return False, ""
    words = {re.sub(r"[\s_\-]", "", v.casefold()) for v in u.index}
    if words <= _SPLIT_WORDS:
        return True, f"학습/평가 나눔을 적은 열로 보입니다(값: {', '.join(list(u.index)[:4])})."
    return False, ""


def horizon_days(name: str) -> float | None:
    """맞힐 값 이름에 적힌 지켜보는 기간(예: '30일 내 재구매' → 30). 없으면 None."""
    m = _HORIZON.search(str(name))
    return float(m.group(1)) * _DAYS_PER[m.group(2).lower()] if m else None


_YES = {"y", "yes", "예", "네", "true", "t", "o", "1", "있음", "유", "발생"}
_TAILS = (0.025, 0.05, 0.1, 0.2)  # 이름에 기간이 없으면 전체 기간의 끝 2.5~20% 를 차례로 본다
_FEWEST_BEFORE, _FEWEST_EVENTS = 50, 8  # 앞 구간의 행, 끝 구간에서 나왔어야 할 사건 — 이보다 적으면 줄었는지 알 수 없다
_FALLS, _FALLS_NAMED = 0.6, 0.8  # 앞의 이 배율 아래로 줄어야 한다(이름에 기간이 적혀 있으면 조금만 줄어도 본다)
_HINT, _HINT_CHANCE = 0.9, 0.05  # 걸 만큼은 아니어도 이만큼 줄어든 기색이 있으면 '문제없음'이라고 하지 않는다
_CHANCE = 0.01  # 우연일 확률의 상한(본 구간 수로 나눠 쓴다)
_WORTH_ASKING = 0.01  # 기간이 덜 지난 행이 이보다 적으면 결과를 바꾸지 못해 묻지 않는다


def _event(y: pd.Series) -> tuple[Any, bool]:
    """두 값 가운데 '일어남'을 뜻하는 값과, 그것이 분명한지. 낱말 → 드문 쪽 → 분명하지 않음(많은 쪽)."""
    count = y.value_counts()
    for v in count.index:
        if re.sub(r"\.0$", "", str(v).strip().casefold()) in _YES:
            return v, True
    return count.index[-1], bool(count.iloc[-1] <= 0.4 * len(y))


def _fell(tail: np.ndarray, before: np.ndarray, counted: bool) -> tuple[float, float, float]:
    """(끝 구간, 앞 구간, 우연히 이만큼 줄었을 확률) — 줄어든 쪽 한 방향만 본다."""
    a, b = float(tail.mean()), float(before.mean())
    if not counted:
        return a, b, float(mannwhitneyu(tail, before, alternative="less").pvalue)
    p = (tail.sum() + before.sum()) / (len(tail) + len(before))
    spread = math.sqrt(max(p * (1 - p), 1e-12) * (1 / len(tail) + 1 / len(before)))
    return a, b, 0.5 * math.erfc((b - a) / spread / math.sqrt(2))


def _held_up(tail: np.ndarray, before: np.ndarray, counted: bool) -> bool:
    """끝 구간이 앞의 ``_FALLS`` 배보다 분명히 높은가 — 그래야 '줄지 않았다'고 말할 수 있다(적은 자료로 닫지 않는다)."""
    floor = _FALLS * float(before.mean())
    spread = math.sqrt(floor * (1 - floor)) if counted else float(tail.std())
    return (float(tail.mean()) - floor) * math.sqrt(len(tail)) > 1.645 * spread


def unsettled(y: pd.Series, when: pd.Series, horizon: float | None = None) -> dict[str, Any]:
    """자료를 뽑을 때 결과가 아직 정해지지 않은 최근 행이 있나 — 끝 구간의 결과가 바로 앞보다 뚜렷이 줄었나.

    {"state", "why"} 와, 찾았으면 {"after", "rows", "days", "before", "tail", "p"}.
    state: issue(줄었고 계절로 설명되지 않음) | candidate(줄었지만 계절·우연한 변화와 가릴 수 없음)
           | unknown(가릴 만큼 자료가 없거나, 조금 줄어든 기색만 있음) | ok(견줄 만큼 있고 줄지 않음)
    이름에 적힌 기간(horizon, 일)이 있다는 것만으로 걸지 않는다 — 기간이 다 지난 뒤에 뽑은 자료일 수 있다.
    """
    dated = not pd.api.types.is_numeric_dtype(when)
    if dated:
        t = as_time(when)
        age = (t.max() - t).dt.total_seconds() / 86400
    else:  # 일차·회차 — 며칠인지 알 수 없어 달력(이름 속 기간·한 해 전)과 견주지 않는다
        t, horizon = when, None
        age = (when.max() - when).astype(float)
    keep = age.notna()
    t, age, y = t[keep], age[keep].to_numpy(), y[keep]
    if len(y) < 50:
        return {"state": "unknown", "why": "날짜가 적힌 행이 적어, 결과가 덜 정해진 행이 있는지 가릴 수 없습니다."}

    def start(days: float) -> str:
        return (t.max() - pd.Timedelta(days=days)).strftime("%Y-%m-%d") if dated else f"{t.max() - days:g}"

    blank = y.isna().to_numpy()
    edge = np.quantile(age, 0.1)
    last = age <= edge
    if blank.sum() >= 5 and blank[last].mean() >= max(3 * blank.mean(), 0.2) and blank[last].sum() >= 0.5 * blank.sum():
        return {
            "state": "issue", "after": start(edge), "days": round(float(edge), 1), "rows": int(blank[last].sum()),
            "why": f"맞힐 값이 빈 행이 가장 최근 날짜 쪽에 몰려 있습니다({blank[last].mean():.0%}). "
                   "아직 결과가 나오지 않은 행일 수 있습니다.",
        }  # fmt: skip
    age, y = age[~blank], y[~blank]
    kinds, sure = y.nunique(), True
    if kinds < 2:
        return {"state": "unknown", "why": "맞힐 값이 한 가지뿐이라 끝 구간과 견줄 수 없습니다."}
    counted = kinds == 2
    if counted:
        event, sure = _event(y)
        v, what = (y == event).to_numpy(float), f"맞힐 값 '{event}' 의 비율"
    elif pd.api.types.is_numeric_dtype(y) and float(y.min()) >= 0:
        v, what = y.to_numpy(float), "맞힐 값의 평균"
    else:
        what = "맞힐 값에 음수가 있어" if pd.api.types.is_numeric_dtype(y) else "맞힐 값의 종류가 여럿이라"
        return {"state": "unknown", "why": f"{what}, 최근 행의 결과가 덜 정해졌는지 계산으로 가릴 수 없습니다."}

    span = float(age.max())
    named = [horizon / k for k in (1, 2, 4)] if horizon and horizon < 0.9 * span else []
    looks = [(w, float(horizon or 0)) for w in named] + [(span * f, span * f) for f in _TAILS]
    hits, settled_named, seen, hints = [], False, [], []
    for days, begin in looks:
        tail = v[age < days]
        before = v[(age >= begin) & (age < (max(5 * begin, begin + 180) if dated else 5 * begin))]
        enough = len(tail) * before.mean() >= _FEWEST_EVENTS if counted and len(before) else len(tail) >= 20
        if len(before) < _FEWEST_BEFORE or not enough or before.mean() <= 0:
            continue
        by_name = days in named
        seen.append(days)
        if days == horizon:
            settled_named = _held_up(tail, before, counted)
        a, b, p = _fell(tail, before, counted)
        rare = p < _CHANCE / (len(named) if by_name else len(_TAILS))
        year = v[(age >= 365) & (age < 365 + days)] if dated else v[:0]
        if a > (_FALLS_NAMED if by_name else _FALLS) * b or not rare:
            # 조금 줄었거나, 많이 줄어 보이지만 자료가 적다 — '문제없음'으로 닫지 않는다(한 해 전에도 그랬으면 계절이다)
            low = (rare and a <= _HINT * b) or (p < _HINT_CHANCE and not _held_up(tail, before, counted))
            if low and not (len(year) >= 30 and year.mean() <= _HINT * b):
                hints.append((days, a, b))
            continue
        sort = "issue" if by_name and sure else "candidate"
        if len(year) >= 30 and year.mean() > 0:  # 한 해 전 같은 때도 이만큼 낮았으면 계절이다
            _, was, chance = _fell(tail, year, counted)
            if a <= _FALLS * was and chance < _CHANCE:
                sort = "issue" if sure and (counted or horizon) else "candidate"
            elif was <= 0.8 * b:
                continue
        hits.append({"state": sort, "days": days, "rows": len(tail), "before": b, "tail": a, "p": p})
    shown = "{:.1%}" if counted else "{:,.3g}"
    if hits:
        best = max(hits, key=lambda h: (h["state"] == "issue", h["days"]))
        why = (
            f"{start(best['days'])} 뒤의 {best['rows']:,}행에서 {what}이 뚜렷이 낮습니다(앞 "
            f"{shown.format(best['before'])} → {shown.format(best['tail'])}). 자료를 뽑을 때 아직 결과가 정해지지 않은 "
            "행일 수 있습니다(관찰 기간 미달)."
        )
        if best["state"] == "candidate":
            why += " 계절이나 다른 변화 때문일 수도 있어 계산만으로는 가리지 못했습니다."
        return {
            "state": best["state"], "why": why, "after": start(best["days"]), "days": round(best["days"], 1),
            "rows": best["rows"], "before": float(f"{best['before']:.4g}"), "tail": float(f"{best['tail']:.4g}"),
            "p": float(f"{best['p']:.2g}"),
        }  # fmt: skip
    if horizon and not settled_named:
        rows = int((age < horizon).sum())
        why = (
            f"맞힐 값의 기간({horizon:g}일)이 지나지 않았을 수 있는 마지막 {rows:,}행({rows / len(y):.1%})은 "
            "자료가 적거나 차이가 뚜렷하지 않아, 결과가 확정됐는지(관찰 기간 미달인지) 가리지 못했습니다."
            if rows
            else f"맞힐 값의 기간({horizon:g}일) 안에 있는 최근 행은 맞힐 값이 모두 비어 있습니다."
        )
        return {"state": "unknown", "why": why, "after": start(horizon), "days": horizon, "rows": rows,
                "ask": rows >= _WORTH_ASKING * len(y)}  # fmt: skip
    if not seen:
        return {"state": "unknown", "why": "자료가 적어, 최근 행의 결과가 덜 정해졌는지 가릴 수 없습니다."}
    if hints:
        days, a, b = hints[-1]
        return {"state": "unknown", "why": f"{start(days)} 뒤의 행에서 {what}이 조금 낮습니다(앞 {shown.format(b)} → "
                f"{shown.format(a)}). 결과가 덜 정해진 것인지 우연·다른 변화인지 가리지 못했습니다."}  # fmt: skip
    unit = "일" if dated else ""
    return {"state": "ok", "why": f"끝 구간(가장 짧게는 마지막 {min(seen):.0f}{unit})의 결과가 앞보다 뚜렷이 줄지 "
            "않았습니다. 이보다 짧거나 적게 줄어든 것은 알 수 없습니다."}  # fmt: skip


def duplicate_rows(df: pd.DataFrame, ignore: list[str]) -> Result:
    """번호 열을 빼고 보면 똑같은 행이 있나."""
    cols = [c for c in df.columns if c not in ignore]
    if len(cols) < 2 or len(df) < 10:
        return None
    n = int(df.duplicated(subset=cols).sum())
    if n:
        why = f"{', '.join(ignore[:3])} 를 빼고 보면 " if ignore else ""
        return True, f"{why}똑같은 행이 {n:,}개 있습니다({n / len(df):.1%})."
    return False, ""


def later_dates(df: pd.DataFrame, time_column: str, dates: list[str]) -> dict[str, str]:
    """행의 때(time_column)보다 거의 늘 늦게 적히는 날짜 열 — 결과가 나온 뒤에 적는 값일 수 있다."""
    if pd.api.types.is_numeric_dtype(df[time_column]):  # 연도·회차는 날짜와 견줄 수 없다
        return {}
    base = as_time(df[time_column])
    out = {}
    for c in dates:
        if c == time_column:
            continue
        other = as_time(df[c])
        both = base.notna() & other.notna()
        if both.sum() < 20:
            continue
        later = float((other[both] > base[both]).mean())
        if later >= 0.9:
            out[c] = (
                f"'{c}' 는 행의 때('{time_column}')보다 {later:.0%}의 행에서 늦습니다 — "
                "결과가 나온 뒤에 적는 값일 수 있습니다."
            )
    return out


def text_in_number(note: dict[str, Any], show: bool = True) -> Result:
    """표를 읽으며 숫자 열 안에서 본 글자·표기(읽기 기록에서 옮긴다 — 다시 세지 않는다).

    show: 그 글자를 보일지. 개인정보 열이 있는 표는 밀려 온 이름일 수 있어 보이지 않는다.
    """
    said = []
    if bad := note.get("bad_numbers"):
        such = f"(예: {', '.join(map(str, bad['examples'][:3]))})" if show else ""
        said.append(f"숫자로 읽지 못한 값 {bad['count']:,}개{such}")
    if mixed := note.get("mixed_types"):
        said.append(f"숫자 {mixed['number']:,}개와 글자 {mixed['text']:,}개가 섞여 글자 열로 남김")
    if note.get("decimal_comma"):
        said.append("쉼표를 소수점으로 읽음")
    if note.get("comma_unsure") or note.get("point_unsure"):
        said.append("쉼표·마침표가 소수점인지 천 단위인지 확실하지 않음")
    return (True, "; ".join(said) + ".") if said else (False, "")


def is_pair_matrix(df: pd.DataFrame) -> bool:
    """행과 열이 같은 대상들인 표인지(거리표 · 상관표 · 연결표) — 한 줄이 한 건인 기록이 아니다.

    거절로 이어지는 판정이라 짝지은 값 말고는 아무것도 없을 때만 그렇다고 본다. 행 이름을 적은 열의 값이 나머지 열
    이름과 같고 그 안이 숫자이거나, 이름이 없어도 대각선이 한 값인 대칭표다. 특징이나 맞힐 값으로 쓸 다른 열이
    하나라도 있으면(역마다 다른 역까지의 거리 + 승객수) 분석할 수 있는 표다.
    """
    names = [str(c).strip() for c in df.columns]
    for i in range(min(3, len(names))):
        rows = df.iloc[:, i].dropna().astype(str).str.strip()
        both = (set(names) - {names[i]}) & set(rows)
        # 번호끼리 겹친 것(응답자 1~48 과 문항 1~48)은 같은 대상이라는 근거가 아니다
        both = {n for n in both if not _NUMBERISH.match(n)}
        if len(both) < _FEWEST_PAIRED or len(both) < 0.8 * len(df) or rows.duplicated().any():
            continue
        others = [k for k, n in enumerate(names) if n not in both and k != i]
        if not all(_only_numbers_rows(df.iloc[:, k]) for k in others):
            continue
        inside = df.iloc[:, [k for k, n in enumerate(names) if n in both]]
        filled = int(inside.notna().sum().sum())
        numbers = inside.apply(pd.to_numeric, errors="coerce")
        if not filled or int(numbers.notna().sum().sum()) < 0.8 * filled:
            continue
        # 짧은 부호(참가자 P1~P60 과 문제 P1~P60)는 글자가 같아도 다른 대상일 수 있다 — 자기 자신과의 칸이 한 값일 때만
        if all(_SERIAL.match(n) for n in both) and not _one_diagonal(numbers, rows):
            continue
        return True
    for first in (0, 1):  # 이름을 적지 않은 대칭표. 맨 앞에 번호 열이 있을 수 있다
        size = df.shape[1] - first
        if size < _FEWEST_PAIRED or size != len(df):
            continue
        if first and not (_only_numbers_rows(df.iloc[:, 0]) or _only_labels(df.iloc[:, 0])):
            continue  # 맨 앞 열이 맞힐 값이나 특징일 수 있다(합격 · 매출)
        inside = df.iloc[:, first:].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if np.isnan(inside).any() or len(np.unique(np.diag(inside))) != 1 or len(np.unique(inside)) < 3:
            continue
        if np.allclose(inside, inside.T):
            return True
    return False


def _one_diagonal(inside: pd.DataFrame, rows: pd.Series) -> bool:
    """행 이름과 열 이름이 같은 칸(자기 자신과의 짝)이 모두 한 값이거나 비어 있는지."""
    at = {str(c).strip(): k for k, c in enumerate(inside.columns)}
    own = [inside.iat[inside.index.get_loc(i), at[n]] for i, n in rows.items() if n in at]
    return len({v for v in own if pd.notna(v)}) <= 1


def _only_labels(s: pd.Series) -> bool:
    """줄마다 다른 글자 이름만 있는 열인지."""
    v = s.astype(str).str.strip()
    return bool(s.notna().all() and v.is_unique and pd.to_numeric(v, errors="coerce").isna().all())


def _only_numbers_rows(s: pd.Series) -> bool:
    """빈 열이거나 줄마다 1씩 느는 번호 열인지 — 분석에 쓸 것이 없는 열이다."""
    v = pd.to_numeric(s.dropna(), errors="coerce")
    return v.empty or bool(v.notna().all() and len(v) == len(s) and (v.diff().dropna() == 1).all())


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}"
_SHORT_DATE = re.compile(  # 엑셀이 '10/1' · '3-5' · 'SEPT2' 를 날짜로 바꿔 적는 꼴 — 해가 없거나 0시가 붙는다
    rf"(?i)(?:\d{{1,2}}월 ?\d{{1,2}}일|\d{{1,2}}[- ]{_MONTH}|{_MONTH}[- ]\d{{1,4}}|\d{{4}}-\d\d-\d\d 00:00:00)\Z"
)
_PAIR = re.compile(r"\d{1,4}\s*[-/.]\s*\d{1,3}\Z")
_FULL_DATE = re.compile(r"\d{4}\s*[-/.년]\s*\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|(?:19|20)\d{6}\Z")


def broken_dates(s: pd.Series) -> Result:
    """날짜 열이 아닌데 일부 값만 '10월 01일' · '5-Mar' 로 적혔나 — 표 프로그램이 '10/1' 같은 값을 날짜로 바꾼 흔적이다.

    나머지 값이 숫자가 든 짧은 부호(20/1 · A-3)일 때만 그렇게 본다. '미정'과 날짜가 섞인 열은 원래 날짜를 적는 열이다.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return False, ""
    u = _uniques(s)
    turned = [v for v in u.index if _SHORT_DATE.match(v)]
    rest = [v for v in u.index if not _SHORT_DATE.match(v)]
    # 값 종류가 적으면, 나머지가 날짜로 바뀌기 쉬운 숫자 짝(20/1 · 3-5)일 때만 본다
    if not turned or len(rest) < 5 and not (len(rest) >= 2 and all(_PAIR.match(v) for v in rest)):
        return False, ""
    total, n = int(u.sum()), int(u[turned].sum())
    coded = [v for v in rest if len(v) <= 20 and re.search(r"\d", v) and not _FULL_DATE.search(v)]
    if n < 3 or n >= 0.5 * total or int(u[coded].sum()) < 0.6 * int(u[rest].sum()):
        return False, ""
    return True, (
        f"{n:,}칸({n / total:.1%})이 {', '.join(repr(v) for v in turned[:3])} 처럼 날짜로 적혀 있고 나머지는 "
        f"{', '.join(repr(v) for v in coded[:3])} 같은 값입니다. 표 프로그램이 값을 날짜로 바꿔 원래 값이 사라졌을 수 "
        "있습니다."
    )


_SCIENCE = re.compile(r"[1-9](?:\.\d+)?E[+-]?\d{1,3}\Z")  # 1.00E+03 · 2E+05
_CODE = re.compile(r"(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9][A-Za-z0-9\-_./]{1,19}\Z")  # 3C1 · A-102


def broken_codes(s: pd.Series) -> Result:
    """부호를 적는 열인데 일부 값만 '1.00E+03' 처럼 적혔나 — 표 프로그램이 '1E3' 같은 부호를 숫자로 바꾼 흔적이다."""
    u = _uniques(s)
    turned = [v for v in u.index if _SCIENCE.match(v) and ("+" in v or "." in v)]
    coded = [v for v in u.index if v not in turned and _CODE.match(v)]
    total, n = int(u.sum()), int(u[turned].sum())
    if len(coded) < 2 or n < 3 or n >= 0.5 * total or int(u[coded].sum()) < 0.6 * (total - n):
        return False, ""
    return True, (
        f"{n:,}칸({n / total:.1%})이 {', '.join(repr(v) for v in turned[:3])} 처럼 지수로 적혀 있고 나머지는 "
        f"{', '.join(repr(v) for v in coded[:3])} 같은 부호입니다. 표 프로그램이 부호를 숫자로 바꿔 원래 값이 사라졌을 "
        "수 있습니다."
    )


def broken_values(s: pd.Series) -> Result:
    """표 프로그램이 값을 다른 것으로 바꿔 적은 흔적 — 날짜나 지수."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return False, ""
    found = broken_dates(s)
    return found if found[0] else broken_codes(s)


def cut_number(s: pd.Series) -> Result:
    """긴 번호의 뒷자리가 0 으로 뭉개졌나 — 1.23457E+11 로 저장된 번호를 다시 읽으면 앞 여섯 자리만 남는다."""
    u = pd.to_numeric(s, errors="coerce").dropna().unique()
    if len(u) < 5 or not np.isfinite(u).all() or (np.abs(u) < 1e11).any() or not np.allclose(u, np.round(u)):
        return False, ""
    digits = [len(f"{int(v):d}".strip("-").rstrip("0")) for v in u[:5000]]
    if max(digits) > 6 or np.mean(np.array(digits) == 6) < 0.6:
        return False, ""
    return True, (
        f"긴 번호가 모두 앞 여섯 자리만 남고 뒤는 0 입니다(예: {int(u[0])}). 표 프로그램이 1.23457E+11 처럼 줄여 "
        "저장해 원래 번호가 사라졌을 수 있습니다."
    )


_PILE_TIMES, _PILE_SHARE = 5, 0.01  # 두 번째로 흔한 값의 몇 배, 전체의 몇 % 이상 몰려야 보나


_DEFAULT_LEAST, _DEFAULT_SHARE, _DEFAULT_TIMES = 30, 0.05, 10  # 손대지 않은 기본값으로 의심할 만큼 몰렸나


def _decimals(v: float) -> int:
    return len(f"{v:.10f}".rstrip("0").partition(".")[2])


def one_value_pile(values: np.ndarray, times: np.ndarray) -> dict[str, Any] | None:
    """한 값에 유난히 몰렸고, 그 값이 빈칸을 평균으로 채운 흔적으로 보이나. 값(오름차순)과 횟수를 받는다.

    {"value", "times", "share", "sure", "why"}. sure: 나머지 값의 평균과 같거나 그 값만 소수점이 길다.
    가운데 값이거나 유난히 잦을 뿐이면(sure=False) 주 40시간처럼 원래 흔한 값일 수도, 손대지 않은 기본값일 수도 있다.
    """
    keep = np.isfinite(values)
    values, times = values[keep].astype(float), times[keep]
    if len(values) < 20:
        return None
    k = int(np.argmax(times))
    n, total, v = int(times[k]), int(times.sum()), float(values[k])
    second = int(np.partition(times, -2)[-2])
    if v == 0 or k in (0, len(values) - 1) or n < max(10, _PILE_SHARE * total) or n < _PILE_TIMES * second:
        return None
    others, w = np.delete(values, k), np.delete(times, k)
    if w.sum() < 20:
        return None
    mean = float(np.average(others, weights=w))
    spread = math.sqrt(float(np.average((others - mean) ** 2, weights=w)))
    longest = max(_decimals(x) for x in others[:2000])
    middle = float(np.repeat(others, w)[int(w.sum()) // 2]) if w.sum() <= 1_000_000 else mean
    if abs(v - mean) <= 0.02 * spread:
        why = f"나머지 값의 평균({mean:.6g})과 거의 같습니다"
    elif _decimals(v) >= longest + 2:
        why = "다른 값보다 소수점 아래가 훨씬 깁니다"
    elif abs(v - middle) <= 0.02 * spread:
        return {"value": v, "times": n, "share": n / total, "sure": False, "why": "나머지 값의 가운데 값과 같습니다"}
    elif n >= max(_DEFAULT_LEAST, _DEFAULT_SHARE * total) and n >= _DEFAULT_TIMES * second:
        why = f"그다음으로 잦은 값의 {n // second}배입니다"
        return {"value": v, "times": n, "share": n / total, "sure": False, "why": why}
    else:
        return None
    return {"value": v, "times": n, "share": n / total, "sure": True, "why": why}


_TEST_WORD = re.compile(
    r"(?i)(?:test(?:user|data|_?account)?|dummy(?:data)?|테스트(?:용|계정|데이터|주문|고객|행|입력)?|더미(?:데이터)?|demo(?:data)?)"
    r"[\s_\-#.:]*\d*\Z"
)
# '본사교육용' · '시연용 장비' — 무엇에 쓴 행인지 적은 말. 쓰임새를 나눈 열(주택용·일반용·교육용)은 뺀다
_NOT_REAL = re.compile(
    r"(?:.{0,12}[\s_\-(]?)?(?:테스트|시험|연습|교육|훈련|실습|시연|데모|견본|샘플|점검|검수|개발)용\)?(?:[\s_\-(].{0,8})?\Z"
)
_PURPOSE = re.compile(r"[가-힣]{1,6}용\Z")
_TEST_SHARE = 0.05  # 이보다 흔하면 시험 삼아 넣은 행이 아니라 그 열의 한 종류다


def find_test_rows(df: pd.DataFrame) -> dict[str, Any] | None:
    """시험 삼아 넣은 것으로 보이는 행 — 드문 칸에 'test' · '테스트' · 'TEST-01' 만 적혀 있다.

    {"rows": 몇 번째 행들, "where": {열: 값}}. 학습/평가 나눔을 적은 열은 보지 않는다.
    """
    hit, where = np.zeros(len(df), dtype=bool), {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        text = s.astype(str).str.strip()
        kinds = text.unique()
        words = [v for v in kinds if _TEST_WORD.match(v)]
        if not sum(bool(_PURPOSE.match(v)) and not _NOT_REAL.match(v) for v in kinds[:5000]):
            words += [v for v in kinds if v not in words and _NOT_REAL.match(v)]
        if not words:
            continue
        rows = text.isin(words).to_numpy()
        if rows.sum() > max(1, _TEST_SHARE * len(df)) or (split_marker(s) or (False,))[0]:
            continue
        hit |= rows
        where[str(c)] = words[0][:30]
    rows = np.flatnonzero(hit)
    enough = max(1, 0.0005 * len(df))  # 아주 큰 표의 제목 한둘('Dummy' 라는 영화)로는 묻지 않는다
    return {"rows": rows, "where": where} if enough <= len(rows) <= _TEST_SHARE * len(df) else None


_STAT_NAMES = {  # 통계 이름 → 무엇인가. 이름만으로 정하지 않고, 그 이름대로 숫자의 관계가 맞는지 함께 본다
    "min": r"min(?:imum)?|최소|최솟값|최저", "q1": r"q1|25 ?%|p25|1사분위수?|하위 ?25 ?%",
    "mid": r"median|50 ?%|p50|q2|중앙값?|중위수|중간값", "q3": r"q3|75 ?%|p75|3사분위수?|상위 ?25 ?%",
    "max": r"max(?:imum)?|최대|최댓값|최고", "mean": r"mean|avg|average|평균",
    "std": r"std|sd|stdev|stddev|표준 ?편차", "count": r"count|n|nobs|obs|freq|건수|개수|표본 ?수|빈도|인원|행 ?수",
}  # fmt: skip
_BARE_STAT = re.compile(rf"(?i)(?:{'|'.join(_STAT_NAMES.values())})(?:값|치)?\Z")
_STATS = {k: re.compile(rf"(?i)(?:.*[\s_.\-(])?(?:{v})(?:값|치)?\)?\Z") for k, v in _STAT_NAMES.items()}


def is_summary_table(df: pd.DataFrame) -> str | None:
    """줄마다 여러 건을 요약한 통계(최소·평균·최대·퍼진 정도)만 적힌 표인가. "sure" | "maybe" | None.

    sure: 열 이름이 (무엇의 것인지 붙지 않은) 통계 이름이고, 숫자도 그 관계(최소 ≤ 1사분위 ≤ 중앙 ≤ 3사분위 ≤ 최대,
    표준편차 ≤ 폭의 0.71배)를 모든 줄에서 지키며, 남는 열이 줄마다 다른 이름뿐이다 — 이때만 거절로 이어진다.
    maybe: 다른 열이 조금 남거나, 평균·표준편차·건수뿐이라 관계를 따져 볼 수 없다 — 사람에게 묻는다.
    이름 없이 숫자의 관계만으로는 보지 않는다(원자료 4,772개로 재니 맞는 것 없이 멀쩡한 표만 걸렸다).
    날짜 열이 있으면(하루의 시가·고가, 날마다의 최저·최고 기온) 한 줄이 한 때의 기록이라 보지 않는다.
    """
    if len(df) < 3 or not 4 <= df.shape[1] <= 40:
        return None
    if sum(any(rx.match(str(c).strip()) for rx in _STATS.values()) for c in df.columns) < 3:
        return None
    nums, others = {}, []
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().mean() >= 0.8:
            nums[c] = v
        elif df[c].notna().any():
            others.append(c)
    if not 1 <= len(others) <= 3 or len(nums) < 3 or any(_mostly_dates(df[c]) for c in others):
        return None  # 줄마다 무엇의 통계인지 적은 이름이 있어야 한다
    if df[others].astype(str).duplicated().any():
        return None  # 같은 이름의 줄이 되풀이된다 — 줄마다 한 건인 기록일 수 있다
    table = pd.DataFrame(nums).dropna()
    if len(table) < 3:
        return None
    roles = {k: [c for c in table if rx.match(str(c).strip())] for k, rx in _STATS.items()}
    named = {k: v[0] for k, v in roles.items() if len(v) == 1}
    left = [c for c in table if c not in named.values() and not _row_number(table[c])]
    # 되풀이되는 글자 열(고장 Y/N)은 맞힐 값일 수 있다
    only_labels = all(df[c].nunique() > 0.5 * len(df) for c in others)
    if len(set(named) - {"count"}) >= 4 and _stats_hold(table, named):
        # 'temp_min' 이나 'defect_count' 는 한 로트의 특징일 수 있다 — 무엇의 통계인지 붙지 않은 이름뿐일 때만 확실하다
        bare = all(_BARE_STAT.match(str(c).strip()) for c in named.values())
        return "sure" if not left and only_labels and bare else "maybe" if len(left) <= 2 else None
    if set(named) == {"mean", "std", "count"} and not left and only_labels:
        return "maybe"  # 평균과 표준편차만으로는 숫자의 관계를 따져 볼 수 없다
    return None


def _stats_hold(table: pd.DataFrame, named: dict[str, str]) -> bool:
    """이름이 말하는 통계대로 크기 순서와 퍼진 정도가 모든 줄에서 맞는지."""
    x = {k: table[c].to_numpy(float) for k, c in named.items()}
    room = 1e-6 + 0.01 * np.max(np.abs(np.stack([x[k] for k in x if k != "count"])), axis=0)  # 반올림한 값
    line = [x[k] for k in ("min", "q1", "mid", "q3", "max") if k in x]
    if len(line) < 2 or any((b < a - room).any() for a, b in zip(line, line[1:], strict=False)):
        return False
    ends = "min" in x and "max" in x
    if ends and "mean" in x and ((x["mean"] < x["min"] - room) | (x["mean"] > x["max"] + room)).any():
        return False
    if "std" in x and (x["std"] < 0).any():
        return False
    return not (ends and "std" in x and (x["std"] > 0.71 * (x["max"] - x["min"]) + room).any())


def _row_number(v: pd.Series) -> bool:
    return bool((v.diff().dropna() == 1).all())


def _mostly_dates(s: pd.Series) -> bool:
    return bool(as_time(s.dropna().astype(str).head(200)).notna().mean() >= 0.8)


# ── 칸이 밀린 행 ───────────────────────────────────────────────
_NO_VALUE = re.compile(r"(?i)(?:n/?a|nan|none|null|nil|unknown|미상|모름|없음|미입력|미정|해당 ?없음|[\W_]+)?\Z")
_DAY = re.compile(r"\d{4}[-./]\d{1,2}[-./]\d{1,2}(?:[ T].*)?\Z")
_SHIFT_SHARE = 0.2  # 이보다 많으면 밀린 행이 아니라 표의 모양을 잘못 본 것이다


def can_see_shift(df: pd.DataFrame) -> bool:
    """밀린 행을 찾아볼 만큼 행과 열이 있는지."""
    return len(df) >= 30 and df.shape[1] >= 4


def find_shifted_rows(df: pd.DataFrame, blanked: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """칸이 옆으로 한 칸씩 밀린 행 — 값 속의 쉼표에서 칸이 갈라지면 그 뒤의 값이 모두 옆 열로 간다.

    숫자 열에 글자가 있다는 것만으로는 밀린 것이 아니다. 제 열에 맞지 않는 칸이 한 행에 둘 이상이고, 그 값이 바로 옆
    열에는 맞을 때만 그렇게 본다. {"rows": 몇 번째 행들, "where": (열, 값, 원래 열)}.

    blanked: 파일을 읽으며 숫자 열에서 빈칸으로 바꾼 글자 {열: {"rows": 몇 번째 행들, "texts": 글자들}} — 행이 읽은
        그대로일 때만 맞는다.
    """
    n, width = df.shape
    if not can_see_shift(df):
        return None
    blanked = blanked or {}
    looks = [_cells(df.iloc[:, i], blanked.get(str(c))) for i, c in enumerate(df.columns)]
    sets = [x["common"] for x in looks]
    best = None
    for step in (1, -1):
        bad_all, fit_all, sharp_all = (np.zeros(n, dtype=int) for _ in range(3))
        first: dict[int, tuple[str, str, str]] = {}
        for k, x in enumerate(looks):
            bad_all += x["bad"][x["codes"]]
            if not 0 <= k - step < width or not x["bad"].any():
                continue
            home = looks[k - step]
            shared = {v for i, c in enumerate(sets) if i != k - step for v in c}
            sharp = np.array([v in home["common"] and v not in shared for v in x["values"]] + [False])
            if home["kind"] == "date":
                sharp |= x["is_day"]
            fit = sharp | (x["is_number"] if home["kind"] == "number" else False)
            hit = (x["bad"] & fit)[x["codes"]]
            fit_all += hit
            sharp_all += (x["bad"] & sharp)[x["codes"]]
            for row in np.flatnonzero(hit)[:200]:
                value = str(x["values"][x["codes"][row]])
                first.setdefault(int(row), (str(df.columns[k]), value, str(df.columns[k - step])))
        rows = np.flatnonzero((bad_all >= 2) & (fit_all >= 1) & (sharp_all >= 1))
        if 2 <= len(rows) <= _SHIFT_SHARE * n and (best is None or len(rows) > len(best["rows"])):
            best = {"rows": rows, "where": next((first[int(i)] for i in rows if int(i) in first), None)}
    return best


def _cells(s: pd.Series, blanked: dict[str, Any] | None = None) -> dict[str, Any]:
    """열 하나의 모양과, 값마다 그 모양에 맞지 않는지. codes: 행 → 값 번호(빈칸은 맨 끝)."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        kind = "number" if pd.api.types.is_numeric_dtype(s) else "date"
        codes, values = np.full(len(s), -1), []
        if blanked:  # 숫자 열에 있던 글자는 모두 제 열에 맞지 않는 칸이다
            found, texts = pd.factorize(pd.Series(blanked["texts"], dtype=object).str.strip())
            codes[np.asarray(blanked["rows"], dtype=int)] = found
            values = [str(v) for v in texts]
        bad = np.array([not _NO_VALUE.match(v) for v in values] + [False], dtype=bool)
        day = np.array([bool(_DAY.match(v)) for v in values] + [False], dtype=bool)
        return {"kind": kind, "codes": codes, "values": values, "bad": bad, "is_number": np.zeros(len(bad), dtype=bool),
                "is_day": day, "common": frozenset()}  # fmt: skip
    text = s.astype("string").str.strip()
    codes, values = pd.factorize(text)
    values = [str(v) for v in values]
    counts = np.bincount(codes[codes >= 0], minlength=len(values))
    empty = np.array([bool(_NO_VALUE.match(v)) for v in values], dtype=bool)
    number = pd.to_numeric(pd.Series(values, dtype=object).str.replace(",", ""), errors="coerce").notna().to_numpy()
    number = number.astype(bool) & ~empty
    day = np.array([bool(_DAY.match(v)) for v in values], dtype=bool)
    total = max(1, int(counts[~empty].sum()))
    share = {"number": counts[number].sum() / total, "date": counts[day].sum() / total}
    kind = next((k for k, v in share.items() if v >= 0.8), "text")
    word = ~number & ~day & ~empty
    if kind == "number":
        bad = ~number & ~empty
    elif kind == "date":
        bad = ~day & ~empty
    else:  # 글자 열에 숫자·날짜가 드물게 있으면 그 칸이 맞지 않는 것이다
        odd = number | day
        bad = odd if counts[odd].sum() <= 0.1 * total else np.zeros(len(values), dtype=bool)
    common: frozenset[str] = frozenset()
    if kind == "text" and word.sum() <= 200:
        often = word & (counts >= max(5, 0.005 * total))
        common = frozenset(v for v, ok in zip(values, often, strict=True) if ok)
    pad = np.array([False])
    return {"kind": kind, "codes": codes, "values": values, "bad": np.r_[bad, pad],
            "is_number": np.r_[number, pad], "is_day": np.r_[day, pad], "common": common}  # fmt: skip
