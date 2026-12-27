"""값의 모양을 보는 계산 탐지기 — 점검 장부(check_ledger)의 칸을 채운다. AI 를 부르지 않는다.

모두 일반 규칙이다(특정 표·낱말 목록에 맞춘 규칙이 아니다). 같은 값은 한 번만 본다(유일값 기준, 상한 있음).
각 함수는 판정할 수 있으면 (찾음 여부, 근거 글)을, 이 열에 해당하지 않으면 None 을 돌려준다.
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from typing import Any

import numpy as np
import pandas as pd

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


def censoring(y: pd.Series, when: pd.Series, horizon: float | None) -> Result:
    """지켜보는 기간이 다 지나지 않은 행이 있나 — 마지막 날짜 쪽 행에 결과가 비었거나 양성이 크게 적다."""
    t = as_time(when)
    ok = t.notna()
    if ok.sum() < 50:
        return None
    t, yy = t[ok], y[ok]
    end = t.max()
    if horizon:
        recent = t > end - pd.Timedelta(days=horizon)
        share = float(recent.mean())
        if 0 < share < 0.9 and (rows := int(recent.sum())) >= 5:
            return True, (
                f"맞힐 값의 기간({horizon:g}일)이 아직 지나지 않은 마지막 {rows:,}행({share:.1%})은 결과가 "
                "확정되지 않았을 수 있습니다(관찰 기간 미달)."
            )
    yv = yy.dropna()
    if yv.nunique() == 2 and len(yv) >= 200:  # 기간이 이름에 없어도: 최근 구간에서만 한쪽 결과가 급히 줄었나
        bins = pd.qcut(t[yv.index].rank(method="first"), 8, labels=False)
        for c in yv.unique():
            rates = (yv == c).groupby(bins).mean().to_numpy()
            early = rates[:-2]
            base = float(np.median(early))
            if base >= 0.1 and early.max() <= 1.5 * max(early.min(), 1e-9) and rates[-1] <= 0.5 * base \
                    and rates[-2] <= base:  # fmt: skip
                return True, (
                    f"맞힐 값 '{c}' 의 비율이 가장 최근 구간에서만 급히 줄었습니다(앞 {base:.0%} → 마지막 "
                    f"{rates[-1]:.0%}). 결과가 아직 확정되지 않은 행일 수 있습니다(관찰 기간 미달)."
                )
    last = t >= t.quantile(0.9)
    blank_all, blank_last = float(yy.isna().mean()), float(yy[last].isna().mean())
    if (
        yy.isna().sum() >= 5
        and blank_last >= max(3 * blank_all, 0.2)
        and yy[last].isna().sum() >= 0.5 * yy.isna().sum()
    ):
        return (
            True,
            f"맞힐 값이 빈 행이 가장 최근 날짜 쪽에 몰려 있습니다({blank_last:.0%}). "
            "아직 결과가 나오지 않은 행일 수 있습니다.",
        )
    return False, ""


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


def text_in_number(note: dict[str, Any]) -> Result:
    """표를 읽으며 숫자 열 안에서 본 글자·표기(읽기 기록에서 옮긴다 — 다시 세지 않는다)."""
    said = []
    if bad := note.get("bad_numbers"):
        said.append(f"숫자로 읽지 못한 값 {bad['count']:,}개(예: {', '.join(map(str, bad['examples'][:3]))})")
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
