"""정답이 새어 들어간 열 찾기 — 결과가 나온 뒤에 적힌 값, 정답을 옮겨 적은 값, 정답을 만든 재료.

여기서는 의심만 한다. 예측하기 전에 이미 아는 값인지는 자료만으로 알 수 없어 사람에게 묻는다.
"""

from __future__ import annotations

import os
import re
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.column_names import get_readable_name, is_named_like

COPY = 0.95  # 열 하나로 맞힌 정도(0=찍기, 1=완벽). 이 이상이면 정답을 옮겨 적은 것으로 의심한다
STRONG = 0.80  # 혼자서 많이 맞히는 열 — 원래 중요한 열일 수도 있어 가볍게 묻는다
FORMULA = 0.995  # 열 몇 개의 계산으로 설명되는 정도(R2)
_MAX_PARTS = 10  # 계산식 하나에 들어갈 수 있는 열 수
_MAX_PAIRED = 12  # 숫자 열이 이보다 많으면 두 열을 곱한 재료는 보지 않는다

# 결과가 나온 뒤에 적히는 일이 많은 이름. 흔한 말이라 이름만으로는 막지 않고 가볍게 묻는다(뜻은 AI 가 본다)
_LATE_NAME = re.compile(
    r"회수|추심|위약금|환불|정산|보상금|사유|처리\s*(?:결과|상태|코드)|조치|종료|해지|탈퇴|폐업|사망"
)
_LATE_WORD = set(
    "recovered recovery collected penalty refund refunded chargeback settled settlement cancelled canceled closed "
    "terminated termination reason resolution resolved discharge payout outcome".split()
)
_EARLY_NAME = re.compile(
    r"(?i)(?:이전|과거|기존|직전|최근|지난|(?:신청|방문|내원|문의|가입|접수|상담|입원)_?\s*사유|"
    r"prev|prior|past|hist|last_|before|(?:^|_)(?:pre|old)(?:_|$))"
)
_RESULT_NAME = re.compile(
    r"(?i)(?:여부$|불량|고장|결함|이탈|합격|defect|fail|fault|fraud|churn|default|target|label|(?:^|_)(?:is|has)_)"
)


ENOUGH = 50  # 값이 이만큼은 있어야 식이나 순서를 확인한다. 분석을 받는 가장 적은 행 수(MIN_ROWS)와 같다


def measure_same_order(x: pd.Series, y: pd.Series) -> float:
    """숫자 정답과 크기 순서가 같은 정도(순위 상관의 제곱). 반올림하거나 로그를 취한 사본도 1 에 가깝다."""
    if not is_number(x) or not is_number(y):
        return 0.0
    both = x.notna() & y.notna()
    if both.sum() < ENOUGH or x[both].nunique() < 3:
        return 0.0
    r = x[both].rank().corr(y[both].rank())
    return 0.0 if pd.isna(r) else float(r * r)


def group_values(x: pd.Series) -> tuple[pd.Series, str | None]:
    """(값 묶음, 유난히 잦은 값). 숫자 열은 '빈 값 · 잦은 값(보통 0) · 그 밖의 값' 으로 묶는다."""
    if not is_number(x) and not is_date(x):
        return x.where(x.notna(), "빈 값"), None
    key = pd.Series(np.where(x.isna(), "빈 값", "값 있음"), index=x.index)
    counts = x.value_counts()
    if not is_number(x) or len(counts) < 3:
        return key, None
    # 잦은 값: 30% 이상이거나, 30행 넘게 나오며 그다음으로 잦은 값보다 다섯 배 넘게 많다(다 갚은 대출의 잔액 0)
    if counts.iloc[0] < 0.3 * len(x) and not (counts.iloc[0] >= 30 and counts.iloc[0] >= 5 * counts.iloc[1]):
        return key, None
    common = f"{counts.index[0]:g}"
    key[(x == counts.index[0]).to_numpy()] = common
    return key.replace("값 있음", f"{common} 이외"), common


def find_giveaway_value(x: pd.Series, y: pd.Series) -> str | None:
    """어떤 값이면 답이 거의 정해지는지. 그런 값이 있으면 그 값을 설명하는 말.

    - 어느 열이든: 그 값인 행의 98% 이상이 드문 종류 하나(30행 이상, 그 종류의 20% 이상)
    - 빈 값·0 이 많은 숫자 열: 값이 적힌 행의 85% 이상이 한 종류이고 그 종류의 절반 이상이 거기 있다.
      결과가 나온 대상에게만 적는 값(위약금·회수 금액)이 이런 모양이다.
    """
    key, common = group_values(x)
    if key.nunique() > 1000:
        return None
    if common is None and (is_number(x) or is_date(x)) and x.notna().all():
        return None  # 빈칸도 유난히 잦은 값도 없는 숫자 — 나눌 묶음이 하나뿐이다
    table = pd.crosstab(key, y)
    rows, sizes = table.sum(axis=1), table.sum(axis=0)
    sparse = common is not None or (is_number(x) or is_date(x)) and x.isna().mean() >= 0.3
    for c in table.columns:
        pure, part = table[c] / rows, table[c] / sizes[c]
        hit = (table[c] >= 30) & (pure >= 0.98) & (part >= 0.2) & (sizes[c] < sizes.max())
        if sparse:
            filled = ~table.index.isin(["빈 값", common])
            hit |= filled & (table[c] >= 30) & (pure >= 0.85) & (part >= 0.5) & (pure >= 1.5 * sizes[c] / len(y))
        if hit.any():
            return str(hit.idxmax())
        # 값이 적혀 있기만 하면 언제나 같은 답 — 많은 쪽 종류라도 50행이 모두 그럴 수는 없다(시신 번호 → 사망)
        written = y[x.notna()]
        if 50 <= len(written) <= 0.95 * len(y) and sizes[c] <= 0.8 * len(y) and (written == c).mean() >= 0.995:
            return "값 있음"
    return None


def find_cut_rule(x: pd.Series, y: pd.Series) -> str | None:
    """숫자인 맞힐 값을 어느 기준에서 끊어 정한 열인지(질소 10 초과 → 부적합). 그렇다면 어떻게 갈리는지.

    종류마다(날짜나 숫자는 비었는지 적혔는지로) 맞힐 값의 범위가 서로 겹치지 않아야 한다. 잘못 적힌 줄이 있을 수 있어
    종류마다 1%는 어긋나도 된다. 다섯 줄이 우연히 한쪽 끝에만 몰리는 일은 없다고 봐도 된다.
    """
    key, _ = group_values(x)
    if is_number(x) and 2 <= x.nunique() <= 12:  # 0 · 1 이나 1 · 2 로 적은 판정
        key = x.map("{:g}".format).where(x.notna(), "빈 값")
    sizes = key.value_counts()
    if not 2 <= len(sizes) <= 12 or sizes.iloc[-1] < 5 or y.nunique() < 10:
        return None
    spans = []
    for k in sizes.index:
        v = np.sort(y[(key == k).to_numpy()].to_numpy(dtype=float))
        off = int(0.01 * len(v))
        spans.append((v[off], v[len(v) - 1 - off], str(k)))
    spans.sort()
    # 두 종류가 한 값에서만 맞닿아도(둘 다 0) 기준으로 끊은 것이라 할 수 없다
    if any(a[1] >= b[0] for a, b in zip(spans, spans[1:], strict=False)):
        return None
    return ", ".join(f"'{k}' 는 {low:g} ~ {high:g}" for low, high, k in spans[:4])


def find_filled_up_columns(d: pd.DataFrame, y: pd.Series, columns: list[str]) -> list[tuple[str, str, str]]:
    """[(쌓인 열, 한도 열, 그 종류)]. 어떤 결과인 줄에서만 쌓인 값이 한도에 다 찬다(다 갚음 → 갚은 원금 = 대출액).

    한쪽이 늘 다른 쪽 이하이고, 둘이 같은 줄은 드물며, 그 줄의 98% 이상이 드문 결과 하나다.
    결과가 나온 뒤에야 다 차는 값이라 정답이 새는 열이다.
    """
    numbers = [c for c in columns if is_number(d[c]) and d[c].nunique() > 2][:60]
    if len(numbers) < 2 or len(y) < ENOUGH:
        return []
    if len(y) > 20_000:  # 짝이 많아도 1초 안팎에 끝나게 고르게 뽑아 본다
        keep = np.sort(np.random.default_rng(0).choice(len(y), 20_000, replace=False))
        d, y = d.iloc[keep], y.iloc[keep]
    sizes = y.value_counts()
    values = {c: d[c].astype(float).to_numpy() for c in numbers}
    out: list[tuple[str, str, str]] = []
    for a, b in combinations(numbers, 2):
        x, z = values[a], values[b]
        both = ~np.isnan(x) & ~np.isnan(z)
        if both.sum() < ENOUGH:
            continue
        # 한도가 0 이거나 가장 작은 값인 줄은 둘 다 비어 있을 뿐 다 찬 것이 아니다(활동 0 = 활동 0)
        low = np.nanmin(np.minimum(x, z)[both])
        same = both & (np.abs(x - z) <= 1e-6 * np.maximum(1.0, np.abs(z))) & (z != 0) & (z > low)
        if not 30 <= same.sum() <= 0.5 * both.sum():
            continue
        below = float((x[both] <= z[both] + 1e-6 * np.maximum(1.0, np.abs(z[both]))).mean())
        above = float((x[both] >= z[both] - 1e-6 * np.maximum(1.0, np.abs(z[both]))).mean())
        if max(below, above) < 0.99:
            continue
        counts = y[same].value_counts()
        c = counts.index[0]
        if counts.iloc[0] >= 0.98 * same.sum() and counts.iloc[0] >= 0.2 * sizes[c] and sizes[c] < sizes.max():
            out.append((a, b, str(c)) if below >= above else (b, a, str(c)))
    return out


def is_category_like(x: pd.Series) -> bool:
    """몇 가지로 나눠 적은 열인지(색·모양). 결과가 나온 대상에게만 적는 금액·번호와 다르다."""
    return not is_number(x) and not is_date(x) and x.isna().mean() < 0.05


def is_late_sounding(name: str) -> bool:
    """이름이 '결과가 나온 뒤에 적는 값'처럼 들리는지."""
    words = re.findall(r"[a-z]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", get_readable_name(name)).lower())
    return bool(is_named_like(_LATE_NAME, name) or _LATE_WORD & set(words)) and not is_named_like(_EARLY_NAME, name)


def is_sibling_result(name: str, target: str) -> bool:
    """'불량A_여부' 와 '불량B_여부' 처럼 정답과 함께 나오는 다른 결과로 보이는지."""
    if name == target or not (is_named_like(_RESULT_NAME, name) and is_named_like(_RESULT_NAME, target)):
        return False
    a, b = get_readable_name(name), get_readable_name(target)
    start = len(os.path.commonprefix([a, b]))
    end = len(os.path.commonprefix([a[start:][::-1], b[start:][::-1]]))
    return start + end >= 0.6 * max(len(a), len(b))


def explain_suspicion(name: str, target: str, score: float, value: str | None) -> dict[str, Any] | None:
    """열 하나를 의심하는 이유. sure=True 면 답을 듣기 전에는 다음으로 넘어가지 않는다."""
    if score >= COPY:
        code, why, sure = "copy", "이 열 하나로 답을 거의 맞힙니다", True
    elif value is not None:
        code, why, sure = "value", f"값이 '{value}' 이면 답이 거의 정해집니다", True
    elif score >= 0.3 and is_sibling_result(name, target):
        code, why, sure = "sibling", f"'{target}' 과(와) 같은 때에 나오는 다른 결과로 보입니다", True
    elif score >= 0.1 and is_late_sounding(name):  # 이름만으로는 약한 근거다. 답도 꽤 맞힐 때만 막는다
        code, why, sure = "name", "이름을 보면 결과가 나온 뒤에 적는 값일 수 있습니다", score >= 0.5
    elif score >= STRONG:
        code, why, sure = "strong", "혼자서도 답을 많이 맞힙니다", False
    else:
        return None
    return {"column": name, "score": score, "value": value, "code": code, "why": why, "sure": sure}


# ---------------------------------------------------------------------------
# 계산식 — 정답이 다른 열들의 합·차·곱·몫으로 만들어졌는지
# ---------------------------------------------------------------------------
def find_formula(d: pd.DataFrame, y: pd.Series, columns: list[str]) -> dict[str, Any] | None:
    """숫자 정답을 만든 열들. {"columns": [...], "how": "sum" | "product" | "mixed", "fit": R2}. 없으면 None.

    mixed 는 두 열을 곱한 값을 더한 것(단가 x 수량 + 배송비)이다.
    """
    if not is_number(y):
        return None
    numbers = [c for c in columns if is_number(d[c]) and d[c].nunique() > 1]
    table = d[numbers].astype(float).replace([np.inf, -np.inf], np.nan)
    truth = y.astype(float).replace([np.inf, -np.inf], np.nan)
    parts = {(c,): table[c] for c in numbers}
    found = [_find_sum_parts(parts, truth, "sum")]
    partly = _find_hidden_sum(table, truth, found[0])
    if len(numbers) <= _MAX_PAIRED:
        pairs = {(a, b): table[a] * table[b] for a, b in combinations(numbers, 2)}
        found.append(_find_sum_parts({**parts, **pairs}, truth, "sum"))
    # 로그를 취하면 곱은 합이, 몫은 차가 된다
    logs = {(c,): np.log(table[c].where(table[c] > 0)) for c in numbers}
    found.append(_find_sum_parts(logs, np.log(truth.where(truth > 0)), "product"))
    best = [f for f in found if f and f["fit"] >= FORMULA and len(f["columns"]) >= 2]
    return max(best, key=lambda f: (round(f["fit"], 3), -len(f["columns"])), default=partly)


def _find_hidden_sum(table: pd.DataFrame, y: pd.Series, found: dict[str, Any] | None) -> dict[str, Any] | None:
    """표에 없는 항목이 있어 딱 맞지는 않아도, 다른 열을 그대로 더하고 뺀 값인지(팁 = 총액 - 요금 - 수수료).

    그대로 더하고 뺐을 때 남는 값이 몇 가지뿐이면, 우연이 아니라 셈으로 만든 값이다.
    정답에서 가장 흔한 값(팁 0원)인 줄은 빼고 본다. 그 줄만으로는 셈인지 알 수 없다.
    """
    if not found or not 0.5 <= found["fit"] < FORMULA or len(found["columns"]) < 2:
        return None
    d = table[found["columns"]].assign(_y=y).dropna()
    by = np.linalg.lstsq(np.c_[d[found["columns"]], np.ones(len(d))], d["_y"], rcond=None)[0][:-1]
    d = d[d["_y"] != d["_y"].mode().iloc[0]]
    if len(d) < 200:
        return None
    left = d["_y"] - sum(np.sign(b) * d[c] for c, b in zip(found["columns"], by, strict=True))

    def measure_top_share(v: pd.Series) -> float:
        """가장 잦은 값 20가지가 차지하는 비율."""
        return float(v.round(6).value_counts(normalize=True).head(20).sum())

    return found if measure_top_share(left) >= 0.9 and measure_top_share(d["_y"]) <= 0.6 else None


def find_pair(d: pd.DataFrame, y: pd.Series, columns: list[str]) -> list[str]:
    """따로 보면 모르지만 둘을 함께 보면 답이 정해지는 두 열(두 사람의 선택 → 짝이 됨). 없으면 빈 목록."""
    names = [c for c in columns if 2 <= d[c].nunique() <= 10]
    codes = {c: pd.factorize(d[c])[0] + 1 for c in names}
    kinds, n = pd.factorize(y)[0], len(y)
    size = int(kinds.max()) + 1
    if n < 200 or size < 2 or size > 20:
        return []

    def measure_hit_rate(key: np.ndarray) -> float:
        """이 값마다 가장 잦은 답을 고를 때 맞는 비율. 10행이 안 되는 칸은 틀린 것으로 본다."""
        table = np.bincount(key * size + kinds, minlength=(int(key.max()) + 1) * size).reshape(-1, size)
        return float(table.max(axis=1)[table.sum(axis=1) >= 10].sum()) / n

    alone = {c: measure_hit_rate(codes[c]) for c in names}
    base = float(np.bincount(kinds).max()) / n

    def measure_purity(c: str) -> float:
        """답이 한쪽으로 갈리는 정도 — 어느 값에서나 '아니오'가 더 많아도, 얼마나 많은지가 다르면 높다."""
        table = np.bincount(codes[c] * size + kinds, minlength=12 * size).reshape(-1, size).astype(float)
        return float(((table**2).sum(axis=1) / np.maximum(table.sum(axis=1), 1)).sum())

    top = sorted(names, key=lambda c: -measure_purity(c))[:15]
    for a, b in combinations(top, 2):
        both = measure_hit_rate(codes[a] * 12 + codes[b])
        if both >= FORMULA and 1 - both <= 0.1 * min(1 - base, 1 - alone[a], 1 - alone[b]):
            return [a, b]
    return []


def _find_sum_parts(parts: dict[tuple[str, ...], pd.Series], goal: pd.Series, how: str) -> dict[str, Any] | None:
    """남은 차이를 가장 잘 설명하는 재료를 하나씩 더하고, 없어도 되는 것은 뺀다."""
    y = goal.to_numpy(dtype=float)
    names = [k for k, v in parts.items() if v.notna().mean() >= 0.7 and v.std() > 0]
    if np.isfinite(y).sum() < max(ENOUGH, 0.7 * len(y)) or not names:
        return None
    X = np.column_stack([((parts[k] - parts[k].mean()) / parts[k].std()).to_numpy(dtype=float) for k in names])
    filled = np.nan_to_num(X)
    picked: list[int] = []
    fit, rest = 0.0, np.nan_to_num(y - np.nanmean(y))
    while len(picked) < min(_MAX_PARTS, len(names)) and fit < 0.9999:
        pull = np.abs(filled.T @ rest)
        pull[picked] = -1
        best = int(pull.argmax())
        new_fit, new_rest = _fit_linear(X[:, [*picked, best]], y)
        if new_fit - fit < 0.0005 and len(picked) >= 2:
            break
        picked, fit, rest = [*picked, best], new_fit, new_rest
    for i in list(picked):
        others = [j for j in picked if j != i]
        if others and fit - _fit_linear(X[:, others], y)[0] < 0.002:
            picked = others
            fit = _fit_linear(X[:, picked], y)[0]
    used = dict.fromkeys(c for i in picked for c in names[i])
    mixed = any(len(names[i]) > 1 for i in picked)
    return {"columns": list(used), "how": "mixed" if mixed else how, "fit": round(fit, 4)}


def _fit_linear(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """(설명되는 정도, 남은 차이). 빈 값이 있는 행과, 잘못 적힌 극단값일 수 있는 가장 안 맞는 2%는 뺀다."""
    use = np.isfinite(y) & np.isfinite(X).all(axis=1)
    rest = np.zeros(len(y))
    if use.sum() < max(ENOUGH, 0.5 * len(y)):
        return 0.0, rest
    table, fit = np.c_[X, np.ones(len(X))], 0.0
    for _ in range(3):
        left = y - table @ np.linalg.lstsq(table[use], y[use], rcond=None)[0]
        total = float(((y[use] - y[use].mean()) ** 2).sum())
        fit = 1 - float((left[use] ** 2).sum()) / total if total else 0.0
        rest = np.where(use, left, 0.0)
        everyone = np.isfinite(left)
        use = everyone & (np.abs(left) <= np.quantile(np.abs(left[everyone]), 0.98))
    return fit, rest
