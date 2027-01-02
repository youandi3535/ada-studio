"""타깃 후보 점검 — 배울 수 있는 열인지, 지금 열들로 맞힐 수 있는지. 답이 새는 열은 ``leak_checks`` 가 찾는다."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import has_decimals, is_date, is_number
from pipelines.tabular_ml.diagnosis.column_names import find_places, is_named_like
from pipelines.tabular_ml.diagnosis.copy_checks import encode_columns, encode_rows
from pipelines.tabular_ml.diagnosis.leak_checks import (
    ENOUGH,
    FORMULA,
    STRONG,
    explain_suspicion,
    find_cut_rule,
    find_filled_up_columns,
    find_formula,
    find_giveaway_value,
    find_pair,
    is_category_like,
    measure_same_order,
)
from pipelines.tabular_ml.diagnosis.target_meaning import MIN_PER_CLASS
from pipelines.tabular_ml.diagnosis.time_checks import find_time_order

AFTER_RESULT = "결과가 나온 뒤에 채워진 값"
UNDATED = "날짜가 없는"  # 언제 적힌 값인지 모르는 열의 까닭이 시작하는 말. 관계가 강하다는 뜻이 아니다
MIN_ROWS = ENOUGH  # 이보다 적으면 나눠서 확인할 수조차 없다. 500행이 안 되면 결과가 흔들린다고 따로 알린다
NOTABLE = 0.1  # 열 하나로 이만큼 맞히면 사람과 AI 에게 따로 보여 준다(0=찍기, 1=완벽)
TOO_GOOD = 0.99  # 열을 모두 합쳐 이만큼 맞히면(1=완벽) 정답이 섞여 들었는지 의심한다
_SAMPLE = 4000
_LARGEST = 1e37  # 나무 모델은 이보다 큰 수를 받지 못한다. 값의 차례만 보므로 줄여도 결과가 같다

_TARGET_EXACT = re.compile(r"(?i)^(?:target|label|class|y|outcome|result|타깃|타겟|정답|라벨|결과)$")
_TARGET_HINT = re.compile(
    r"(?i)(?:여부$|이탈|해지|불량|고장|합격|재구매|churn|survived|default|fraud|target|label|(?<![a-z])is_)"
)


def get_target_type(y: pd.Series) -> str:
    """classification | regression."""
    v = y.dropna()
    if not is_number(y) or is_date(y):
        return "classification"
    uniq = v.nunique()
    if uniq > 2 and v.value_counts().median() < 3:
        return "regression"
    return "classification" if not has_decimals(v) and uniq <= min(20, 0.05 * len(v) + 1) else "regression"


def explain_target_problem(y: pd.Series, kind: str | None = None) -> str | None:
    """타깃으로 쓸 수 없는 이유. 쓸 수 있으면 None."""
    v = y.dropna()
    if is_date(y):
        return "날짜 열이라 예측할 값으로 쓸 수 없습니다."
    if len(v) < MIN_ROWS:
        return f"값이 있는 행이 {len(v)}개뿐입니다(최소 {MIN_ROWS}개)."
    counts = v.value_counts()
    if len(counts) < 2:
        return "값이 한 종류뿐입니다."
    if (kind or get_target_type(y)) == "classification":
        big = int((counts >= MIN_PER_CLASS).sum())
        # 0·1·2 는 센 수일 수도 있다. 1 과 2 를 더해 충분하면 '일어나는지'는 맞힐 수 있으니, 정하기 전에는 막지 않는다
        events = kind is None and len(counts) > 2 and _is_from_zero(v) and int((v != 0).sum()) >= MIN_PER_CLASS
        if big < 2 and not events:
            return f"{MIN_PER_CLASS}건 이상 있는 종류가 {big}개뿐입니다(최소 2개)."
    elif len(v) - int(counts.iloc[0]) < MIN_PER_CLASS:
        return f"가장 흔한 값을 빼면 {len(v) - int(counts.iloc[0])}건뿐입니다(최소 {MIN_PER_CLASS}건)."
    return None


def _is_from_zero(v: pd.Series) -> bool:
    return bool(is_number(v) and v.min() == 0 and (v % 1 == 0).all())


def is_maybe_outcome(name: str, y: pd.Series) -> bool:
    """이름이 결과를 말하고 값이 몇 종류뿐인지(당뇨여부·고장·합격)."""
    plain = re.sub(r"(?i)^is_", "", name)  # is_ 는 예/아니오라는 말일 뿐이다(is_weekend)
    return y.nunique() <= 20 and any(is_named_like(p, plain) for p in (_TARGET_EXACT, _TARGET_HINT))


def guess_target(columns: list[dict[str, Any]], usable: list[str]) -> str | None:
    """이름만으로 확실한 타깃이 하나일 때만 고른다. 애매하면 사람에게 묻는다."""
    places = find_places(c["name"] for c in columns)
    names = [c["name"] for c in columns if c["name"] in usable and c["name"] not in places]
    for pattern in (_TARGET_EXACT, _TARGET_HINT):
        hits = [n for n in names if is_named_like(pattern, n)]
        if len(hits) == 1:
            return hits[0]
    return None


# ---------------------------------------------------------------------------
# 점수 — 경고에만 쓴다. 변수 선택에는 쓰지 않는다.
# ---------------------------------------------------------------------------
def encode_column(x: pd.Series, top_k: int = 30) -> np.ndarray:
    if is_date(x):
        x = x.astype("int64").where(x.notna())
    if is_number(x):
        v = x.astype(float).replace([np.inf, -np.inf], np.nan).clip(-_LARGEST, _LARGEST)
        return np.c_[v.fillna(v.median() if v.notna().any() else 0).to_numpy(), x.isna().to_numpy()].astype(float)
    top = x.value_counts().index[:top_k]
    blocks = [(x == t).to_numpy() for t in top] or [np.zeros(len(x), dtype=bool)]
    return np.column_stack([*blocks, x.isna().to_numpy()]).astype(float)


def make_scorer(y: pd.Series, kind: str) -> Callable[[np.ndarray], float]:
    """이 정답을 맞혀 보는 채점기. 나누는 법은 정답에만 달려 있어, 열이 수천 개여도 한 번만 나눈다.

    점수는 얕은 나무로 교차 검증한 것이다 — 분류는 찍기=0·완벽=1 로 맞춘 균형 정확도, 회귀는 설명력(R2).
    """
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    if kind != "classification":
        goal = y.to_numpy(dtype=float)
        folds = list(KFold(5, shuffle=True, random_state=0).split(goal))

        def score_explained(X: np.ndarray) -> float:
            scores = []
            for train, test in folds:
                m = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=0)
                left = float(((goal[test] - m.fit(X[train], goal[train]).predict(X[test])) ** 2).sum())
                spread = float(((goal[test] - goal[test].mean()) ** 2).sum())
                scores.append(1 - left / spread if spread else float(left == 0))
            return max(0.0, float(np.mean(scores)))

        return score_explained

    counts = y.value_counts()
    ok = y.isin(counts.index[counts >= 5]).to_numpy()
    names, goal = np.unique(y[ok].astype(str).to_numpy(dtype=str), return_inverse=True)
    k = len(names)
    if k < 2:
        return lambda X: 0.0
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(goal, goal))
    # 나무는 한 번에 값 하나씩 가르므로, 종류가 많으면 그만큼 깊어야 정답을 옮겨 적은 열을 알아본다
    depth = min(max(4, k), 40)

    def score_balanced(X: np.ndarray) -> float:
        X, scores = X[ok], []
        for train, test in folds:
            m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, class_weight="balanced", random_state=0)
            right = m.fit(X[train], goal[train]).predict(X[test]) == goal[test]
            scores.append(np.mean(np.bincount(goal[test], right, k) / np.bincount(goal[test], minlength=k)))
        return max(0.0, float((np.mean(scores) - 1 / k) / (1 - 1 / k)))

    return score_balanced


def measure_signal_strength(X: np.ndarray, y: pd.Series, kind: str, rounds: int = 200) -> tuple[float, float]:
    """(찍기와 구별되지 않을 확률, 입력 전체로 맞힌 정도 — 분류는 AUC, 회귀는 상관)."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

    rng = np.random.default_rng(0)
    params = {"n_estimators": 100, "min_samples_leaf": 5, "random_state": 0, "n_jobs": 1}
    if kind == "regression":
        cv = KFold(5, shuffle=True, random_state=0)
        out = cross_val_predict(RandomForestRegressor(max_features=0.5, **params), X, y, cv=cv)
        truth = y.to_numpy(dtype=float)
        if out.std() == 0:
            return 1.0, 0.0

        def score_trial(t: np.ndarray) -> float:
            return float(np.corrcoef(out, t)[0, 1])
    else:
        counts = y.value_counts()
        ok = y.isin(counts.index[counts >= 5]).to_numpy()
        X, truth = X[ok], pd.factorize(y[ok])[0]
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        forest = RandomForestClassifier(class_weight="balanced", **params)
        proba = cross_val_predict(forest, X, truth, cv=cv, method="predict_proba")
        ranks = np.column_stack([pd.Series(proba[:, k]).rank().to_numpy() for k in range(proba.shape[1])])
        sizes = np.bincount(truth, minlength=proba.shape[1])

        def score_trial(t: np.ndarray) -> float:  # 클래스별 AUC 평균 (순위 합으로 계산)
            sums = np.array([ranks[t == k, k].sum() for k in range(len(sizes))])
            return float(np.mean((sums - sizes * (sizes + 1) / 2) / (sizes * (len(t) - sizes))))

    real = score_trial(truth)
    return (1 + sum(score_trial(rng.permutation(truth)) >= real for _ in range(rounds))) / (rounds + 1), real


def _sample_rows(d: pd.DataFrame, y: pd.Series, kind: str) -> tuple[pd.DataFrame, pd.Series]:
    if len(d) <= _SAMPLE:
        return d, y
    rng = np.random.default_rng(0)
    if kind == "regression":
        keep = rng.choice(len(d), _SAMPLE, replace=False)
    else:  # 다수 쪽만 줄여 드문 클래스를 지킨다
        rare = (y != y.value_counts().index[0]).to_numpy()
        a, b = np.flatnonzero(rare), np.flatnonzero(~rare)
        half = _SAMPLE // 2
        keep = np.r_[rng.choice(a, min(half, len(a)), replace=False), rng.choice(b, min(half, len(b)), replace=False)]
    keep.sort()
    return d.iloc[keep], y.iloc[keep]


def score_one_column(df: pd.DataFrame, column: str, target: str, kind: str) -> float:
    """열 하나만으로 타깃을 맞히는 정도."""
    ok = df[target].notna()
    d, y = _sample_rows(df[ok], df.loc[ok, target], kind)
    return _score_column(encode_column(d[column]), d[column], y, kind, make_scorer(y, kind))


def look_for_leak(df: pd.DataFrame, column: str, target: str, kind: str) -> tuple[float, dict[str, Any] | None]:
    """열 하나를 따로 본다. (혼자 맞히는 정도, 의심하는 이유 또는 None)."""
    ok = df[target].notna()
    score = round(score_one_column(df, column, target, kind), 3)
    value = (
        find_giveaway_value(*_sample_evenly(df.loc[ok, column], df.loc[ok, target]))
        if kind == "classification"
        else None
    )
    return score, explain_suspicion(column, target, score, value)


def _sample_evenly(x: pd.Series, y: pd.Series) -> tuple[pd.Series, pd.Series]:
    """값 하나가 답을 정하는지는 원래 비율로 봐야 한다. 크면 종류를 가리지 않고 10만 행만 고르게 뽑는다."""
    if len(x) <= 100_000:
        return x, y
    keep = np.random.default_rng(0).choice(len(x), 100_000, replace=False)
    return x.iloc[keep], y.iloc[keep]


def _score_column(
    encoded: np.ndarray, x: pd.Series, y: pd.Series, kind: str, grade: Callable[[np.ndarray], float]
) -> float:
    score = grade(encoded)
    return max(score, measure_same_order(x, y)) if kind == "regression" else score


def check_target(
    df: pd.DataFrame,
    target: str,
    inputs: list[str],
    ids: list[str],
    *,
    kind: str | None = None,
    memo: dict[Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """타깃 하나를 끝까지 점검한다. df 는 날짜를 해석한 작업용 표.

    memo: 여러 번 판정할 때 결과를 다시 쓰는 곳. 답에 따라 값이 바뀐 열이 하나라도 있으면 다시 계산한다.
    """
    kind = kind or get_target_type(df[target])
    if memo is None:
        return _check_target(df, target, inputs, ids, kind)
    used = [target, *inputs, *ids]
    key = (target, kind, len(df), tuple(inputs), tuple(ids), tuple(_hash_values(df[c]) for c in used))
    if key not in memo:
        memo[key] = _check_target(df, target, inputs, ids, kind)
    return copy.deepcopy(memo[key])


def _hash_values(s: pd.Series) -> int:
    """값이 하나라도 다르면 달라지는 번호."""
    return hash(pd.util.hash_pandas_object(s, index=False).to_numpy().tobytes())


def _check_target(df: pd.DataFrame, target: str, inputs: list[str], ids: list[str], kind: str) -> dict[str, Any]:
    y_all = df[target]
    out: dict[str, Any] = {"name": target, "type": kind, "problem": explain_target_problem(y_all, kind)}
    ok = y_all.notna()
    d, y = df[ok], y_all[ok]
    counts = y.value_counts()
    out.update(rows=int(len(y)), missing=int((~ok).sum()), n_unique=int(len(counts)))
    if kind == "classification":
        out["classes"] = [[str(k)[:60], int(v)] for k, v in counts.head(20).items()]
        out["smallest_class"] = int(counts.min())
        rare = [str(k) for k in counts.index[counts < MIN_PER_CLASS]]
        out["rare_all"], out["rare_classes"] = rare, [k[:60] for k in rare[:20]]
    if out["problem"]:
        return out

    out["order"] = find_time_order(d, y, kind)
    # 같은 입력인데 정답이 다른 행 — 값 조합이 다양할 때만 뜻이 있다
    if inputs:
        h = pd.Series(encode_rows(encode_columns(d, inputs)), index=d.index)
        if h.nunique() >= 0.5 * len(d):
            out["contradictions"] = round(float((y.groupby(h).transform("nunique") > 1).mean()), 4)

    ds, ys = _sample_rows(d, y, kind)
    encoded = {c: encode_column(ds[c]) for c in inputs}
    grade = make_scorer(ys, kind)
    scores = {c: round(_score_column(encoded[c], ds[c], ys, kind, grade), 3) for c in inputs}
    out["scores"] = dict(sorted(scores.items(), key=lambda kv: -kv[1])[:30])
    # 적혀 있는지만 봐도 답이 보이는 열은 결과가 나온 뒤에 적은 것일 때가 많다
    empty = {c: round(grade(encoded[c][:, -1:]), 3) for c in out["scores"]
             if scores[c] >= NOTABLE and 0.05 <= ds[c].isna().mean() <= 0.95}  # fmt: skip
    out["blank_scores"] = {c: s for c, s in empty.items() if s >= NOTABLE and s >= 0.5 * scores[c]}
    suspects = []
    for c in inputs:
        value = find_giveaway_value(*_sample_evenly(d[c], y)) if kind == "classification" else None
        cut = find_cut_rule(d[c], y) if kind == "regression" else None
        if cut:
            why = (
                f"종류마다 '{target}' 의 범위가 겹치지 않습니다({cut}). 그 값을 보고 정한 열이면 답이 그대로 드러납니다"
            )
            suspects.append({"column": c, "score": scores[c], "value": None, "code": "cut", "why": why, "sure": True})
        else:
            suspects.append(explain_suspicion(c, target, scores[c], value))
    if kind == "classification":
        weak = [c for c, s in zip(inputs, suspects, strict=True) if not s or not s["sure"]]
        for grown, cap, label in find_filled_up_columns(d, y, weak):
            at = inputs.index(grown)
            if not (suspects[at] or {}).get("sure"):
                why = f"결과가 '{label}' 인 줄에서만 '{grown}' 이(가) '{cap}' 에 다 찹니다({AFTER_RESULT})"
                suspects[at] = {"column": grown, "score": scores[grown], "value": label, "code": "value",
                                "why": why, "sure": True}  # fmt: skip
    # 색·모양처럼 나눠 적은 열 여럿이 저마다 답을 가르면, 새는 열이 아니라 원래 잘 갈리는 자료다(독버섯).
    # 다만 하나로 완전히 맞히는 열은 정답을 옮겨 적은 것이라 그대로 묻는다
    kinds = [s for s in suspects if s and s["code"] in ("value", "copy") and is_category_like(d[s["column"]])]
    if sum(s["code"] == "value" for s in kinds) >= 2:
        for s in kinds:
            s["sure"] = s["score"] >= FORMULA
    # 혼자서 답을 많이 맞히는 열이 하나뿐이면 결과가 그 열을 넣고 빼는 데 달려 있다 — 답을 듣기 전에는 넘어가지 않는다.
    # 여럿이면 원래 잘 갈리는 자료일 수 있어 가볍게 묻는다
    strong = [s for s in suspects if s and s["score"] >= STRONG]
    if len(strong) == 1 and strong[0]["code"] == "strong":
        strong[0].update(sure=True, why="이 열 하나만 혼자서 답을 많이 맞힙니다", alone=True)
    out["leaks"] = sorted((s for s in suspects if s), key=lambda s: (not s["sure"], -s["score"]))
    # 정답을 옮겨 적은 열은 계산식을 찾을 때 뺀다. 혼자 잘 맞힐 뿐인 열은 남긴다 — 다른 열과 더해 정답이 되기도 한다
    sure = {s["column"] for s in out["leaks"] if s["sure"] and not s.get("alone")}
    if inputs:
        rest = [c for c in inputs if c not in sure]
        out["formula"] = find_formula(ds, ys, rest) if kind == "regression" else None
        out["pair"] = find_pair(d, y, rest) if kind == "classification" else []
        X = np.hstack([encoded[c][:, :11] if encoded[c].shape[1] > 12 else encoded[c] for c in inputs])
        p, together = measure_signal_strength(X, ys, kind)
        out["signal_p"], out["together"] = round(p, 4), round(together, 3)
        out["too_good"] = together >= TOO_GOOD and not sure and not out["formula"] and not out["pair"]
    linked = []
    for c in ids:
        z = pd.to_numeric(ds[c].astype(str).str.replace(r"\D", "", regex=True).str[-12:], errors="coerce")
        if z.notna().all() and grade(encode_column(z)) >= 0.3:
            linked.append(c)
    out["linked_ids"] = linked
    return out
