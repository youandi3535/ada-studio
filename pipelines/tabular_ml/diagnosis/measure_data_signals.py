"""measure_data_signals — 자료의 신호 재기 (불균형·상관·범주 개수·타깃 관련도).

1단계에서만 부른다. 결과는 data_profile 에 담겨 모델 추천·전처리·해석 단계가 읽는다.
분류/회귀·번호 열·정답이 새는 열은 여기서 판정하지 않고 1단계가 확정한 것을 옮겨 적는다.
"""

from __future__ import annotations

from typing import Any

from ada.core.logger import get_logger
from pipelines.tabular_ml.diagnosis.classify_data_archetype import classify_archetypes
from pipelines.tabular_ml.diagnosis.facts_from_diagnosis import facts_from_diagnosis

log = get_logger("measure_data_signals")


def compute_preprocessing_thresholds_suggested(
    df: Any,
    profile: dict[str, Any],
    hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """데이터 특성 기반 전처리 임계값 추천. preprocessor가 0-4 우선순위로 소비."""
    import math

    import numpy as np

    n_rows = max(int(df.shape[0]), 1)
    n_features = int(df.shape[1])

    # available_ram_mb
    try:
        import psutil

        available_ram_mb = psutil.virtual_memory().available // (1024 * 1024)
    except Exception as e:  # noqa: BLE001 — 재지 못하면 2GB 로 본다
        log.warning("memory_not_measured", error=type(e).__name__)
        available_ram_mb = 2048

    # corr_condition_number — numeric 컬럼 기반
    try:
        num_df = df.select_dtypes(include=[np.number])
        if num_df.shape[1] >= 2:
            corr_condition_number = float(np.linalg.cond(num_df.corr().values))
        else:
            corr_condition_number = 1.0
    except Exception as e:  # noqa: BLE001 — 재지 못하면 상관이 없는 것으로 본다
        log.warning("condition_number_not_measured", error=type(e).__name__)
        corr_condition_number = 1.0

    # missing_pct — profile dict 우선, 없으면 직접 계산
    missing_raw = profile.get("missing")
    if missing_raw and isinstance(missing_raw, dict):
        missing_vals = list(missing_raw.values())
    else:
        missing_vals = list(df.isna().mean().values)

    if len(missing_vals) >= 2:
        m_mean = float(np.mean(missing_vals))
        m_std = float(np.std(missing_vals))
        missing_drop_threshold = float(np.clip(m_mean + 2 * m_std, 0.3, 0.9))
    else:
        missing_drop_threshold = 0.3

    return {
        "target_encoding_min_card": max(20, int(math.sqrt(n_rows))),
        "id_col_unique_ratio": round(1 - 1 / math.log(max(n_rows, 3)), 4),
        "missing_drop_threshold": round(missing_drop_threshold, 4),
        "smote_imbalance_entropy_threshold": 0.85,
        "smote_max_synthetic_mem_mb": int(available_ram_mb * 0.30),
        "vif_threshold": 5.0 if corr_condition_number > 30 else 10.0,
        "vif_max_drop_ratio": round(min(0.3, 1 - 1 / math.sqrt(max(n_features, 4))), 4),
        "balance_dod_pass_ratio": 0.9,
        "_computed_with": {
            "n_rows": n_rows,
            "n_features": n_features,
            "available_ram_gb": round(available_ram_mb / 1024, 2),
            "corr_condition_number": round(corr_condition_number, 4),
        },
    }


def profile(df: Any, state: Any) -> dict[str, Any]:
    """class balance, VIF (top 5), correlation cluster, cardinality 등급."""
    extra: dict[str, Any] = {}
    target = state.target_column
    facts = facts_from_diagnosis(df, state)
    extra["id_like_columns"], extra["target_leakage_suspects"] = facts["ids"], facts["leaks"]
    try:
        if facts["task"] == "classification":
            counts = df[target].value_counts()
            if len(counts) > 1:
                extra["class_imbalance_ratio"] = round(float(counts.max() / counts.min()), 3)
        extra["cardinality_levels"] = _grade_cardinality(df, target)
        extra.update(_measure_correlations(df, target))
    except Exception as e:
        log.warning("data_signals_partial", part="correlation", error=str(e)[:200])

    try:
        extra["mutual_info_top"] = _compute_mutual_info_top(df, target, facts["task"])
    except Exception as e:
        log.warning("data_signals_partial", part="mutual_info", error=str(e)[:200])

    extra["preprocessing_thresholds_suggested"] = compute_preprocessing_thresholds_suggested(df, extra)

    # 신호를 하나씩 두지 않고 "이 데이터는 어떤 archetype 인가"로 모아,
    # selector/insight/output_extras 가 데이터에 맞는 결정을 하게 한다.
    try:
        # extra 는 아직 state 에 없으므로 행·열 수와 열의 종류를 함께 준다
        shape = {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
            "numeric_stats": _measure_spread(df),
        }
        extra["archetype"] = classify_archetypes({**shape, **extra}, state)
    except Exception as e:
        log.warning("data_signals_partial", part="archetype", error=str(e)[:200])

    return extra


def _grade_cardinality(df: Any, target: str | None) -> dict[str, str]:
    """열마다 서로 다른 값이 몇 가지인지의 등급."""
    levels: dict[str, str] = {}
    for c in df.columns:
        if c == target:
            continue
        n = int(df[c].nunique(dropna=True))
        levels[c] = "binary" if n <= 2 else "low" if n <= 10 else "medium" if n <= 50 else "high"
    return levels


def _measure_correlations(df: Any, target: str | None) -> dict[str, Any]:
    """수치형 열(앞 10개)끼리의 VIF 와, 서로 강하게 얽힌 열의 묶음."""
    import numpy as np
    from numpy.linalg import LinAlgError, inv

    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target][:10]
    if len(num_cols) < 2:
        return {}
    out: dict[str, Any] = {}
    corr = df[num_cols].fillna(0).corr()
    try:  # VIF 간이 구현: cor(X, X) 역행렬 대각
        if not np.isnan(corr.values).any():
            vif = np.diag(inv(corr.values))
            out["vif_top"] = {col: round(float(v), 2) for col, v in zip(num_cols, vif, strict=False)}
    except LinAlgError:
        log.info("vif_not_measured", columns=len(num_cols))
    # 혼자인 열은 묶음이 아니다
    grouped = [sorted(v) for v in _group_correlated(num_cols, corr.abs()) if len(v) > 1]
    out["correlation_clusters"] = {f"cluster_{i}": g for i, g in enumerate(grouped)}
    return out


def _group_correlated(columns: list[str], corr: Any) -> list[list[str]]:
    """|corr| >= 0.7 로 이어지는 열끼리 묶는다 (Union-Find)."""
    parent = {c: c for c in columns}

    def find_cluster_root(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, ci in enumerate(columns):
        for cj in columns[i + 1 :]:
            if corr.loc[ci, cj] >= 0.7:
                ri, rj = find_cluster_root(ci), find_cluster_root(cj)
                if ri != rj:
                    parent[rj] = ri
    clusters: dict[str, list[str]] = {}
    for c in columns:
        clusters.setdefault(find_cluster_root(c), []).append(c)
    return list(clusters.values())


def _measure_spread(df: Any) -> dict[str, dict[str, float]]:
    """수치형 열의 평균과 표준편차 — 회귀의 이분산을 어림할 때 쓴다."""
    import numpy as np

    num_df = df.select_dtypes(include=[np.number])
    return {
        c: {
            "mean": float(num_df[c].mean()) if num_df[c].notna().any() else 0.0,
            "std": float(num_df[c].std()) if num_df[c].notna().any() else 0.0,
        }
        for c in num_df.columns
    }


def _compute_mutual_info_top(df: Any, target: str | None, task: str | None, top_k: int = 10) -> dict[str, float]:
    """피처 ↔ target mutual information score top K.

    sklearn.feature_selection.mutual_info_classif / mutual_info_regression 활용.
    n_rows > 50000 시 무거우니 50000 행 샘플링 가드.
    """
    import pandas as pd

    if not target or target not in df.columns:
        return {}
    n_rows = int(len(df))
    if n_rows < 30:  # 너무 작으면 MI 신뢰 불가
        return {}

    # 샘플링 가드 — 대용량에선 5만 행 무작위 샘플
    sample_df = df
    if n_rows > 50_000:
        sample_df = df.sample(n=50_000, random_state=42)

    y = sample_df[target]

    # numeric 피처만 (categorical 은 mutual_info 가 자동 처리 가능하나 일관성 위해 단순화)
    feature_cols = [c for c in sample_df.columns if c != target]
    X = sample_df[feature_cols].copy()

    # 결측 처리 — numeric median, object frequency 인코딩
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].fillna(X[c].median() if X[c].notna().any() else 0.0)
        else:
            # frequency encoding (간이) — 결측 빈도 0 으로
            freq = X[c].value_counts(normalize=True, dropna=False)
            X[c] = X[c].map(freq).fillna(0.0)

    X_arr = X.to_numpy(dtype=float)
    y_arr = y.fillna(y.mode().iloc[0] if y.mode().size > 0 else 0).to_numpy()

    try:
        if task == "classification":
            from sklearn.feature_selection import mutual_info_classif

            mi = mutual_info_classif(X_arr, y_arr, random_state=42)
        else:
            from sklearn.feature_selection import mutual_info_regression

            mi = mutual_info_regression(X_arr, y_arr, random_state=42)
    except Exception as e:  # noqa: BLE001
        log.warning("data_signals_partial", part="mutual_info", error=type(e).__name__)
        return {}

    # top_k 정렬
    pairs = sorted(
        zip(feature_cols, mi.tolist(), strict=False),
        key=lambda kv: kv[1],
        reverse=True,
    )[:top_k]
    return {str(c): round(float(v), 4) for c, v in pairs}
