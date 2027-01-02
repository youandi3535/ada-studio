"""measure_data_signals — 자료의 신호 재기 (불균형·상관·범주 개수·타깃 관련도).

1단계에서만 부른다. 결과는 data_profile 에 담겨 모델 추천·전처리·해석 단계가 읽는다.
분류/회귀·번호 열·정답이 새는 열은 여기서 판정하지 않고 1단계가 확정한 것을 옮겨 적는다.
"""

from __future__ import annotations

from typing import Any

from ada.core.logger import get_logger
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
    except Exception:
        available_ram_mb = 2048

    # corr_condition_number — numeric 컬럼 기반
    try:
        num_df = df.select_dtypes(include=[np.number])
        if num_df.shape[1] >= 2:
            corr_condition_number = float(np.linalg.cond(num_df.corr().values))
        else:
            corr_condition_number = 1.0
    except Exception:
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
    import numpy as np  # noqa: WPS433

    extra: dict[str, Any] = {}
    target = state.target_column
    facts = facts_from_diagnosis(df, state)
    extra["id_like_columns"], extra["target_leakage_suspects"] = facts["ids"], facts["leaks"]
    try:
        if facts["task"] == "classification":
            counts = df[target].value_counts()
            if len(counts) > 1:
                extra["class_imbalance_ratio"] = round(float(counts.max() / counts.min()), 3)

        # 카디널리티 등급
        card_levels: dict[str, str] = {}
        for c in df.columns:
            if c == target:
                continue
            n = int(df[c].nunique(dropna=True))
            if n <= 2:
                card_levels[c] = "binary"
            elif n <= 10:
                card_levels[c] = "low"
            elif n <= 50:
                card_levels[c] = "medium"
            else:
                card_levels[c] = "high"
        extra["cardinality_levels"] = card_levels

        # VIF (수치형 top 10)  — 간이 구현: cor(X, X) 역행렬 대각
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target][:10]
        if len(num_cols) >= 2:
            from numpy.linalg import LinAlgError, inv

            try:
                corr_values = df[num_cols].fillna(0).corr().values
                if not np.isnan(corr_values).any():
                    vif = np.diag(inv(corr_values))
                    extra["vif_top"] = {col: round(float(v), 2) for col, v in zip(num_cols, vif, strict=False)}
            except LinAlgError:
                pass

        # 상관 클러스터 — |corr| >= 0.7 인 수치형 컬럼을 연결 컴포넌트로 묶기
        if len(num_cols) >= 2:
            corr_mat = df[num_cols].fillna(0).corr().abs()
            # Union-Find 로 연결 컴포넌트 구성
            parent = {c: c for c in num_cols}

            def find_cluster_root(x: str) -> str:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i, ci in enumerate(num_cols):
                for cj in num_cols[i + 1 :]:
                    if corr_mat.loc[ci, cj] >= 0.7:
                        ri, rj = find_cluster_root(ci), find_cluster_root(cj)
                        if ri != rj:
                            parent[rj] = ri

            clusters: dict[str, list[str]] = {}
            for c in num_cols:
                root = find_cluster_root(c)
                clusters.setdefault(root, []).append(c)

            # 단독 컬럼(클러스터 크기 1)은 제외하고 인덱스 재부여
            grouped = [sorted(v) for v in clusters.values() if len(v) > 1]
            extra["correlation_clusters"] = {f"cluster_{i}": g for i, g in enumerate(grouped)}

    except Exception as e:
        log.warning("data_signals_partial", part="correlation", error=str(e)[:200])

    try:
        extra["mutual_info_top"] = _compute_mutual_info_top(df, target, facts["task"])
    except Exception as e:
        log.warning("data_signals_partial", part="mutual_info", error=str(e)[:200])

    extra["preprocessing_thresholds_suggested"] = compute_preprocessing_thresholds_suggested(df, extra)

    # ── archetype 분류 ──────────────────────────────────────────────────────
    # 신호를 individual 키로만 두지 않고, "이 데이터는 어떤 archetype 인가"를
    # 1 개(+우선순위 후보들)로 종합 판단해 selector/insight/output_extras 가
    # 데이터 맞춤 결정을 할 수 있게 함.
    try:
        # data_profile 폴백 — profile 이 아직 state 에 반영 안 됐을 수 있어
        # df.shape 기반 rows/cols 를 안전하게 주입.
        merged_profile = dict(extra)
        merged_profile.setdefault("rows", int(df.shape[0]))
        merged_profile.setdefault("cols", int(df.shape[1]))
        # dtypes 주입 — classify_archetypes 가 numeric 필터에 사용
        merged_profile.setdefault("dtypes", {c: str(df[c].dtype) for c in df.columns})
        # numeric 통계도 archetype 의 회귀 heteroscedasticity 추정에 필요
        try:
            num_df = df.select_dtypes(include=[np.number])
            merged_profile.setdefault(
                "numeric_stats",
                {
                    c: {
                        "mean": float(num_df[c].mean()) if num_df[c].notna().any() else 0.0,
                        "std": float(num_df[c].std()) if num_df[c].notna().any() else 0.0,
                    }
                    for c in num_df.columns
                },
            )
        except Exception:
            pass

        from pipelines.tabular_ml.diagnosis.classify_data_archetype import classify_archetypes

        extra["archetype"] = classify_archetypes(merged_profile, state)
    except Exception as e:
        log.warning("data_signals_partial", part="archetype", error=str(e)[:200])

    return extra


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
    except Exception:
        return {}

    # top_k 정렬
    pairs = sorted(
        zip(feature_cols, mi.tolist(), strict=False),
        key=lambda kv: kv[1],
        reverse=True,
    )[:top_k]
    return {str(c): round(float(v), 4) for c, v in pairs}
