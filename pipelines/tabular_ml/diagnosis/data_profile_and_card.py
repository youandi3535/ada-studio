"""data_profile_and_card — 다음 단계가 쓸 자료 요약(data_profile)과 데이터 카드(data_card) 만들기.

에이전트가 아니라 계산 함수 모음이다. 1단계 에이전트(``agents.data_diagnosis``)가 진단을 통과시킬 때 부른다.
"""

from __future__ import annotations

from typing import Any

from ada.core.logger import get_logger
from pipelines.tabular_ml.diagnosis import measure_data_signals
from pipelines.tabular_ml.diagnosis.column_rename import convert_to_new_name
from pipelines.tabular_ml.diagnosis.facts_from_diagnosis import Facts, facts_from_diagnosis

log = get_logger("data_profile_and_card")


def basic_dataframe_profile(df: Any, target: str | None, facts: Facts) -> dict[str, Any]:
    """표의 기본 요약 — 크기, 자료형, 빈 값, 값 종류 수, 숫자 통계, 정답의 종류별 비율."""
    import numpy as np
    import pandas as pd

    numeric_stats: dict[str, dict[str, float]] = {}
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        for c, stats in num_df.describe(percentiles=[0.25, 0.5, 0.75]).to_dict().items():
            numeric_stats[c] = {k: float(v) for k, v in stats.items() if v is not None and not pd.isna(v)}

    class_distribution: dict[str, float] = {}
    if target and facts["task"] == "classification":
        class_distribution = {str(k): float(v) for k, v in df[target].value_counts(normalize=True).items()}

    rows = df.head(5).astype(object).where(df.head(5).notna(), "").to_dict(orient="records")
    return {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(map(str, df.columns)),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": {c: float(df[c].isnull().mean()) for c in df.columns},
        "numeric_stats": numeric_stats,
        "cardinality": {c: int(df[c].nunique(dropna=True)) for c in df.columns},
        "sample_rows": [
            {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in row.items()} for row in rows
        ],
        "target_dtype": str(df[target].dtype) if target else "",
        "class_distribution": class_distribution,
        "date_col": next(iter(facts["times"]), None),
    }


def build_profile_and_card(df: Any, state: Any, domain: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """정리된 표 → (data_profile, data_card)."""
    target = state.target_column if state.target_column in df.columns else None
    facts = facts_from_diagnosis(df, state)
    profile = basic_dataframe_profile(df, target, facts)
    try:
        profile.update(measure_data_signals.profile(df, state))
    except Exception as e:  # noqa: BLE001
        log.warning("data_signals_failed", category=state.category, error=str(e))
    if domain.get("column_meanings") or domain.get("domain") or domain.get("dataset_summary"):
        profile["domain_analysis"] = domain
    card: dict[str, Any] | None = None
    try:
        diagnosis = ((state.category_extras or {}).get("tabular") or {}).get("diagnosis") or {}
        pii = [
            convert_to_new_name(diagnosis.get("plan"), c) for c in diagnosis.get("pii") or {}
        ]  # 표의 열 이름은 바뀌어 있다
        card = _build_data_card(df, state, pii, domain, facts)
    except Exception as e:  # noqa: BLE001
        log.warning("data_card_build_failed", error=str(e))
    return profile, card


def contribute_dataset_and_domain(
    agent: Any,
    state: Any,
    df: Any,
    data_card: dict[str, Any] | None,
    profile: dict[str, Any],
    domain_analysis: dict[str, Any],
    masker: Any,
) -> Any:
    """ReportContext ① dataset + ② domain 적립.

    data_card 가 있으면 정규화된 형태에서 추출, 없으면 profile 에서 추출.
    카테고리 4종 모두 동일 스키마 — outputs.context.schema.DatasetProfile.
    """
    # 컬럼·dtype·shape — data_card.schema 우선
    schema_card = (data_card or {}).get("schema") or {}
    dtypes = dict(schema_card.get("dtypes") or profile.get("dtypes") or {})
    try:
        n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    except Exception:
        identity = (data_card or {}).get("identity") or {}
        n_rows = int(identity.get("row_count", 0))
        n_cols = int(identity.get("col_count", 0))

    # 통계 — data_card.dictionary 에서 추출
    dictionary = (data_card or {}).get("dictionary") or {}
    missing_rate: dict[str, float] = {}
    cardinality: dict[str, int] = {}
    numeric_stats: dict[str, dict[str, float]] = {}
    for col, info in dictionary.items():
        if not isinstance(info, dict):
            continue
        mp = info.get("missing_pct")
        if isinstance(mp, (int, float)):
            missing_rate[col] = round(float(mp) / 100.0, 4)
        nu = info.get("nunique")
        if isinstance(nu, int):
            cardinality[col] = nu
        # 숫자형 통계 — min/max/mean 만 있을 때
        if {"min", "max", "mean"} & set(info.keys()):
            numeric_stats[col] = {
                "min": float(info["min"]) if isinstance(info.get("min"), (int, float)) else 0.0,
                "max": float(info["max"]) if isinstance(info.get("max"), (int, float)) else 0.0,
                "mean": float(info["mean"]) if isinstance(info.get("mean"), (int, float)) else 0.0,
            }

    # 샘플 헤드 (PII 마스킹본 우선)
    sample_head: list[dict[str, Any]] = []
    try:
        sample_head = masker.rows(df.head(5).astype(object).fillna("").astype(str).to_dict(orient="records"))
    except Exception:
        pass

    # 시간 컬럼 — data_card.temporal_drift 활용
    temporal = (data_card or {}).get("temporal_drift") or {}
    time_cols = list(temporal.get("time_columns") or [])
    detected_time_col = time_cols[0] if time_cols else None

    # PK 후보 = ID 컬럼 후보
    granularity = (data_card or {}).get("granularity") or {}
    detected_id_cols = list(granularity.get("pk_candidates") or [])

    file_meta: dict[str, Any] = {
        "size_mb": round(int(schema_card.get("memory_bytes") or 0) / (1024 * 1024), 3),
        "encoding": "utf-8",
        "source": (data_card or {}).get("identity", {}).get("source_hint", "user_upload"),
    }

    dataset_payload: dict[str, Any] = {
        "dataset_name": getattr(state, "file_id", "") or "",
        "dataset_hash": str((data_card or {}).get("reproducibility", {}).get("data_hash_sample", "")),
        "shape": {"rows": n_rows, "cols": n_cols},
        "dtypes": dtypes,
        "missing_rate": missing_rate,
        "cardinality": cardinality,
        "sample_head": sample_head[:5],
        "numeric_stats": numeric_stats,
        "categorical_top": {},  # data_card 에 없음 — categorical_top 은 EDA 단계 보강
        "detected_target": getattr(state, "target_column", None),
        "detected_time_col": detected_time_col,
        "detected_id_cols": detected_id_cols[:5],
        "file_meta": file_meta,
    }
    new_state = agent.contribute_to_context(state, "dataset", dataset_payload)

    # ② domain — 가능한 정보만 (web 인용은 DomainEnricher 가 나중에 보강)
    column_meanings = (domain_analysis or {}).get("column_meanings") or {}
    glossary = {k: str(v) for k, v in column_meanings.items() if isinstance(v, str)}
    sure = bool(
        (domain_analysis or {}).get("domain_confirmed")
    )  # 사람이 확인하지 않은 분야는 보고서 문장에 쓰지 않는다
    domain_payload: dict[str, Any] = {
        "inferred_industry": ((domain_analysis or {}).get("domain") or None) if sure else None,
        "inferred_use_case": ((domain_analysis or {}).get("dataset_summary") or None) if sure else None,
        "glossary": glossary,
        # audience_inference 는 AudienceAdapter 가 보강 — 여기서는 기본값 유지.
    }
    new_state = agent.contribute_to_context(new_state, "domain", domain_payload)
    return new_state


def sanitize_for_serialization(obj: Any) -> Any:
    """data_card 전체를 재귀 순회하며 numpy/pandas 타입을 Python 기본 타입으로 변환.

    msgpack 이 인식하지 못하는 numpy.int64/float64/bool_, numpy.ndarray, pandas.Timestamp 등을 정리.
    Celery 의 result_serializer='json' 환경에서도 안전.
    """
    try:
        import numpy as _np
        import pandas as _pd
    except Exception:
        _np = None  # type: ignore
        _pd = None  # type: ignore
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, int) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, float):
        f = float(obj)
        return None if (f != f or f in (float("inf"), float("-inf"))) else f
    # numpy 스칼라
    if _np is not None and isinstance(obj, _np.integer):
        return int(obj)
    if _np is not None and isinstance(obj, _np.floating):
        f = float(obj)
        return None if (f != f or f in (float("inf"), float("-inf"))) else f
    if _np is not None and isinstance(obj, _np.bool_):
        return bool(obj)
    if _np is not None and isinstance(obj, _np.ndarray):
        return [sanitize_for_serialization(x) for x in obj.tolist()]
    # pandas 타입
    if _pd is not None and isinstance(obj, _pd.Timestamp):
        return obj.isoformat()
    if _pd is not None and isinstance(obj, (_pd.Series, _pd.Index)):
        return [sanitize_for_serialization(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_serialization(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_serialization(x) for x in obj]
    # 마지막 폴백 — 알 수 없는 객체는 문자열로
    try:
        return str(obj)
    except Exception:
        return None


def _build_data_card(
    df: Any, state: Any, pii_columns: list[str], domain: dict[str, Any], facts: Facts
) -> dict[str, Any]:
    """다음 단계와 보고서가 읽는 데이터 카드. 판정은 1단계 진단에서 옮겨 적고, 여기서는 열마다의 통계만 잰다."""
    import hashlib

    columns = [str(c) for c in df.columns]
    meanings = domain.get("column_meanings") or {}
    dictionary: dict[str, Any] = {}
    for col in columns:
        s = df[col]
        info: dict[str, Any] = {
            "meaning": str(meanings.get(col, "")),
            "dtype": str(s.dtype),
            "is_target": col == state.target_column,
            "is_pii": col in pii_columns,
            "missing_pct": round(float(s.isna().mean()) * 100, 2),
            "nunique": int(s.nunique()),
        }
        if s.notna().any() and s.dtype.kind in "iuf":
            info.update(min=float(s.min()), max=float(s.max()), mean=float(s.mean()))
        elif s.dtype.kind not in "iuf":
            info["top_values"] = {str(k): int(v) for k, v in s.value_counts().head(3).items()}
        dictionary[col] = info
    head = str(df.head(20).to_dict()).encode("utf-8", errors="replace")
    return sanitize_for_serialization(
        {
            "identity": {
                "file_id": state.file_id,
                "job_id": state.job_id,
                "row_count": int(df.shape[0]),
                "col_count": int(df.shape[1]),
                "source_hint": "user_upload",
            },
            "schema": {
                "columns": columns,
                "dtypes": {c: dictionary[c]["dtype"] for c in columns},
                "memory_bytes": int(df.memory_usage(deep=True).sum()),
            },
            "dictionary": dictionary,
            "granularity": {"pk_candidates": facts["ids"][:5]},
            "category_target": {
                "category": state.category,
                "target_column": state.target_column,
                "reason": str(domain.get("target_insight", "")),
            },
            "temporal_drift": {"time_columns": facts["times"][:5]},
            "reproducibility": {"data_hash_sample": hashlib.sha256(head).hexdigest()[:16]},
        }
    )
