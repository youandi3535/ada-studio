"""agents.data_profile_and_card — 다음 단계가 쓸 자료 요약(data_profile)과 데이터 카드(data_card) 만들기.

에이전트가 아니라 계산 함수 모음이다. 1단계 에이전트(``agents.data_diagnosis_agent``)가 진단을 통과시킬 때 부른다.
"""

from __future__ import annotations

from typing import Any

from ada.core.logger import get_logger
from agents.handlers import get_handler

log = get_logger("data_profile_and_card")


def basic_dataframe_profile(df: Any, *, target_column: str | None) -> dict[str, Any]:
    """표의 기본 요약 — n_rows, n_cols, dtypes, missing, cardinality, memory."""
    import numpy as np
    import pandas as pd

    n_rows = int(len(df))
    n_cols = int(df.shape[1])
    dtypes = {c: str(t) for c, t in df.dtypes.items()}
    missing = {c: float(df[c].isnull().mean()) for c in df.columns}
    cardinality = {c: int(df[c].nunique(dropna=True)) for c in df.columns}
    memory_mb = float(df.memory_usage(deep=True).sum()) / (1024**2)

    numeric_stats: dict[str, dict[str, float]] = {}
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        desc = num_df.describe(percentiles=[0.25, 0.5, 0.75]).to_dict()
        for c, stats in desc.items():
            numeric_stats[c] = {k: float(v) for k, v in stats.items() if v is not None and not pd.isna(v)}

    # date_col: datetime dtype 우선, 없으면 컬럼명 휴리스틱
    _time_kws = ("date", "time", "ts", "timestamp", "일자", "시각", "날짜")
    date_col: str | None = None
    for _c in df.columns:
        if df[_c].dtype.kind == "M":
            date_col = str(_c)
            break
    if date_col is None:
        for _c in df.columns:
            if any(tok in str(_c).lower() for tok in _time_kws):
                date_col = str(_c)
                break

    has_target = bool(target_column and target_column in df.columns)
    target_dtype = str(df[target_column].dtype) if has_target else ""
    class_distribution: dict[Any, float] = {}
    if has_target:
        try:
            is_categorical_like = (
                df[target_column].dtype.name in ("object", "category", "bool") or df[target_column].nunique() <= 50
            )
            if is_categorical_like:
                vc = df[target_column].value_counts(dropna=False, normalize=True)
                class_distribution = {str(k): float(v) for k, v in vc.items()}
        except Exception:
            pass

    sample_rows = df.head(5).fillna("").to_dict(orient="records")
    sample_rows = [
        {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in row.items()} for row in sample_rows
    ]

    return {
        "rows": n_rows,
        "cols": n_cols,
        "columns": list(map(str, df.columns)),
        "dtypes": dtypes,
        "missing": missing,
        "numeric_stats": numeric_stats,
        "cardinality": cardinality,
        "memory_mb": memory_mb,
        "sample_rows": sample_rows,
        "has_target": has_target,
        "target_dtype": target_dtype,
        "class_distribution": class_distribution,
        "date_col": date_col,
    }


def build_profile_and_card(df: Any, state: Any, domain: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """정리된 표 → (data_profile, data_card)."""
    target = state.target_column
    profile = basic_dataframe_profile(df, target_column=target)
    handler = get_handler(state.category, "profile")
    if handler is not None:
        try:
            extra = handler(df, state)
            if isinstance(extra, dict):
                profile.update(extra)
        except Exception as e:  # noqa: BLE001
            log.warning("data_profile_handler_failed", category=state.category, error=str(e))
    if domain.get("column_meanings") or domain.get("domain") or domain.get("dataset_summary"):
        profile["domain_analysis"] = domain
    card: dict[str, Any] | None = None
    try:
        diagnosis = ((state.category_extras or {}).get("tabular") or {}).get("diagnosis") or {}
        pii = {"columns": list(diagnosis.get("pii") or {})}
        card = _build_data_card(df, state, state.category, target, pii, domain, profile)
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
    domain_payload: dict[str, Any] = {
        "inferred_industry": (domain_analysis or {}).get("domain") or None,
        "inferred_use_case": (domain_analysis or {}).get("dataset_summary") or None,
        "glossary": glossary,
        # audience_inference 는 AudienceAdapter 가 보강 — 여기서는 기본값 유지.
    }
    new_state = agent.contribute_to_context(new_state, "domain", domain_payload)
    return new_state


# ============================================================================
# Data Card v1 빌더 + 카테고리 4종 특화 점검
# ----------------------------------------------------------------------------
# 데이터 파악 15 단계의 결과를 11 섹션 dict 로 통합하여 state.data_card 에 저장.
# 다음 단계(EDA·전처리·게이트) 가 이 dict 를 참조한다.
# ============================================================================


def _safe_num(v: Any) -> Any:
    """JSON/msgpack 직렬화 가능한 형태로 정리. numpy.float64 등도 강제 Python 기본 타입으로 변환."""
    try:
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        if isinstance(v, int):
            return int(v)
        if isinstance(v, float):
            # numpy.float64 도 float 의 서브클래스 → 강제 Python float 로
            f = float(v)
            # NaN/Inf 는 msgpack 에서 처리 안 되는 경우 있어 None 으로
            if f != f or f in (float("inf"), float("-inf")):
                return None
            return f
        if isinstance(v, str):
            return v
        return float(v)
    except Exception:
        return None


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
    df: Any,
    state: Any,
    category: str,
    target_column: Any,
    pii_extras: dict[str, Any],
    domain_analysis: dict[str, Any],
    profile: dict[str, Any],
) -> dict[str, Any]:
    """15 단계 점검을 종합한 Data Card v1.

    11 섹션:
      §1 identity  §2 schema  §3 dictionary  §4 granularity  §5 dq_score
      §6 category_target  §7 category_specific  §8 pii_legal
      §9 temporal_drift  §10 reproducibility  §11 next_steps
    """
    import datetime
    import hashlib

    try:
        n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    except Exception:
        n_rows, n_cols = 0, 0
    columns = [str(c) for c in df.columns]
    try:
        dtypes = {c: str(df.dtypes[c]) for c in columns}
    except Exception:
        dtypes = {}
    pii_cols = list((pii_extras or {}).get("columns") or [])

    # §1 identity & provenance
    identity = {
        "file_id": state.file_id,
        "job_id": state.job_id,
        "collected_at": datetime.datetime.utcnow().isoformat() + "Z",
        "row_count": n_rows,
        "col_count": n_cols,
        "source_hint": "user_upload",  # 운영 환경에선 DB/API 식별자 주입 권장
    }
    # §2 schema
    try:
        mem = int(df.memory_usage(deep=True).sum())
    except Exception:
        mem = 0
    schema = {
        "columns": columns,
        "dtypes": dtypes,
        "memory_bytes": mem,
        "index_type": str(type(df.index).__name__),
    }
    # §3 data dictionary (컬럼별 의미·단위·통계 요약)
    column_meanings = (domain_analysis or {}).get("column_meanings") or {}
    dictionary: dict[str, Any] = {}
    for col in columns:
        col_info: dict[str, Any] = {
            "meaning": str(column_meanings.get(col, "")),
            "dtype": dtypes.get(col, ""),
            "is_target": (col == target_column),
            "is_pii": col in pii_cols,
        }
        try:
            s = df[col]
            kind = getattr(s.dtype, "kind", "")
            col_info["missing_pct"] = round(float(s.isna().mean()) * 100, 2)
            col_info["nunique"] = int(s.nunique(dropna=True))
            if kind in "iuf":
                col_info["min"] = _safe_num(s.min()) if s.notna().any() else None
                col_info["max"] = _safe_num(s.max()) if s.notna().any() else None
                col_info["mean"] = _safe_num(s.mean()) if s.notna().any() else None
            elif kind in "Mm":
                col_info["min"] = str(s.min()) if s.notna().any() else None
                col_info["max"] = str(s.max()) if s.notna().any() else None
            else:
                vc = s.value_counts(dropna=True).head(3)
                col_info["top_values"] = {str(k): int(v) for k, v in vc.to_dict().items()}
        except Exception:
            pass
        dictionary[col] = col_info
    # §4 granularity
    try:
        dup_pct = round(float(df.duplicated().mean()) * 100, 2)
    except Exception:
        dup_pct = 0.0
    pk_candidates = []
    for c in columns:
        try:
            if df[c].nunique(dropna=True) == n_rows and df[c].notna().all():
                pk_candidates.append(c)
        except Exception:
            continue
    granularity = {
        "unit_of_analysis": str((domain_analysis or {}).get("dataset_summary", ""))[:200],
        "duplicate_pct": dup_pct,
        "pk_candidates": pk_candidates[:5],
    }
    # §5 DQ Score (6 차원, 모두 0~1)
    try:
        completeness = 1.0 - float(df.isna().mean().mean())
    except Exception:
        completeness = 1.0
    uniqueness = 1.0 - (dup_pct / 100.0)
    # validity: dtype 가 object 가 아니거나(타입 명확), 또는 unique > 1 (모두 같은 값 아님)
    validity_cnt = 0
    for c in columns:
        try:
            if dtypes.get(c, "") != "object" or df[c].nunique(dropna=True) > 1:
                validity_cnt += 1
        except Exception:
            continue
    validity = validity_cnt / max(1, n_cols)
    # consistency: 결측 패턴 상관 평균 (구조적 결측이면 1.0 에 가까움)
    try:
        if n_cols > 1:
            mc = df.isna().corr().abs().fillna(0)
            consistency = float(mc.values.mean())
        else:
            consistency = 1.0
    except Exception:
        consistency = 1.0
    accuracy = 0.8  # 외부 검증 필요 영역 — 보수값
    timeliness = 1.0  # 업로드 직후 = 최신으로 간주
    overall = round((completeness + uniqueness + validity + consistency + accuracy + timeliness) / 6.0, 3)
    dq_score = {
        "completeness": round(completeness, 3),
        "uniqueness": round(uniqueness, 3),
        "validity": round(validity, 3),
        "consistency": round(consistency, 3),
        "accuracy": accuracy,
        "timeliness": timeliness,
        "overall": overall,
    }
    # §6 category & target
    category_target = {
        "category": category,
        "target_column": target_column,
        "reason": str((domain_analysis or {}).get("target_insight", "")),
    }
    # §7 category-specific
    category_specific = _category_specific_checks(df, category, target_column, n_rows, columns, dtypes)
    # §8 pii_legal
    pii_legal = {
        "pii_columns": pii_cols,
        "masked": bool(pii_cols),
        "license_status": "unknown",
        "consent_status": "unknown",
    }
    # §9 temporal_drift
    time_cols = []
    for c in columns:
        try:
            if df[c].dtype.kind == "M":
                time_cols.append(c)
            elif any(tok in c.lower() for tok in ("date", "time", "ts", "일자", "시각")):
                time_cols.append(c)
        except Exception:
            continue
    temporal_drift = {
        "has_time_column": bool(time_cols),
        "time_columns": time_cols[:5],
        "drift_risk_note": (
            "운영 배포 시 train/test 시점 분리 필요" if time_cols else "시간 인덱스 없음 — 임의 split 가능"
        ),
    }
    # §10 reproducibility
    try:
        sample_str = str(df.head(20).to_dict()).encode("utf-8", errors="replace")
        data_hash = hashlib.sha256(sample_str).hexdigest()[:16]
    except Exception:
        data_hash = ""
    reproducibility = {
        "data_hash_sample": data_hash,
        "seed": 42,
        "schema_version": "data_card_v1",
    }
    # §11 next_steps (EDA·전처리·모델로 넘기는 권고)
    next_steps: list[str] = []
    if dq_score["overall"] < 0.7:
        next_steps.append("DQ Score 낮음 → 전처리 단계에서 결측·중복 우선 처리")
    if not target_column:
        next_steps.append("타깃 컬럼 미식별 → EDA 단계에서 후보 추가 검토")
    if time_cols:
        next_steps.append("시간 컬럼 발견 → 날짜 파생 변수(연·월·요일) 검토")
    if pii_cols:
        next_steps.append("PII 컬럼 마스킹 적용 — 결과물 외부 공유 시 추가 검토")
    if dup_pct > 5:
        next_steps.append(f"중복 행 {dup_pct}% 발견 → 전처리에서 dedup 필요")
    if not next_steps:
        next_steps.append("EDA 단계로 진행 가능 — 특이사항 없음")

    _card = {
        "identity": identity,
        "schema": schema,
        "dictionary": dictionary,
        "granularity": granularity,
        "dq_score": dq_score,
        "category_target": category_target,
        "category_specific": category_specific,
        "pii_legal": pii_legal,
        "temporal_drift": temporal_drift,
        "reproducibility": reproducibility,
        "next_steps": next_steps,
    }
    # msgpack/JSON 직렬화 안전화 — 재귀로 numpy/pandas 타입을 Python 기본 타입으로 강제 변환.
    # Celery 가 state.data_card 를 직렬화할 때 'Type is not msgpack serializable: numpy.float64'
    # 같은 오류를 방지한다.
    return sanitize_for_serialization(_card)


def _category_specific_checks(
    df: Any,
    category: str,
    target_column: Any,
    n_rows: int,
    columns: list[str],
    dtypes: dict[str, str],
) -> dict[str, Any]:
    """tabular_ml 사전 점검 (EDA 전): 클래스 균형, 타깃 누수 후보, 다중공선성 신호, 카디널리티 분포."""
    checks: dict[str, Any] = {"category": category}
    try:
        if category == "tabular_ml":
            if target_column and target_column in df.columns:
                vc = df[target_column].value_counts(dropna=True)
                n = int(vc.sum())
                if len(vc) <= 20 and n > 0:
                    checks["task_type"] = "classification"
                    checks["class_balance"] = {str(k): round(float(v / n), 3) for k, v in vc.items()}
                    minor = float(vc.min())
                    major = float(vc.max())
                    checks["imbalance_ratio"] = round(major / max(1.0, minor), 2)
                    checks["baseline_accuracy"] = round(major / n, 3)
                else:
                    checks["task_type"] = "regression"
                    s = df[target_column].dropna()
                    if len(s) > 0:
                        checks["target_stats"] = {
                            "mean": _safe_num(s.mean()),
                            "std": _safe_num(s.std()) if len(s) > 1 else 0.0,
                            "skew": _safe_num(s.skew()) if len(s) > 2 else 0.0,
                        }
            # 고카디널리티 범주 (>50)
            checks["high_cardinality_cols"] = [
                c for c in columns if dtypes.get(c, "") in ("object", "category") and df[c].nunique(dropna=True) > 50
            ][:10]
            if n_rows < 1000:
                checks["dataset_size_note"] = "표본 부족 — ML 신뢰도 낮음"
            elif n_rows > 1_000_000:
                checks["dataset_size_note"] = "대용량 — 샘플링·DL 고려"
            else:
                checks["dataset_size_note"] = "ML 적정 규모"
            # 타깃 누수 1차 의심: 컬럼명에 leak/leaked/post/after/result 등
            leak_kw = ("leak", "post", "after", "result", "future")
            checks["leakage_candidates"] = [
                c for c in columns if c != target_column and any(k in c.lower() for k in leak_kw)
            ][:5]
    except Exception:
        pass
    return checks
