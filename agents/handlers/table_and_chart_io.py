"""agents.handlers.table_and_chart_io — 분석할 표 읽기와 차트 그림 저장.

- load_dataframe_from_state(state): 전처리본이 있으면 그것을, 없으면 원본을 읽는다
- save_chart(fig, kind, job_id): matplotlib 그림을 파일 저장소에 저장한다
"""

from __future__ import annotations

import os
import tempfile
from typing import Any


def load_dataframe_from_state(state: Any, *, prefer_processed: bool = True, for_learning: bool = True) -> Any:
    """state.preprocessed_data_id 우선 로드 → uploads/ fallback.

    단절 해소: preprocessor.apply() 가 processed/{job}.parquet 으로 저장한
    전처리 결과 (모든 파생 피처 포함) 를
    training_executor·output_extras 가 우선 로드. 미존재 시 원본 uploads/ fallback.

    Parameters
    ----------
    state : PipelineState
    prefer_processed : bool
        True (기본) — preprocessed_data_id 우선. False — 항상 원본 로드 (measure_data_signals/eda 단계용).
    for_learning : bool
        True (기본) — 사람이 빼기로 한 열과 두 값으로 맞히기로 한 것을 반영한다. False — EDA 처럼 모든 열을 그대로 본다.

    Returns:
    -------
    pd.DataFrame
    """
    from tools.file_store import get_store, load_raw_table

    client = get_store()

    # 1순위: preprocessed_data_id
    if prefer_processed:
        pid = getattr(state, "preprocessed_data_id", None)
        if isinstance(pid, str) and pid:
            try:
                fmt = pid.rsplit(".", 1)[-1].lower() if "." in pid else "parquet"
                return client.load_dataframe(pid, fmt=fmt)
            except Exception as exc:  # noqa: BLE001
                # graceful fallback — 로드 실패 시 원본으로
                try:
                    import logging as _log

                    _log.getLogger(__name__).warning(
                        "preprocessed_load_failed_fallback_uploads",
                        extra={"preprocessed_data_id": pid, "error": str(exc)},
                    )
                except Exception:
                    pass

    # 2순위: 원본 uploads/ — 1단계 진단에서 확정한 해석을 적용한다(모든 단계가 같은 표를 본다)
    diagnosis = ((getattr(state, "category_extras", None) or {}).get("tabular") or {}).get("diagnosis") or {}
    plan = diagnosis.get("plan") or {}
    df, info = load_raw_table(state, plan.get("sheet"))
    if not plan:
        return df
    from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan, make_learning_table

    table = apply_plan(df, info, plan)
    return make_learning_table(table, plan) if for_learning else table


def save_chart(fig: Any, *, kind: str, job_id: str) -> str:
    """matplotlib Figure → 파일 저장소 저장 → 상대 키 반환.

    kind 에는 피처 이름이 들어갈 수 있어(예: shap_dependence_<피처>) 경로에 쓸 수 없는
    글자를 ``_`` 로 바꾸고 조각 길이를 제한한다.
    """
    import re

    import matplotlib.pyplot as plt

    from tools.file_store import get_store

    parts = [re.sub(r"[^0-9A-Za-z가-힣_.-]", "_", p)[:80].strip(".") or "_" for p in kind.split("/")]
    fd, tmp_png = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        fig.savefig(tmp_png, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return get_store().save_artifact(tmp_png, "eda/" + "/".join(parts), job_id)
    finally:
        os.unlink(tmp_png)
