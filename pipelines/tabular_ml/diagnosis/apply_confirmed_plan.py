"""확정된 해석(plan)을 표에 적용한다.

진단이 본 표와 이후 단계가 학습하는 표가 달라지면 판정이 무의미해지므로,
원본을 읽는 곳(``agents.handlers.table_and_chart_io.load_dataframe_from_state``)은 모두 이 함수를 거친다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_number, parse_dates
from pipelines.tabular_ml.diagnosis.row_checks import find_unlabeled_totals
from pipelines.tabular_ml.diagnosis.target_meaning import apply_target_rule


def clean_rows(df: pd.DataFrame, info: dict[str, Any], plan: dict[str, Any]) -> pd.DataFrame:
    """표 아래 설명 줄과, 빼기로 한 합계 행을 뺀다."""
    drop = set(info.get("note_rows") or [])
    if plan.get("drop_totals", True):
        drop |= set(info.get("total_rows") or [])
    out = df.drop(index=[i for i in drop if i in df.index]).reset_index(drop=True) if drop else df
    if plan.get("drop_hidden_totals", True):
        hidden = find_unlabeled_totals(out)
        if hidden:
            out = out.drop(index=hidden).reset_index(drop=True)
    return out


def fill_down(df: pd.DataFrame, plan: dict[str, Any]) -> pd.DataFrame:
    """합친 칸이 풀려 첫 줄에만 남은 값을 아래 줄까지 채운다."""
    columns = [c for c in plan.get("fill_down") or [] if c in df.columns]
    return df.assign(**{c: df[c].ffill() for c in columns}) if columns else df


def clean_values(df: pd.DataFrame, plan: dict[str, Any]) -> pd.DataFrame:
    """무응답 코드를 빈 값으로 바꾼다."""
    codes = {c: v for c, v in (plan.get("missing_codes") or {}).items() if c in df.columns}
    if not codes:
        return df
    out = df.copy()
    for c, values in codes.items():
        out[c] = out[c].where(~out[c].isin(values), np.nan)
    return out


def drop_copies(df: pd.DataFrame, plan: dict[str, Any]) -> pd.DataFrame:
    # 번호와, 이어 붙일 때 적은 시트·파일 이름은 같은 행인지 볼 때 세지 않는다
    ids = [c for c in [*(plan.get("id_columns") or []), plan.get("source_column")] if c in df.columns]
    keep = ~df.drop(columns=ids).duplicated()
    return df[keep].reset_index(drop=True)


def rows_for_diagnosis(df: pd.DataFrame, info: dict[str, Any], plan: dict[str, Any]) -> pd.DataFrame:
    """사람의 답대로 행과 값을 정리한 표. 진단·에이전트의 도구·학습이 모두 이 표를 본다."""
    out = clean_values(fill_down(clean_rows(df, info, plan), plan), plan)
    return drop_copies(out, plan) if plan.get("dedupe") else out


def _as_shown(y: pd.Series) -> pd.Series:
    """진단이 본 모양의 정답 — 참·거짓은 글자로 본다."""
    return y.map({True: "True", False: "False"}) if pd.api.types.is_bool_dtype(y.dtype) else y


def apply_plan(df: pd.DataFrame, info: dict[str, Any], plan: dict[str, Any]) -> pd.DataFrame:
    """원본 표 → 분석용 표."""
    if not plan:
        return df
    out = rows_for_diagnosis(df, info, plan)
    for c, order in (plan.get("date_order") or {}).items():
        if c in out.columns:
            dates, _ = parse_dates(out[c], order)
            if dates is not None:  # 이후 단계는 날짜를 글자로 다룬다 — 헷갈리지 않는 연-월-일로 통일
                out = out.assign(**{c: dates.dt.strftime("%Y-%m-%d").where(dates.notna(), np.nan)})
    target = plan.get("target")
    exclude = [c for c in plan.get("exclude") or [] if c in out.columns and c != target]
    if exclude:
        out = out.drop(columns=exclude)
    if target in out.columns:
        rule = plan.get("target_rule") or {}
        if rule.get("column") == target:
            out = out.assign(**{target: apply_target_rule(_as_shown(out[target]), rule)})
        rare = plan.get("drop_classes") or []  # 예전에 통과한 진단이 남긴 것
        keep = out[target].notna() & ~out[target].astype(str).isin(rare)
        if not keep.all():
            out = out[keep].reset_index(drop=True)
        y = out[target]
        if is_number(y) and not pd.api.types.is_integer_dtype(y.dtype) and len(y) and (y % 1 == 0).all():
            out = out.assign(**{target: y.astype("int64")})  # 빈 칸 때문에 1.0 이 된 정답을 1 로 되돌린다
    return out
