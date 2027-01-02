"""확정된 해석(plan)을 표에 적용한다.

진단이 본 표와 이후 단계가 학습하는 표가 달라지면 판정이 무의미해지므로,
원본을 읽는 곳(``agents.handlers.table_and_chart_io.load_dataframe_from_state``)은 모두 이 함수를 거친다.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number, parse_dates
from pipelines.tabular_ml.diagnosis.copy_checks import find_copies
from pipelines.tabular_ml.diagnosis.diagnosis_format import Plan
from pipelines.tabular_ml.diagnosis.row_checks import find_summary_rows
from pipelines.tabular_ml.diagnosis.target_meaning import apply_target_rule, format_as_text
from pipelines.tabular_ml.diagnosis.value_shape_checks import find_shifted_rows, find_test_rows

_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}\Z")


def clean_rows(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """표 아래 설명 줄과, 빼기로 한 합계 행·칸이 밀린 행을 뺀다. 모두 읽은 그대로의 표에서 센 번호다."""
    drop = set(info.get("note_rows") or [])
    if plan.get("drop_shifted_rows") and (shifted := read_shifted_rows(df, info)):
        drop |= set(df.index[shifted["rows"]])
    if plan.get("drop_totals", True):
        drop |= set(info.get("total_rows") or [])
    out = df.drop(index=[i for i in drop if i in df.index]).reset_index(drop=True) if drop else df
    if plan.get("drop_hidden_totals", True):
        hidden = find_summary_rows(out)
        if hidden:
            out = out.drop(index=hidden).reset_index(drop=True)
    return out


def drop_test_rows(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """사람이 시험 삼아 넣은 행이라고 한 것을 뺀다. 합계 행처럼 표에서 다시 찾아, 언제 적용해도 같은 행이 빠진다."""
    found = find_test_rows(df) if plan.get("drop_test_rows") else None
    return drop_rows(df, found["rows"]) if found else df


def drop_reversals(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """사람이 취소·반품을 적은 행이라고 한 것(그 열이 음수인 행)을 뺀다."""
    columns = [c for c in plan.get("drop_reversals") or [] if c in df.columns and is_number(df[c])]
    return drop_rows(df, np.flatnonzero((df[columns] < 0).any(axis=1))) if columns else df


def read_shifted_rows(df: pd.DataFrame, info: dict[str, Any]) -> dict[str, Any] | None:
    """칸이 밀린 행. df 는 읽은 그대로의 표다 — 읽으며 빈칸으로 바꾼 글자는 읽은 기록에서 찾는다."""
    found = find_shifted_rows(df, info.get("blanked_text"))
    if not found:
        return None
    other = {*(info.get("note_rows") or []), *(info.get("total_rows") or [])}  # 설명 줄과 합계 행은 따로 다룬다
    rows = [int(i) for i in found["rows"] if df.index[i] not in other]
    return {**found, "rows": rows} if rows else None


def fill_down(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """합친 칸이 풀려 첫 줄에만 남은 값을 아래 줄까지 채운다."""
    columns = [c for c in plan.get("fill_down") or [] if c in df.columns]
    return df.assign(**{c: df[c].ffill() for c in columns}) if columns else df


def read_points(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """소수로 읽은 1.234 를 1234 로 되돌린다. 점 없이 적은 574 는 그대로다. 소수점으로 쓴 쉼표도 여기서 읽는다."""
    out = {}
    for c, dots in (plan.get("point_thousands") or {}).items():
        if c in df.columns and is_number(df[c]):
            whole = (df[c] % 1 == 0) if dots == "some" else pd.Series(False, index=df.index)
            out[c] = df[c].where(whole, (df[c] * 1000).round())
    for c in plan.get("comma_decimals") or []:
        if c in df.columns and not is_number(df[c]):
            out[c] = pd.to_numeric(df[c].astype("string").str.replace(",", "."), errors="coerce").astype(float)
    return df.assign(**out) if out else df


_GROUP_COMMA = r",(?=\d{3}(?:\D|$))"  # 천 단위 쉼표만. 216,1 의 쉼표를 지우면 열 배가 된다


def read_numbers(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """글자가 몇 건 섞여 글자로 읽은 열을 숫자로 바꾼다. 숫자로 읽을 수 없는 칸은 빈 값."""
    out = {
        c: pd.to_numeric(df[c].astype(str).str.replace(_GROUP_COMMA, "", regex=True), errors="coerce")
        for c in plan.get("as_number") or [] if c in df.columns and not is_number(df[c])
    }  # fmt: skip
    return df.assign(**out) if out else df


def clean_values(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """값을 정리한다 — 무응답 표시 → 무한대 → 섞인 단위 → 있을 수 없는 값. 이 순서라야 표시에 배율을 곱하지 않는다."""
    out: dict[str, pd.Series] = {}
    for c, codes in (plan.get("missing_codes") or {}).items():
        if c in df.columns:
            out[c] = df[c].mask(_is_code(df[c], codes, (plan.get("date_order") or {}).get(c)))
    for c in df.columns:
        if df[c].dtype.kind == "f" and np.isinf(df[c].to_numpy()).any():
            out[c] = out.get(c, df[c]).replace([np.inf, -np.inf], np.nan)
    for c, unit in (plan.get("unit_scale") or {}).items():
        if c in df.columns:
            s = out.get(c, df[c]).astype(float)
            other = s > unit["at"] if unit["side"] == "above" else (s < unit["at"]) & (s > 0)
            unknown = (
                (plan.get("target_unknown") or {}) if c == (plan.get("target_unknown") or {}).get("column") else {}
            )
            other &= ~_is_code(s, unknown.get("codes") or [], None)
            out[c] = s.mask(other, s * unit["times"] + unit["plus"])
    for c, (low, high) in (plan.get("valid_range") or {}).items():
        if c in df.columns:
            s = out.get(c, df[c])
            out[c] = s.mask((s < (-np.inf if low is None else low)) | (s > (np.inf if high is None else high)))
    out.update(_blank_odd_dates(df.assign(**out) if out else df, plan))
    return df.assign(**out) if out else df


def _blank_odd_dates(df: pd.DataFrame, plan: Plan) -> dict[str, pd.Series]:
    """사람이 잘못 적었다고 한 날짜(앞날, 시작보다 빠른 끝)를 빈 값으로 둔다."""
    odd, order = plan.get("odd_dates") or {}, plan.get("date_order") or {}
    future = [c for c in odd.get("future") or [] if c in df.columns]
    pairs = [p for p in odd.get("reversed") or [] if set(p) <= set(df.columns)]
    dates = {  # 엑셀의 날짜 칸은 이미 날짜다
        c: df[c] if is_date(df[c]) else parse_dates(df[c], order.get(c))[0]
        for c in dict.fromkeys([*future, *(c for p in pairs for c in p)])
    }
    out: dict[str, pd.Series] = {}
    for c in future:
        if dates[c] is not None:
            out[c] = df[c].mask(dates[c].dt.normalize() > pd.Timestamp(plan["today"]))
    for first, then in pairs:
        if dates[first] is not None and dates[then] is not None:
            wrong = dates[first] > dates[then]
            for c in (first, then):  # 어느 쪽이 틀렸는지는 알 수 없다
                out[c] = out.get(c, df[c]).mask(wrong)
    return out


def _is_code(s: pd.Series, codes: list[Any], date_order: str | None) -> pd.Series:
    """무응답 표시인 칸. 날짜는 어떻게 적었든(1900/01/01, 19000101) 같은 날이면 같은 것으로 본다."""
    if any(isinstance(v, str) and _ISO_DAY.match(v) for v in codes):
        dates = s if is_date(s) else parse_dates(s, date_order)[0]
        if dates is not None:
            return dates.dt.strftime("%Y-%m-%d").isin(codes) | (dates.isna() & s.astype(str).isin(codes))
    if is_number(s):  # 숫자로 적은 날짜(20241301)의 표시는 글자로 적혀 있다
        return s.isin(pd.to_numeric(pd.Series(codes, dtype=object), errors="coerce").dropna())
    return s.astype(str).isin([str(v) for v in codes])


def find_unknown_target(df: pd.DataFrame, plan: Plan, target: str | None) -> pd.Series | None:
    """정답 열에서 '모르는 값'이라고 정한 칸(무응답 표시·있을 수 없는 값). 원래 빈칸과는 뜻이 다를 수 있어 따로 둔다."""
    unknown = plan.get("target_unknown") or {}
    if not target or unknown.get("column") != target or target not in df.columns:
        return None
    s = df[target]
    out = s.notna() & _is_code(s, unknown.get("codes") or [], (plan.get("date_order") or {}).get(target))
    low, high = unknown.get("range") or (None, None)
    if is_number(s):
        out |= (s < (-np.inf if low is None else low)) | (s > (np.inf if high is None else high))
    return out


def drop_copies(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """복사된 행은 하나만 남긴다."""
    if not plan.get("dedupe"):
        return df
    if "copy_ignore" in plan:
        copies = find_copies(df, plan["copy_ignore"])
        return drop_rows(df, copies["rows"]) if copies else df
    # 예전에 저장한 계획 — 번호와, 이어 붙일 때 적은 시트·파일 이름만 빼고 견준다
    ids = [c for c in [*(plan.get("id_columns") or []), plan.get("source_column")] if c in df.columns]
    return df[~df.drop(columns=ids).duplicated()].reset_index(drop=True)


def drop_rows(df: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """rows 번째 행들을 뺀 표."""
    return df.drop(index=df.index[rows]).reset_index(drop=True)


RowStep = Callable[[pd.DataFrame, dict[str, Any], Plan], pd.DataFrame]
# 표를 정리하는 순서는 여기 하나뿐이다. 진단도 이 순서대로 한 걸음씩 묻고 적용한다
ROW_STEPS: tuple[RowStep, ...] = (
    clean_rows, drop_test_rows, drop_reversals, fill_down, read_points, read_numbers, clean_values, drop_copies,
)  # fmt: skip


def prepare_rows(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """사람의 답대로 행과 값을 정리한 표. 진단·에이전트의 도구·학습이 모두 이 표를 본다."""
    for step in ROW_STEPS:
        df = step(df, info, plan)
    return df


def _convert_as_shown(y: pd.Series) -> pd.Series:
    """진단이 본 모양의 정답 — 참·거짓은 글자로 본다."""
    return y.map({True: "True", False: "False"}) if pd.api.types.is_bool_dtype(y.dtype) else y


def apply_plan(df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> pd.DataFrame:
    """원본 표 → 분석용 표."""
    if not plan:
        return df
    out = prepare_rows(df, info, plan)
    target = plan.get("target")
    unknown = find_unknown_target(out, plan, target)
    for c, order in (plan.get("date_order") or {}).items():
        if c in out.columns:
            dates, _ = parse_dates(out[c], order)
            if dates is not None:  # 이후 단계는 날짜를 글자로 다룬다 — 헷갈리지 않는 연-월-일로 통일
                clock = (dates.dropna() != dates.dropna().dt.normalize()).any()
                text = dates.dt.strftime("%Y-%m-%d %H:%M:%S" if clock else "%Y-%m-%d")
                out = out.assign(**{c: text.where(dates.notna(), np.nan)})
    exclude = [c for c in plan.get("exclude") or [] if c in out.columns and c != target]
    if exclude:
        out = out.drop(columns=exclude)
    if target in out.columns:
        rule = plan.get("target_rule") or {}
        if rule.get("column") == target:
            out = out.assign(**{target: apply_target_rule(_convert_as_shown(out[target]), rule)})
        if unknown is not None:
            out = out.assign(**{target: out[target].mask(unknown)})
        rare = plan.get("drop_classes") or []  # 예전에 통과한 진단이 남긴 것
        keep = out[target].notna() & ~out[target].astype(str).isin(rare)
        if not keep.all():
            out = out[keep].reset_index(drop=True)
        y = out[target]
        if is_number(y) and not pd.api.types.is_integer_dtype(y.dtype) and len(y) and (y % 1 == 0).all():
            out = out.assign(**{target: y.astype("int64")})  # 빈 칸 때문에 1.0 이 된 정답을 1 로 되돌린다
    rename = plan.get("rename") or {}
    if rename:  # 1단계의 유일한 고침 — 모든 열 이름을 영어 소문자·밑줄로(모델 도구가 읽을 수 있게). 맨 마지막에
        out = out.rename(columns={c: rename.get(str(c), c) for c in out.columns})
    return out


def make_learning_table(table: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    """분석용 표 → 학습할 표. 사람이 빼기로 한 열을 빼고, '그 값인지 아닌지'를 맞히기로 했으면 두 값으로 바꾼다.

    EDA 는 바꾸기 전의 표를 본다 — 뺀 열과 원래 크기도 사람이 볼 수 있어야 한다.
    """
    rename, target = plan.get("rename") or {}, plan.get("target")
    name = rename.get(target, target)
    gone = {rename.get(c, c) for c in plan.get("leave_out") or []} - {name}
    out = table.drop(columns=[c for c in table.columns if c in gone])
    aim = plan.get("target_aim") or {}
    if aim.get("aim") == "whether" and aim.get("column") == target and name in out.columns:
        y, value = out[name], format_as_text(aim["value"])
        is_value = y.map(format_as_text, na_action="ignore") == value
        out = out.assign(
            **{name: pd.Series(np.where(is_value, value, f"{value} 아님"), index=y.index).where(y.notna())}
        )
    return out
