"""1단계가 확정한 사실을 꺼낸다 — 분류/회귀, 번호 열, 정답이 새는 열, 시간 열.

요약·카드·자료 유형은 이 사실을 옮겨 적기만 한다. 여기서 다시 판정하면 사람이 확인한 답과 어긋난다.
"""

from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import describe_columns
from pipelines.tabular_ml.diagnosis.column_rename import convert_to_new_name
from pipelines.tabular_ml.diagnosis.target_checks import get_target_type, look_for_leak


class Facts(TypedDict):
    task: str | None  # classification | regression. 예측할 열이 없으면 None
    ids: list[str]
    leaks: list[dict[str, Any]]  # {"column", "correlation": 그 열 하나로 정답을 맞힌 정도 0~1}
    times: list[str]


def facts_from_diagnosis(df: pd.DataFrame, state: Any) -> Facts:
    """df 는 ``apply_plan`` 을 거친 표. 진단이 없는 state 면 1단계의 같은 함수로 계산한다."""
    target = state.target_column if state.target_column in df.columns else None
    diagnosis = ((getattr(state, "category_extras", None) or {}).get("tabular") or {}).get("diagnosis") or {}
    plan = diagnosis.get("plan") or {}
    if (
        target
        and convert_to_new_name(plan, plan.get("target")) == target
        and (diagnosis.get("target") or {}).get("type")
    ):
        dates = [
            convert_to_new_name(plan, c["name"]) for c in diagnosis.get("columns") or [] if c.get("kind") == "date"
        ]
        times = dict.fromkeys([convert_to_new_name(plan, plan.get("time_column")), *dates])
        return {
            "task": diagnosis["target"]["type"],
            "ids": [
                convert_to_new_name(plan, c)
                for c in plan.get("id_columns") or []
                if convert_to_new_name(plan, c) in df.columns
            ],
            # 정답이 새는 것이 확실한 열은 사람이 하나씩 확인해 뺐다. 남은 열은 '예측할 때 이미 아는 값'이라고 답했거나,
            # 정답과 관계가 깊을 뿐이라고 본 열이다
            "leaks": [],
            "times": [c for c in times if c in df.columns and c != target],
        }
    work, columns = describe_columns(df, {}, {})
    ids = [c["name"] for c in columns if c["role"] == "id" and c["name"] != target]
    times = [c["name"] for c in columns if c["kind"] == "date" and c["name"] != target]
    task = None
    leaks = []
    if target:
        task = state.task if state.task in ("classification", "regression") else get_target_type(work[target])
        for c in columns:
            if c["role"] == "input" and c["name"] != target and len(df) >= 100:
                score, why = look_for_leak(work, c["name"], target, task)
                if why and why["code"] == "copy":
                    leaks.append({"column": c["name"], "correlation": score})
    return {"task": task, "ids": ids, "leaks": leaks, "times": times}
