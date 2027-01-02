"""진단하는 동안의 표 — 지금까지 정리한 표와, 그 표에서 읽은 열 사실을 한곳에 둔다.

정리하는 순서는 ``apply_confirmed_plan.ROW_STEPS`` 하나뿐이다. 진단이 끝난 표는 같은 plan 으로
``prepare_rows`` 를 부른 표와 언제나 같다.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import RowStep
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns
from pipelines.tabular_ml.diagnosis.diagnosis_format import ColumnFact, Plan
from pipelines.tabular_ml.diagnosis.value_checks import Counted, count_values


class WorkingTable:
    """table: 정리한 원래 값의 표 / work: 날짜까지 해석한 작업용 표 / columns: 열마다의 사실."""

    def __init__(self, df: pd.DataFrame, info: dict[str, Any]) -> None:
        self.table, self.info = df, info
        self.plan: Plan = {"sheet": info.get("sheet"), "source_column": info.get("source_column")}
        self.work = df
        self.columns: list[ColumnFact] = []
        self._counted: dict[str, Counted] = {}
        self.examined: set[str] = set()  # 값 점검을 실제로 거친 열 — 장부는 이 열에만 '문제없음'을 적는다
        self.hidden: set[str] = set()  # 개인정보 열 — 값을 질문이나 알림에 옮겨 적지 않는다

    def apply_step(self, step: RowStep) -> None:
        """표를 정리하는 일 하나를 한다. 무엇을 할지는 지금까지 정한 plan 에 적혀 있다."""
        self.table = step(self.table, self.info, self.plan)

    def read_columns(self, only: Collection[str] | None = None) -> None:
        """지금 표에서 열 사실을 다시 읽는다. only: 값이 바뀐 열만(행이 그대로일 때)."""
        order = self.plan.get("date_order") or {}
        self._counted = {} if only is None else {c: v for c, v in self._counted.items() if c not in only}
        if only is None:
            self.work, self.columns = describe_columns(self.table, self.info, order)
        elif only:
            work, columns = describe_columns(self.table[list(only)], self.info, order)
            fresh = {c["name"]: c for c in columns}
            self.work = self.work.assign(**{c: work[c] for c in work.columns})
            self.columns = [fresh.get(c["name"], c) for c in self.columns]

    def count_values(self, name: str) -> Counted:
        """지금 표의 숫자 열을 값마다 센 것. 여러 검사가 함께 쓴다."""
        if name not in self._counted:
            self._counted[name] = count_values(self.work[name])
        return self._counted[name]

    @property
    def by_name(self) -> dict[str, ColumnFact]:
        return {c["name"]: c for c in self.columns}
