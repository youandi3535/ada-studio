"""agents.data_diagnosis_tools — 데이터 진단 에이전트가 쓰는 도구 모음 (계산만 하고 판단하지 않는다).

도구가 돌려주는 값은 모두 가려진다: 개인정보 열은 ``<이름_3>`` 같은 가명으로, 긴 글은 앞부분만.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker
from agents.tool_use_loop import Tool
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import clean_rows, clean_values
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns, is_date, is_number
from pipelines.tabular_ml.diagnosis.target_checks import check_target, column_score, encode, predict_score, target_type

MAX_QUESTIONS = 3
MAX_NOTES = 5


class DiagnosisTools:
    """표 하나를 들고 도구를 제공한다. 에이전트가 만든 질문·주의도 여기에 모인다."""

    def __init__(
        self,
        df: pd.DataFrame,
        info: dict[str, Any],
        report: dict[str, Any],
        masker: Masker,
        search: Callable[[str], Awaitable[list[dict[str, Any]]]] | None = None,
        memo: dict[Any, dict[str, Any]] | None = None,
    ) -> None:
        plan = report["plan"]
        table = clean_values(clean_rows(df, info, plan), plan)
        self.work, self.columns = describe_columns(table, info, plan.get("date_order") or {})
        self.facts = {c["name"]: c for c in self.columns}
        self.report = report
        self.masker = masker
        self.search = search
        self.memo = memo
        self.questions: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []
        self.cited: list[str] = []

    # ------------------------------------------------------------------
    def _col(self, name: Any) -> str:
        if name not in self.facts:
            raise ValueError(f"'{name}' 열이 없습니다. 열 이름을 글자 그대로 쓰세요.")
        return str(name)

    def _open_col(self, name: Any) -> str:
        """계산 결과에 실제 값이 드러나는 도구용 — 개인정보 열은 받지 않는다."""
        name = self._col(name)
        if self.masker.hides(name):
            raise ValueError(f"'{name}' 은(는) 개인정보 열이라 값을 볼 수 없습니다. 학습에서도 이미 뺍니다.")
        return name

    def _show(self, column: str, value: Any) -> Any:
        if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
            return None
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d")
        return self.masker.value(column, value.item() if hasattr(value, "item") else value)

    def _inputs(self, target: str) -> list[str]:
        pii = {c["name"] for c in self.report["columns"] if c.get("pii")}
        return [c["name"] for c in self.columns if c["role"] in ("input", "date") and c["name"] not in pii | {target}]

    # ------------------------------------------------------------------
    def look_at_columns(self, names: list[str]) -> list[dict[str, Any]]:
        out = []
        for name in (names if isinstance(names, list) else [names])[:8]:
            c = self.facts[self._col(name)]
            s = self.work[name]
            if self.masker.hides(name):  # 숫자로 읽힌 번호는 최솟값·최댓값도 실제 사람의 번호다
                out.append(
                    {
                        "name": name, "개인정보": self.masker.kind(name),
                        "missing": c["missing"], "n_unique": c["n_unique"],
                        "examples": [self._show(name, v) for v in s.dropna().drop_duplicates().head(3)],
                    }
                )  # fmt: skip
                continue
            item = {k: c[k] for k in ("name", "kind", "role", "missing", "n_unique", "stats", "sentinels") if c.get(k)}
            item["missing"] = c["missing"]
            item["issues"] = [i["text"] for i in c["issues"]]
            top = s.dropna().value_counts().head(8)
            if len(top) and (c["kind"] != "number" or c["n_unique"] <= 20):
                item["top"] = [[self._show(name, k), int(v)] for k, v in top.items()]
            elif len(s.dropna()):
                item["examples"] = [self._show(name, v) for v in s.dropna().drop_duplicates().head(5)]
            if is_date(s) and s.notna().any():
                item["from"], item["to"] = self._show("", s.min()), self._show("", s.max())
            out.append(item)
        return out

    def compare(self, a: str, b: str) -> dict[str, Any]:
        a, b = self._open_col(a), self._open_col(b)
        d = self.work[[a, b]].dropna()
        if len(d) < 10:
            return {"text": "함께 값이 있는 행이 10개도 안 됩니다."}
        out: dict[str, Any] = {
            "rows": len(d),
            f"{a} 가 같으면 {b} 도 같은 비율": round(float((d.groupby(a)[b].nunique() == 1).mean()), 3),
            f"{b} 가 같으면 {a} 도 같은 비율": round(float((d.groupby(b)[a].nunique() == 1).mean()), 3),
        }
        x, y = d[a], d[b]
        if is_number(x) and is_number(y):
            out["상관"] = round(float(x.corr(y)), 3)
            out["순위 상관"] = round(float(x.rank().corr(y.rank())), 3)
            out["값이 같은 행"] = round(float((x == y).mean()), 3)
            out[f"{a} > {b} 인 행"] = round(float((x > y).mean()), 3)
        elif is_number(x) != is_number(y):
            num, cat = (a, b) if is_number(x) else (b, a)
            g = d.groupby(cat)[num].agg(["size", "mean", "min", "max"])
            g = g.sort_values("size", ascending=False).head(8).round(3)
            out["묶음별"] = [{cat: self._show(cat, k), **row} for k, row in g.to_dict("index").items()]
        else:
            t = d.groupby([a, b]).size().sort_values(ascending=False).head(10)
            out["잦은 조합"] = [[self._show(a, k[0]), self._show(b, k[1]), int(v)] for k, v in t.items()]
        return out

    def check_target(self, name: str) -> dict[str, Any]:
        name = self._open_col(name)
        ids = [c["name"] for c in self.columns if c["role"] == "id" and c["name"] != name]
        out = check_target(self.work, name, self._inputs(name), ids, memo=self.memo)
        out.pop("rare_all", None)
        for key in ("classes", "leak_checks"):
            out[key] = (out.get(key) or [])[:12]
        out["scores"] = dict(list((out.get("scores") or {}).items())[:12])
        return out

    def check_leak(self, column: str, target: str) -> dict[str, Any]:
        """열 하나가 정답을 얼마나, 어떤 값에서 드러내는지."""
        column, target = self._open_col(column), self._open_col(target)
        kind = target_type(self.work[target])
        d = self.work[[column, target]].dropna(subset=[target])
        out: dict[str, Any] = {
            "혼자서 맞힌 정도(0~1)": round(column_score(self.work, column, target, kind), 3),
            "빈 값일 때와 아닐 때": self._by_group(
                d[column].isna().map({True: "빈 값", False: "값 있음"}), d[target], kind, ""
            ),
        }
        groups = d[column]
        if is_number(groups) and groups.nunique() > 12:
            groups = pd.qcut(groups, 6, duplicates="drop").astype(str)
        elif is_date(groups):
            groups = groups.dt.to_period("Q").astype(str)
        out["값별 정답"] = self._by_group(groups, d[target], kind, column)
        return out

    def _by_group(self, groups: pd.Series, y: pd.Series, kind: str, column: str) -> list[dict[str, Any]]:
        rows = []
        for value in groups.value_counts().head(10).index:
            part = y[groups == value]
            row: dict[str, Any] = {"값": self._show(column, value), "행": int(len(part))}
            if kind == "regression":
                row["정답 평균"] = round(float(part.mean()), 3)
            else:
                shares = part.value_counts(normalize=True).head(4)
                row["정답 비율"] = {str(self._show(str(y.name), k))[:30]: round(float(v), 3) for k, v in shares.items()}
            rows.append(row)
        return rows

    def look_at_repeats(self, column: str) -> dict[str, Any]:
        """열의 값 하나마다 몇 행씩 있고, 그 안에서 무엇이 고정되고 무엇이 변하는지."""
        column = self._col(column)
        g = self.work.groupby(column)
        size = g.size()
        fixed, varies = [], []
        for c in self.columns:
            if c["name"] != column and c["role"] != "unusable" and c["n_unique"] > 1:
                (fixed if float((g[c["name"]].nunique() <= 1).mean()) >= 0.99 else varies).append(c["name"])
        first = size.index[0]
        rows = self.work[self.work[column] == first].head(4)
        return {
            "서로 다른 값": int(len(size)), "값마다 행 수(중앙)": float(size.median()), "가장 많은 행": int(size.max()),
            "값이 같으면 함께 고정되는 열": fixed[:20], "값이 같아도 변하는 열": varies[:20],
            "예": self._records(rows),
        }  # fmt: skip

    def show_rows(self, start: int = 0, column: str | None = None, value: Any = None) -> list[dict[str, Any]]:
        d = self.work
        if column:
            column = self._col(column)
            if self.masker.hides(column):
                raise ValueError("개인정보 열로는 행을 고를 수 없습니다.")
            d = d[d[column].isna()] if value is None else d[d[column].astype(str) == str(value)]
        return self._records(d.iloc[max(0, int(start)) :].head(5))

    def _records(self, rows: pd.DataFrame) -> list[dict[str, Any]]:
        cols = list(rows.columns)[:25]
        return [{c: self._show(c, v) for c, v in zip(cols, r, strict=True)} for r in rows[cols].itertuples(index=False)]

    def test_formula(self, target: str, columns: list[str]) -> dict[str, Any]:
        """타깃이 몇 개 열의 더하기·빼기·곱하기·나누기로 그대로 나오는지."""
        from sklearn.linear_model import LinearRegression

        target = self._open_col(target)
        columns = [self._open_col(c) for c in columns][:6]
        d = self.work[[target, *columns]].dropna().head(5000)
        if not all(is_number(d[c]) for c in d) or len(d) < 20:
            raise ValueError("숫자 열로만 확인할 수 있습니다(함께 값이 있는 행 20개 이상).")
        y = d[target].astype(float)
        out: dict[str, Any] = {
            "더하기·빼기로 설명되는 정도": round(
                predict_score(np.hstack([encode(d[c])[:, :1] for c in columns]), y, "regression", LinearRegression()), 4
            )
        }
        if len(columns) == 2:
            a, b = d[columns[0]].astype(float), d[columns[1]].astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                out["곱과 같은 행"] = round(float(np.isclose(a * b, y, rtol=1e-3).mean()), 3)
                out["나눈 값과 같은 행"] = round(
                    float(max(np.isclose(a / b, y, rtol=1e-3).mean(), np.isclose(b / a, y, rtol=1e-3).mean())), 3
                )
        return out

    async def search_past_cases(self, query: str) -> list[dict[str, Any]] | str:
        if self.search is None:
            return "지금은 과거 사례를 찾을 수 없습니다."
        rows = await self.search(str(query))
        self.cited += [r["id"] for r in rows if r["id"] not in self.cited]
        return rows or "비슷한 과거 사례가 없습니다."

    # ------------------------------------------------------------------
    def ask_person(self, column: str, question: str, why: str, must_answer: bool = False) -> str:
        column = self._col(column)
        if len(self.questions) >= MAX_QUESTIONS:
            return f"질문은 {MAX_QUESTIONS}개까지입니다. 가장 중요한 것만 남겼습니다."
        if any(q["id"].split(":", 1)[-1].split("=")[0] == column for q in self.report["questions"] if ":" in q["id"]):
            return "이 열에 대한 질문이 이미 화면에 있습니다."
        if any(q["column"] == column for q in self.questions):
            return "이 열은 이미 물었습니다."
        self.questions.append(
            {"column": column, "title": str(question)[:120], "why": str(why)[:240], "blocking": must_answer is True}
        )
        return "질문을 화면에 올렸습니다. 사람이 답하면 그 열을 그대로 쓰거나 뺍니다."

    def add_caution(self, text: str, columns: list[str] | None = None) -> str:
        if len(self.notes) >= MAX_NOTES:
            return f"주의는 {MAX_NOTES}개까지입니다."
        names = [self._col(c) for c in columns or []]
        self.notes.append({"step": 4, "text": str(text)[:240], "columns": names})
        return "주의 사항에 적었습니다."

    # ------------------------------------------------------------------
    def tools(self) -> list[Tool]:
        def threaded(fn: Callable[..., Any]) -> Callable[..., Awaitable[Any]]:
            async def run(**kwargs: Any) -> Any:
                return await asyncio.to_thread(fn, **kwargs)

            return run

        return [
            Tool("look_at_columns", "열의 값 분포·빈 값·품질 문제를 자세히 봅니다.", threaded(self.look_at_columns),
                 {"names": "열 이름 목록(최대 8개)"}),
            Tool("show_rows", "실제 행을 5개 봅니다(개인정보는 가명).", threaded(self.show_rows),
                 {"start": "몇 번째 행부터", "column": "이 열이(선택)",
                  "value": "이 값인 행만(선택, 비우면 빈 값인 행)"}),
            Tool("compare", "두 열의 관계(상관·함께 정해지는 정도·잦은 조합)를 봅니다.", threaded(self.compare),
                 {"a": "열 이름", "b": "열 이름"}),
            Tool("look_at_repeats",
                 "같은 값이 몇 행씩 반복되고 그 안에서 무엇이 변하는지 봅니다. 한 행의 뜻을 알아낼 때 씁니다.",
                 threaded(self.look_at_repeats), {"column": "열 이름"}),
            Tool("check_target", "이 열을 예측할 값으로 쓸 수 있는지, 정답이 새는 열은 없는지 끝까지 점검합니다.",
                 threaded(self.check_target), {"name": "열 이름"}),
            Tool("check_leak", "열 하나가 정답을 어떤 값에서 얼마나 드러내는지 봅니다.", threaded(self.check_leak),
                 {"column": "의심하는 열", "target": "예측할 열"}),
            Tool("test_formula", "예측할 값이 다른 숫자 열들의 계산으로 나오는지 확인합니다.",
                 threaded(self.test_formula),
                 {"target": "예측할 열", "columns": "숫자 열 목록(최대 6개)"}),
            Tool("search_past_cases", "예전에 진단한 비슷한 자료에서 사람이 어떻게 정했는지 찾습니다.",
                 self.search_past_cases,
                 {"query": "찾을 내용(분야·열 구성·고민)"}),
            Tool("ask_person", "계산으로 알 수 없는 것을 사람에게 묻습니다. 답에 따라 그 열을 쓰거나 뺍니다.",
                 self.ask_person,
                 {"column": "관련된 열", "question": "쉬운 말로 된 질문 한 문장", "why": "답에 따라 무엇이 달라지는지",
                  "must_answer": "답이 없으면 진행하면 안 될 때만 true"}),
            Tool("add_caution", "분석할 때 조심할 점을 기록합니다.", self.add_caution,
                 {"text": "조심할 점 한 문장(근거 숫자 포함)", "columns": "관련된 열 목록"}),
        ]  # fmt: skip
