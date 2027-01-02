"""agents.data_diagnosis.diagnosis_tools — 데이터 진단 에이전트가 쓰는 도구 모음 (계산만 하고 판단하지 않는다).

도구가 돌려주는 값은 모두 가려진다: 개인정보 열은 ``<이름_3>`` 같은 가명으로, 긴 글은 앞부분만.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import prepare_rows
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns, is_date, is_number
from pipelines.tabular_ml.diagnosis.column_names import get_person_meaning
from pipelines.tabular_ml.diagnosis.column_questions import DOUBTS
from pipelines.tabular_ml.diagnosis.leak_checks import ENOUGH, find_formula, group_values
from pipelines.tabular_ml.diagnosis.target_checks import check_target, get_target_type, score_one_column
from pipelines.tabular_ml.diagnosis.target_meaning import apply_target_rule
from pipelines.tabular_ml.diagnosis.value_questions import match_values_in_column
from tools.tool_definition import Tool

MAX_QUESTIONS = 3  # '나중에 적는 값' 은 놓치면 안 되므로 세지 않는다
MAX_NOTES = 5

# 화면에 보일 도구 이름. 도구를 더하면 여기에도 적는다
TOOL_LABEL = {
    "look_at_columns": "열 살펴보기",
    "show_rows": "실제 행 보기",
    "compare": "두 열 비교",
    "look_at_repeats": "반복 확인",
    "check_target": "예측 대상 점검",
    "check_leak": "정답이 새는지 확인",
    "test_formula": "계산식인지 확인",
    "search_past_cases": "과거 사례 찾기",
    "note_doubt": "의심 기록",
    "add_caution": "주의 사항 기록",
}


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
        self.work, self.columns = describe_columns(prepare_rows(df, info, plan), info, plan.get("date_order") or {})
        rule = plan.get("target_rule") or {}
        if rule.get("column") in self.work.columns:  # 사람이 정한 정답의 뜻대로 본다
            self.work[rule["column"]] = apply_target_rule(self.work[rule["column"]], rule)
        self.facts = {c["name"]: c for c in self.columns}
        self.report = report
        self.masker = masker
        self.search = search
        self.memo = memo
        self.questions: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []
        self.cited: list[str] = []
        self.looked: set[str] = set()  # 자료를 실제로 들여다본 도구 이름

    # ------------------------------------------------------------------
    def _find_column(self, name: Any) -> str:
        if name not in self.facts:
            raise ValueError(f"'{name}' 열이 없습니다. 열 이름을 글자 그대로 쓰세요.")
        return str(name)

    def _get_target(self) -> str | None:
        return (self.report["target"] or {}).get("name")

    def _open_col(self, name: Any) -> str:
        """계산 결과에 실제 값이 드러나는 도구용 — 개인정보 열은 받지 않는다."""
        name = self._find_column(name)
        if self.masker.hides(name):
            raise ValueError(f"'{name}' 은(는) 개인정보 열이라 값을 볼 수 없습니다. 학습에서도 이미 뺍니다.")
        return name

    def _show_value(self, column: str, value: Any) -> Any:
        if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
            return None
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d")
        return self.masker.value(column, value.item() if hasattr(value, "item") else value)

    def _list_inputs(self, target: str) -> list[str]:
        pii = {c["name"] for c in self.report["columns"] if c.get("pii")}
        return [c["name"] for c in self.columns if c["role"] in ("input", "date") and c["name"] not in pii | {target}]

    # ------------------------------------------------------------------
    def look_at_columns(self, names: list[str]) -> list[dict[str, Any]]:
        out = []
        for name in (names if isinstance(names, list) else [names])[:8]:
            c = self.facts[self._find_column(name)]
            s = self.work[name]
            if self.masker.hides(name):  # 숫자로 읽힌 번호는 최솟값·최댓값도 실제 사람의 번호다
                out.append(
                    {
                        "name": name, "개인정보": self.masker.kind(name),
                        "missing": c["missing"], "n_unique": c["n_unique"],
                        "examples": [self._show_value(name, v) for v in s.dropna().drop_duplicates().head(3)],
                    }
                )  # fmt: skip
                continue
            item = {k: c[k] for k in ("name", "kind", "role", "missing", "n_unique", "stats") if c.get(k)}
            item["missing"] = c["missing"]
            if get_person_meaning(name):
                item["사람이 알려 준 뜻"] = get_person_meaning(name)
            item["issues"] = [i["text"] for i in c["issues"]]
            top = s.dropna().value_counts().head(8)
            if len(top) and (c["kind"] != "number" or c["n_unique"] <= 20):
                item["top"] = [[self._show_value(name, k), int(v)] for k, v in top.items()]
            elif len(s.dropna()):
                item["examples"] = [self._show_value(name, v) for v in s.dropna().drop_duplicates().head(5)]
            if is_date(s) and s.notna().any():
                item["from"], item["to"] = self._show_value("", s.min()), self._show_value("", s.max())
            out.append(item)
        return out

    def compare_columns(self, a: str, b: str) -> dict[str, Any]:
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
            out["묶음별"] = [{cat: self._show_value(cat, k), **row} for k, row in g.to_dict("index").items()]
        else:
            t = d.groupby([a, b]).size().sort_values(ascending=False).head(10)
            out["잦은 조합"] = [[self._show_value(a, k[0]), self._show_value(b, k[1]), int(v)] for k, v in t.items()]
        return out

    def check_target(self, name: str) -> dict[str, Any]:
        name = self._open_col(name)
        ids = [c["name"] for c in self.columns if c["role"] == "id" and c["name"] != name]
        kind = (self.report["target"] or {}).get("type") if name == self._get_target() else None
        out = check_target(self.work, name, self._list_inputs(name), ids, kind=kind, memo=self.memo)
        out.pop("rare_all", None)
        for key in ("classes", "leaks"):
            out[key] = (out.get(key) or [])[:12]
        out["scores"] = dict(list((out.get("scores") or {}).items())[:12])
        return out

    def check_leak(self, column: str, target: str) -> dict[str, Any]:
        """열 하나가 정답을 얼마나, 어떤 값에서 드러내는지."""
        column, target = self._open_col(column), self._open_col(target)
        kind = (self.report["target"] or {}).get("type") if target == self._get_target() else None
        kind = kind or get_target_type(self.work[target])
        d = self.work[[column, target]].dropna(subset=[target])
        out: dict[str, Any] = {
            "혼자서 맞힌 정도(0~1)": round(score_one_column(self.work, column, target, kind), 3),
            "빈 값일 때와 아닐 때": self._summarize_by_group(
                d[column].isna().map({True: "빈 값", False: "값 있음"}), d[target], kind, ""
            ),
        }
        groups = d[column]
        if is_number(groups) and groups.nunique() > 12:
            marked, common = group_values(groups)  # 0 이 대부분인 열은 0 을 따로 떼어야 나머지가 보인다
            rest = groups.notna() if common is None else marked.str.endswith("이외")
            parts = pd.qcut(groups[rest], 6, duplicates="drop").astype(str)
            groups = parts.reindex(groups.index).fillna(marked)
        elif is_date(groups):
            groups = groups.dt.to_period("Q").astype(str)
        out["값별 정답"] = self._summarize_by_group(groups, d[target], kind, column)
        return out

    def _summarize_by_group(self, groups: pd.Series, y: pd.Series, kind: str, column: str) -> list[dict[str, Any]]:
        rows = []
        for value in groups.value_counts().head(10).index:
            part = y[groups == value]
            row: dict[str, Any] = {"값": self._show_value(column, value), "행": int(len(part))}
            if kind == "regression":
                row["정답 평균"] = round(float(part.mean()), 3)
            else:
                shares = part.value_counts(normalize=True).head(4)
                row["정답 비율"] = {
                    str(self._show_value(str(y.name), k))[:30]: round(float(v), 3) for k, v in shares.items()
                }
            rows.append(row)
        return rows

    def look_at_repeats(self, column: str) -> dict[str, Any]:
        """열의 값 하나마다 몇 행씩 있고, 그 안에서 무엇이 고정되고 무엇이 변하는지."""
        column = self._find_column(column)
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
            "예": self._make_records(rows),
        }  # fmt: skip

    def show_rows(self, start: int = 0, column: str | None = None, value: Any = None) -> dict[str, Any]:
        d, note = self.work, ""
        if column:
            column = self._find_column(column)
            if self.masker.hides(column):
                raise ValueError("개인정보 열로는 행을 고를 수 없습니다.")
            if value is None:
                note = "value 를 적지 않아 값으로 고르지 않고 보여 줍니다. 빈 값인 행은 value 에 '빈 값' 을 적으세요."
            else:
                d = d[self._find_equal_rows(column, value)]
                note = f"'{column}' 이(가) {value} 인 행은 모두 {len(d):,}개입니다."
                if not len(d):
                    seen = [self._show_value(column, v) for v in self.work[column].dropna().drop_duplicates().head(5)]
                    return {"rows": [], "note": f"{note} 이 열에 실제로 있는 값의 예: {seen}"}
        rows = self._make_records(d.iloc[max(0, int(start)) :].head(5))
        return {"rows": rows, "note": note or f"전체 {len(d):,}행 가운데 {start}번째부터입니다."}

    def _find_equal_rows(self, column: str, value: Any) -> pd.Series:
        """값이 같은 행. 40 과 40.0, 2024-01-01 과 날짜 값은 같은 것으로 본다."""
        s, text = self.work[column], str(value).strip()
        if text == "빈 값":
            return s.isna()
        if is_number(s):
            number = pd.to_numeric(text.replace(",", ""), errors="coerce")
            return pd.Series(np.isclose(s.astype(float), number), index=s.index)
        if is_date(s):
            return s.dt.strftime("%Y-%m-%d") == text[:10]
        return s.astype(str).str.strip() == text

    def _make_records(self, rows: pd.DataFrame) -> list[dict[str, Any]]:
        cols = list(rows.columns)[:25]
        return [
            {c: self._show_value(c, v) for c, v in zip(cols, r, strict=True)}
            for r in rows[cols].itertuples(index=False)
        ]

    def test_formula(self, target: str, columns: list[str]) -> dict[str, Any]:
        """타깃이 몇 개 열의 더하기·빼기·곱하기·나누기로 그대로 나오는지."""
        target = self._open_col(target)
        columns = [self._open_col(c) for c in (columns if isinstance(columns, list) else [columns])]
        d = self.work[[target, *columns]].dropna(subset=[target]).head(5000)
        if not all(is_number(d[c]) for c in d):
            raise ValueError("숫자 열로만 확인할 수 있습니다.")
        if len(columns) < 2 or len(d) < ENOUGH:
            raise ValueError(f"열 2개 이상, 값이 있는 행 {ENOUGH}개 이상이어야 확인할 수 있습니다.")
        found = find_formula(d, d[target], columns)
        if not found:
            return {"계산식": "이 열들을 더하거나 곱한 값으로는 설명되지 않습니다."}
        how = {"sum": "더하기·빼기", "product": "곱하기·나누기", "mixed": "곱하기와 더하기"}[found["how"]]
        return {"계산식": f"{how} 로 설명됩니다", "쓰인 열": found["columns"], "설명되는 정도": found["fit"]}

    async def search_past_cases(self, query: str) -> list[dict[str, Any]] | str:
        if self.search is None:
            return "지금은 과거 사례를 찾을 수 없습니다."
        rows = await self.search(str(query))
        self.cited += [r["id"] for r in rows if r["id"] not in self.cited]
        return rows or "비슷한 과거 사례가 없습니다."

    # ------------------------------------------------------------------
    def note_doubt(self, column: str, doubt: str, why: str, values: list[Any] | None = None) -> str:
        column = self._find_column(column)
        if doubt not in DOUBTS:
            raise ValueError(f"doubt 는 다음 중 하나입니다: {DOUBTS}")
        values = values if isinstance(values, list) else [values] if values is not None else []
        if values and (doubt != "wrong" or self.masker.hides(column)):
            values = []  # 값을 짚는 것은 '이상한 값'일 때만 뜻이 있다
        there = match_values_in_column(self.work[column], values)
        if values and not there:
            raise ValueError(
                f"'{column}' 에 그런 값이 없습니다: {values[:5]}. look_at_columns 로 실제 값을 확인하세요."
            )
        if column == self._get_target() and not there:
            return "예측할 열은 적지 않아도 됩니다. 무엇을 예측할지는 따로 정합니다."
        if any(q["column"] == column for q in self.questions):
            return "이 열은 이미 적었습니다. 어떻게 할지는 조사가 끝난 뒤에 정하니 다른 것을 확인하세요."
        if doubt != "late" and sum(q["doubt"] != "late" for q in self.questions) >= MAX_QUESTIONS:
            return f"late 가 아닌 의심은 모두 합쳐 {MAX_QUESTIONS}개까지입니다. 이 의심은 적지 않았습니다."
        self.questions.append({"column": column, "doubt": doubt, "why": str(why)[:240], "values": there})
        return "의심을 적었습니다. 어떻게 할지는 조사가 끝난 뒤에 정합니다. 다른 것을 확인하거나 마치세요."

    def add_caution(self, text: str, columns: list[str] | None = None) -> str:
        if len(self.notes) >= MAX_NOTES:
            return f"주의는 {MAX_NOTES}개까지입니다."
        names = [self._find_column(c) for c in columns or []]
        self.notes.append({"step": 4, "text": str(text)[:240], "columns": names})
        return "주의 사항에 적었습니다."

    # ------------------------------------------------------------------
    def list_tools(self) -> list[Tool]:
        def run_in_thread(fn: Callable[..., Any]) -> Callable[..., Awaitable[Any]]:
            async def run_tool(**kwargs: Any) -> Any:
                result = await asyncio.to_thread(fn, **kwargs)
                self.looked.add(fn.__name__)
                return result

            return run_tool

        return [
            Tool(
                "look_at_columns",
                "열의 값 분포·빈 값·품질 문제를 자세히 봅니다.",
                run_in_thread(self.look_at_columns),
                {"names": "열 이름 목록(최대 8개)"},
            ),
            Tool(
                "show_rows",
                "실제 행을 5개 봅니다(개인정보는 가명).",
                run_in_thread(self.show_rows),
                {
                    "start": "몇 번째 행부터",
                    "column": "이 열이(선택)",
                    "value": "이 값인 행만(선택). 빈 값인 행은 '빈 값'",
                },
            ),
            Tool(
                "compare",
                "두 열의 관계(상관·함께 정해지는 정도·잦은 조합)를 봅니다.",
                run_in_thread(self.compare_columns),
                {"a": "열 이름", "b": "열 이름"},
            ),
            Tool(
                "look_at_repeats",
                "같은 값이 몇 행씩 반복되고 그 안에서 무엇이 변하는지 봅니다. 한 행의 뜻을 알아낼 때 씁니다.",
                run_in_thread(self.look_at_repeats),
                {"column": "열 이름"},
            ),
            Tool(
                "check_target",
                "이 열을 예측할 값으로 쓸 수 있는지, 정답이 새는 열은 없는지 끝까지 점검합니다.",
                run_in_thread(self.check_target),
                {"name": "열 이름"},
            ),
            Tool(
                "check_leak",
                "열 하나가 정답을 어떤 값에서 얼마나 드러내는지 봅니다.",
                run_in_thread(self.check_leak),
                {"column": "의심하는 열", "target": "예측할 열"},
            ),
            Tool(
                "test_formula",
                "예측할 값이 다른 숫자 열들의 계산으로 나오는지 확인합니다.",
                run_in_thread(self.test_formula),
                {"target": "예측할 열", "columns": "숫자 열 목록(2개 이상)"},
            ),
            Tool(
                "search_past_cases",
                "예전에 진단한 비슷한 자료에서 사람이 어떻게 정했는지 찾습니다.",
                self.search_past_cases,
                {"query": "찾을 내용(분야·열 구성·고민)"},
            ),
            Tool(
                "note_doubt",
                "의심스러운 열이나 값을 적어 둡니다. 조사가 끝나면 그 열을 쓸지 뺄지, 이상한 값만 비울지 정합니다.",
                self.note_doubt,
                {
                    "column": "관련된 열(예측할 열은 values 를 적을 때만)",
                    "doubt": " | ".join(f"{k}: {v}" for k, v in DOUBTS.items()),
                    "why": "그렇게 본 이유 한 문장",
                    "values": "wrong 일 때 이상한 값 목록(선택). 적으면 열은 두고 그 값만 빈 값으로 둘 수 있습니다",
                },
            ),
            Tool(
                "add_caution",
                "분석할 때 조심할 점을 기록합니다.",
                self.add_caution,
                {"text": "조심할 점 한 문장(근거 숫자 포함)", "columns": "관련된 열 목록"},
            ),
        ]
