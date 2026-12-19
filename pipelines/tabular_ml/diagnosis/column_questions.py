"""열에 대해 묻는 것 — 날짜 순서, 섞인 단위, AI 가 의심한 열. 품질 문제도 여기서 알린다."""

from __future__ import annotations

from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.copy_checks import find_same_columns
from pipelines.tabular_ml.diagnosis.diagnosis_format import ColumnFact, Plan
from pipelines.tabular_ml.diagnosis.diagnosis_report import UNKNOWN, DiagnosisReport, names_of


def date_orders(r: DiagnosisReport) -> dict[str, str]:
    return {k.split(":", 1)[1]: v for k, v in r.answers.items() if k.startswith("dateorder:") and v in ("mdy", "dmy")}


def ask_columns(r: DiagnosisReport, columns: list[ColumnFact], plan: Plan) -> None:
    """날짜 순서·글자가 섞인 숫자·글자로 적힌 섞인 단위."""
    exclude: set[str] = set()
    plan["as_number"] = []
    for c in columns:
        name, read = c["name"], c.get("read") or {}
        if c.get("date_problem") == "ambiguous" or f"dateorder:{name}" in r.answers:
            answer = r.ask(
                f"dateorder:{name}", f"'{name}' 날짜는 어떤 순서인가요?",
                "03/04/2025 는 3월 4일일 수도, 4월 3일일 수도 있습니다. 값만으로는 알 수 없습니다.",
                [("mdy", "월/일/년"), ("dmy", "일/월/년"), ("exclude", "이 열을 빼고 분석합니다"), (UNKNOWN, "모름")],
                blocking=True,
            )  # fmt: skip
            if answer == "exclude":
                exclude.add(name)
        elif c.get("date_problem") == "mixed":
            r.find(
                5,
                "date_mixed",
                "strong",
                f"'{name}' 에 날짜 순서가 다른 값이 섞여 있습니다.",
                "한 가지 순서로 맞춰 주세요.",
                [name],
            )
        mixed = read.get("mixed_types")
        if mixed and mixed["number"] >= 0.85 * (mixed["number"] + mixed["text"]):
            _ask_number(r, c, mixed, plan)
        units = read.get("mixed_units")
        if units:
            shown = ", ".join(f"{u} {k:,}건" for u, k in list(units.items())[:4])
            answer = r.ask(
                f"unit:{name}", f"'{name}' 에 단위가 섞여 있습니다. 어떻게 할까요?",
                f"{shown}. 단위가 다르면 숫자 크기를 비교할 수 없습니다.",
                [("exclude", "이 열을 빼고 분석합니다"),
                 ("text", "글자 그대로 둡니다"),
                 (UNKNOWN, "모름 — 단위를 맞춰 다시 올리겠습니다")],
                blocking=True,
            )  # fmt: skip
            if answer == "exclude":
                exclude.add(name)
    plan.update(exclude=sorted(exclude), date_order=date_orders(r))


def _ask_number(r: DiagnosisReport, c: ColumnFact, mixed: dict[str, int], plan: Plan) -> None:
    """거의 다 숫자인데 글자가 조금 섞인 열. 소수점이 있으면 잰 값으로, 아니면 제품 번호일 수 있다고 본다."""
    name, texts = c["name"], mixed["text"]
    options = [("number", f"숫자 열입니다 — 숫자로 읽을 수 없는 {texts:,}건은 빈 값으로 둡니다"),
               ("text", "번호나 분류입니다 — 글자 그대로 둡니다")]  # fmt: skip
    default = "number" if mixed.get("decimals") else "text"
    answer = r.ask(
        f"number:{name}", f"'{name}' 은(는) 숫자 열인가요?",
        f"{mixed['number']:,}건은 숫자, {texts:,}건은 글자가 섞인 값입니다. 글자로 두면 크기를 비교하지 못합니다.",
        [*options, (UNKNOWN, "모름")], blocking=False, default=default,
        unknown_ok=dict(options)[default] + ".", assumed=f"'{name}': {dict(options)[default]}.",
    )  # fmt: skip
    if (default if answer == UNKNOWN else answer) == "number":
        plan["as_number"].append(name)


def note_quality(r: DiagnosisReport, columns: list[ColumnFact]) -> None:
    """⑤ 품질 — 같은 문제끼리 묶어 한 줄로."""
    labels = {
        "empty": ("info", "값이 하나도 없는 열은 쓰지 않습니다"),
        "constant": ("info", "값이 한 가지뿐인 열은 쓰지 않습니다"),
        "near_constant": ("info", "거의 한 값으로만 채워진 열입니다"),
        "missing_high": ("caution", "절반 이상이 빈 값입니다"),
        "missing": ("info", "빈 값이 5% 이상입니다"),
        "mixed_values": ("caution", "숫자 열에 섞인 글자를 빈 값으로 읽었습니다"),
        "mixed_types": ("caution", "숫자와 글자가 섞여 글자로 두었습니다"),
        "mixed_times": ("caution", "시각을 적은 모양이 여러 가지라 시각으로 읽지 못했습니다"),
        "outliers": ("info", "다른 값과 크게 떨어진 값이 있습니다"),
        "label_variants": ("caution", "같은 뜻으로 보이는 표기가 나뉘어 있습니다"),
        "high_cardinality": ("info", "값 종류가 매우 많습니다"),
    }
    hits: dict[str, list[str]] = {}
    for c in columns:
        for issue in c["issues"]:
            hits.setdefault(issue["code"], []).append(c["name"])
    for code, (level, text) in labels.items():
        if code in hits:
            r.find(5, code, level, f"{text}: {names_of(hits[code])}", columns=hits[code])


def note_same_columns(r: DiagnosisReport, work: pd.DataFrame, columns: list[ColumnFact], target: str | None) -> None:
    """④ 내용이 같은 열 — 하나만 있어도 된다."""
    names = [c["name"] for c in columns if c["role"] in ("input", "date") and c["name"] != target]
    for group in find_same_columns(work, names):
        r.find(
            4, "same_columns", "info", f"{names_of(group)} 은(는) 이름이나 단위만 다르고 내용이 같은 열입니다.",
            "하나만 남기면 어느 열이 중요한지 더 분명해집니다.", group,
        )  # fmt: skip


# 에이전트가 사람에게 물을 수 있는 것. 질문 글과 답의 효과를 짝지어 두어, 답과 어긋나는 질문이 나오지 않게 한다
DOUBTS = {
    "late": "결과가 나온 뒤에 적는 값 같다(예측할 때는 모르는 값)",
    "wrong": "값이 이상하거나 잘못 적힌 것 같다",
    "meaning": "무엇을 뜻하는 열인지 알 수 없다",
}


def ask_agent_doubt(
    r: DiagnosisReport,
    q: dict[str, Any],
    plan: Plan,
    by_name: dict[str, Any],
    target: str | None,
    late: dict[str, str],
) -> None:
    """에이전트가 조사하다 만든 질문. late 는 정답이 새는 열 질문으로 넘긴다."""
    column, doubt, why = q.get("column"), q.get("doubt"), str(q.get("why") or "")
    if column not in by_name or any(x["id"] == f"agent:{column}" for x in r.questions):  # 값까지 짚은 것은 이미 물었다
        return
    if doubt == "wrong" and any(
        x["id"] in (f"range:{column}", f"scale:{column}") or x["id"].startswith(f"code:{column}=") for x in r.questions
    ):  # 이 열의 이상한 값은 계산으로 이미 찾아 묻고 있다
        return
    if column == target:  # 예측할 열은 '뺄까요?' 로 물을 수 없다
        r.find(4, "agent", "caution", f"AI 의견: 예측할 열 '{column}' — {why}", "", [column])
        return
    if doubt == "late":
        late[column] = why
        return
    title = (
        f"'{column}' 의 뜻이 확실하지 않습니다. 이 열을 쓸까요?" if doubt == "meaning"
        else f"'{column}' 에 이상해 보이는 값이 있습니다. 이 열을 쓸까요?"
    )  # fmt: skip
    answer = r.ask(
        f"agent:{column}", title, f"AI 가 본 이유: {why}",
        [("keep", "문제 없습니다 — 그대로 씁니다"),
         ("exclude", "이 열을 빼고 분석합니다"),
         (UNKNOWN, "모름 — 빼고 분석합니다")],
        blocking=True, unknown_ok="확인할 때까지 이 열을 빼고 진행합니다.",
    )  # fmt: skip
    if answer in ("exclude", UNKNOWN) and column not in plan["exclude"]:
        plan["exclude"].append(column)
