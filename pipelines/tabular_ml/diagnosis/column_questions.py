"""열에 대해 묻는 것 — 날짜 순서, 섞인 단위, AI 가 의심한 열. 품질 문제도 여기서 알린다."""

from __future__ import annotations

from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import has_decimals, is_number
from pipelines.tabular_ml.diagnosis.column_names import get_display_name
from pipelines.tabular_ml.diagnosis.copy_checks import find_same_columns
from pipelines.tabular_ml.diagnosis.diagnosis_format import ColumnFact, Plan
from pipelines.tabular_ml.diagnosis.diagnosis_report import ASK_PERSON, UNKNOWN, DiagnosisReport, join_names


def ask_date_orders(r: DiagnosisReport) -> dict[str, str]:
    return {k.split(":", 1)[1]: v for k, v in r.answers.items() if k.startswith("dateorder:") and v in ("mdy", "dmy")}


def ask_columns(r: DiagnosisReport, columns: list[ColumnFact], plan: Plan, target: str | None) -> None:
    """날짜 순서·글자가 섞인 숫자·글자로 적힌 섞인 단위."""
    exclude: set[str] = set()
    plan["as_number"], plan["point_thousands"], plan["comma_decimals"] = [], {}, []
    for c in columns:
        name, read = c["name"], c.get("read") or {}
        if read.get("point_unsure"):
            _ask_point(r, c, read["point_unsure"], plan)
        if read.get("comma_or_list"):
            _ask_comma(r, c, plan)
        if c.get("date_problem") == "ambiguous" or f"dateorder:{name}" in r.answers:
            answer = r.ask_question(
                f"dateorder:{name}", f"'{name}' 날짜는 어떤 순서인가요?",
                "03/04/2025 는 3월 4일일 수도, 4월 3일일 수도 있습니다. 값만으로는 알 수 없습니다.",
                [("mdy", "월/일/년"), ("dmy", "일/월/년"), ("exclude", "이 열을 빼고 분석합니다"), (UNKNOWN, "모름")],
                blocking=True, safe="exclude", hard_to_know=True,
            )  # fmt: skip
            if answer == "exclude":
                exclude.add(name)
            elif f"dateorder:{name}" in r.decided and answer in ("mdy", "dmy"):
                order = "월/일/년" if answer == "mdy" else "일/월/년"
                r.assumptions.append(f"'{name}' 의 날짜는 {order} 순서로 읽었습니다(AI 의 판단).")
        elif c.get("date_problem") == "mixed":
            answer = r.ask_question(
                f"datemixed:{name}", f"'{name}' 에 날짜 순서가 다른 값이 섞여 있습니다. 어떻게 할까요?",
                "월/일/년과 일/월/년이 섞여 있으면 날짜로 읽을 수 없습니다.",
                [("exclude", "이 열을 빼고 분석합니다"), ("text", "글자 그대로 둡니다"),
                 (UNKNOWN, "모름 — 빼고 분석합니다")],
                blocking=True, unknown_ok="이 열을 빼고 진행합니다.",
            )  # fmt: skip
            if answer in ("exclude", UNKNOWN):
                exclude.add(name)
            r.add_finding(
                5,
                "date_mixed",
                "strong",
                f"'{name}' 에 날짜 순서가 다른 값이 섞여 있습니다.",
                "한 가지 순서로 맞춰 주세요.",
                [name],
            )
        mixed = read.get("mixed_types")
        if mixed and mixed["number"] >= 0.5 * (mixed["number"] + mixed["text"]):
            _ask_number(r, c, mixed, plan, target)
        units = read.get("mixed_units")
        if units:
            shown = ", ".join(f"{u} {k:,}건" for u, k in list(units.items())[:4])
            answer = r.ask_question(
                f"unit:{name}", f"'{name}' 에 단위가 섞여 있습니다. 어떻게 할까요?",
                f"{shown}. 단위가 다르면 숫자 크기를 비교할 수 없습니다.",
                [("exclude", "이 열을 빼고 분석합니다"),
                 ("text", "글자 그대로 둡니다"),
                 (UNKNOWN, "모름 — 단위를 맞춰 다시 올리겠습니다")],
                blocking=True, safe=ASK_PERSON if name == target else "exclude",
                changes=("exclude",),  # 값이 있는 열을 버리는 답 — AI 혼자 정하지 않는다(보호소 체중 kg·g)
            )  # fmt: skip
            if answer == "exclude":
                exclude.add(name)
            r.add_finding(
                5, "mixed_units", "caution", f"'{name}' 에 단위가 섞여 있습니다({shown}).",
                "1단계는 값을 고치지 않습니다. 단위를 맞추는 일은 전처리에서 합니다.", [name],
            )  # fmt: skip
    plan.update(exclude=sorted(exclude), date_order=ask_date_orders(r))


def _ask_point(r: DiagnosisReport, c: ColumnFact, dots: str, plan: Plan) -> None:
    """1.234 가 천이백삼십사인지 일점이삼사인지. 값의 모양만으로는 가릴 수 없다."""
    name, some = c["name"], dots == "some"
    answer = r.ask_question(
        f"point:{name}", f"'{name}' 의 점은 소수점인가요, 천 단위 표시인가요?",
        "1.234 는 1보다 조금 큰 수일 수도, 천이백삼십사일 수도 있습니다(유럽식). 점 뒤가 모두 세 자리입니다."
        + (" 점이 없는 값은 모두 세 자리 이하입니다." if some else ""),
        [("point", "소수점입니다 (1.234 = 일점이삼사)"), ("thousand", "천 단위 표시입니다 (1.234 = 천이백삼십사)")],
        blocking=True, safe=ASK_PERSON, hard_to_know=True, changes=("thousand",),
    )  # fmt: skip
    if answer == "thousand":
        plan["point_thousands"][name] = dots


def _ask_comma(r: DiagnosisReport, c: ColumnFact, plan: Plan) -> None:
    """5,12 가 5.12 인지, 5번과 12번을 함께 적은 것인지."""
    name = c["name"]
    some = " · ".join(str(v) for v, _ in (c.get("top") or [])[:3])
    answer = r.ask_question(
        f"decimal:{name}", f"'{name}' 의 쉼표는 소수점인가요, 값 여러 개를 나눈 것인가요?",
        f"이렇게 적혀 있습니다: {some}." if some else "5,12 처럼 적혀 있습니다.",
        [("point", "소수점입니다 (5,12 = 5.12)"), ("list", "값 여러 개를 나눈 것입니다 (5번과 12번)")],
        blocking=True, safe=ASK_PERSON, hard_to_know=True, changes=("point",),
    )  # fmt: skip
    if answer == "point":
        plan["comma_decimals"].append(name)


def _ask_number(r: DiagnosisReport, c: ColumnFact, mixed: dict[str, int], plan: Plan, target: str | None) -> None:
    """거의 다 숫자인데 글자가 조금 섞인 열. 소수점이 있으면 잰 값으로, 아니면 제품 번호일 수 있다고 본다."""
    name, texts = c["name"], mixed["text"]
    options = [("number", f"숫자 열입니다 — 숫자로 읽을 수 없는 {texts:,}건은 셈할 때만 빈 값으로 봅니다"),
               ("text", "번호나 분류입니다 — 글자 그대로 둡니다")]  # fmt: skip
    mostly = mixed["number"] >= 0.85 * (mixed["number"] + texts)
    spelled = mixed.get("spelled", 0)  # '다섯 마리'처럼 말로 적은 수. 섞인 글자가 거의 이것이면 세거나 잰 열이다
    in_words = mostly and spelled >= 0.9 * texts
    marked = mixed.get("marked", 0)  # '712*' 처럼 수 뒤에 표시를 붙인 것. 표시를 떼면 모두 수다
    signed = marked >= 0.9 * texts and not mixed.get("marked_as", "")[-1:].isalpha()
    default = "number" if mixed.get("decimals") and mostly or in_words or signed else "text"
    then = dict(options)[default].split(" — ")[-1]
    answer = r.ask_question(
        f"number:{name}", f"'{name}' 은(는) 숫자 열인가요?",
        f"{mixed['number']:,}건은 숫자, {texts:,}건은 글자가 섞인 값입니다. "
        + (f"그 가운데 {spelled:,}건은 '{mixed['spelled_as']}' 처럼 수를 말로 적었습니다. " if spelled else "")
        + (f"그 가운데 {marked:,}건은 '{mixed['marked_as']}' 처럼 수 뒤에 표시가 붙어 있습니다. 표시가 무슨 뜻인지에 "
           "따라 믿을 만한 정도가 다를 수 있습니다. " if marked else "")
        + "글자로 두면 크기를 비교하지 못합니다.",
        [*options, (UNKNOWN, f"모름 — {then}")], blocking=True, default=default,
        unknown_ok=dict(options)[default] + ".", group="number", column=get_display_name(name),
        changes=("number", UNKNOWN) if default == "number" else ("number",), backed=default == "number",
        reason=f"숫자 {mixed['number']:,}건, 글자가 섞인 값 {texts:,}건",
        safe=ASK_PERSON if name == target else None,  # 예측할 열이면 무엇을 맞히는 분석인지가 달라진다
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
        "mixed_values": (
            "caution",
            "숫자 열에 글자가 섞여 있습니다. 파일의 값은 그대로 두고, 셈할 때만 빈 값으로 봅니다",
        ),
        "mixed_types": ("caution", "숫자와 글자가 섞여 글자로 두었습니다"),
        "mixed_times": ("caution", "시각을 적은 모양이 여러 가지라 시각으로 읽지 못했습니다"),
        "month_only": ("caution", "일부 날짜가 날 없이 달까지만 적혀 있습니다. 하루 단위로 견주면 그달 1일로 몰립니다"),
        "zones": ("info", "여러 시간대의 시각을 가장 많이 쓴 시간대로 맞춰 읽었습니다"),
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
            r.add_finding(5, code, level, f"{text}: {join_names(hits[code])}", columns=hits[code])


def note_same_columns(r: DiagnosisReport, work: pd.DataFrame, columns: list[ColumnFact], target: str | None) -> None:
    """④ 내용이 같은 열 — 하나만 있어도 된다."""
    names = [c["name"] for c in columns if c["role"] in ("input", "date") and c["name"] != target]
    for group in find_same_columns(work, names):
        r.add_finding(
            4, "same_columns", "info", f"{join_names(group)} 은(는) 하나를 알면 나머지가 정해지는 열입니다.",
            "이름만 바꾼 같은 값이거나, 단위만 다른 값이거나, 대상마다 하나로 정해진 값입니다.", group,
        )  # fmt: skip


# 에이전트가 사람에게 물을 수 있는 것. 질문 글과 답의 효과를 짝지어 두어, 답과 어긋나는 질문이 나오지 않게 한다
DOUBTS = {
    "late": "결과가 나온 뒤에 적는 값 같다(예측할 때는 모르는 값)",
    "wrong": "값이 이상하거나 잘못 적힌 것 같다",
    "meaning": "무엇을 뜻하는 열인지 알 수 없다",  # 사람이 뜻을 직접 적는다(meaning_questions)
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
    if doubt not in ("late", "wrong"):  # 뜻을 묻는 것과 값의 범위는 다른 곳에서 묻는다
        return
    if column not in by_name or any(x["id"] == f"agent:{column}" for x in r.questions):  # 값까지 짚은 것은 이미 물었다
        return
    if doubt == "wrong" and any(
        x["id"] in (f"range:{column}", f"scale:{column}") or x["id"].startswith((f"code:{column}=", f"range:{column}="))
        for x in r.questions
    ):  # 이 열의 이상한 값은 계산으로 이미 찾아 묻고 있다
        return
    if column == target:  # 예측할 열은 '뺄까요?' 로 물을 수 없다
        # 맞힐 값이 '결과가 나온 뒤에 안다'는 것은 당연하다 — 기록만. 맞힐 값이 틀렸다는 의견은 주의로 남긴다
        level = "info" if doubt == "late" else "caution"
        r.add_finding(4, "agent", level, f"AI 의견: 예측할 열 '{column}' — {why}", "", [column])
        return
    if doubt == "late":
        late[column] = why
        return
    answer = r.ask_question(
        f"agent:{column}", f"'{column}' 에 이상해 보이는 값이 있습니다. 이 열을 쓸까요?", f"AI 가 본 이유: {why}",
        [("keep", "문제 없습니다 — 그대로 씁니다"),
         ("exclude", "이 열을 빼고 분석합니다"),
         (UNKNOWN, "모름 — 빼고 분석합니다")],
        blocking=True, unknown_ok="확인할 때까지 이 열을 빼고 진행합니다.",
    )  # fmt: skip
    if answer in ("exclude", UNKNOWN) and column not in plan["exclude"]:
        plan["exclude"].append(column)


ID_LIKE_SHARE = 0.9  # AI 가 번호·이름이라고 본 열이 행마다 이만큼 다르면, 배울 것이 없는 이름표다


def ask_id_like(
    r: DiagnosisReport,
    work: pd.DataFrame,
    columns: list[ColumnFact],
    id_like: list[str],
    target: str | None,
    plan: Plan,
) -> None:
    """AI 가 하나를 가리키는 번호·이름으로 본 열 가운데 값이 행마다 거의 다른 열을 뺀다(학구 번호, 학교 이름).

    이름이나 값의 모양만으로는 번호인지 몰랐던 열이다(district · school). 처음 보는 행에는 새 값이 나오므로
    입력으로 써도 배울 것이 없다. 사람이 쓰겠다고 하면 되돌린다 — 그래서 막지 않는 질문으로 남긴다.
    """
    roles = {c["name"]: c["role"] for c in columns}
    for name in id_like:
        if name == target or roles.get(name) != "input" or name in plan["exclude"] or name not in work:
            continue
        values = work[name].dropna()
        if values.empty or values.nunique() < ID_LIKE_SHARE * len(values) or is_number(values) and has_decimals(values):
            continue
        share = values.nunique() / len(values)
        answer = r.ask_question(
            f"id_like:{name}", f"'{name}' 은(는) 하나하나를 가리키는 번호·이름인가요?",
            f"AI 가 번호나 이름으로 보았고, 값이 행마다 거의 다릅니다({share:.0%}). 처음 보는 자료에는 새 값이 "
            "나오므로 예측에 쓸 수 없어 뺐습니다. 크기나 종류를 나타내는 값이면 알려 주세요.",
            [("exclude", "네, 번호·이름입니다 — 뺍니다"), ("keep", "아니요, 예측에 쓸 값입니다")],
            blocking=False, default="exclude", group="id_like", column=get_display_name(name),
            assumed=f"'{name}' 은(는) 번호·이름으로 보고 뺐습니다.",
        )  # fmt: skip
        if answer == "keep":
            continue
        plan["exclude"] = sorted({*plan["exclude"], name})
        text = f"'{name}' 은(는) 번호·이름으로 보여 예측에서 뺐습니다(값이 행마다 {share:.0%} 다름)."
        r.add_finding(2, "id_like", "info", text, columns=[name])
