"""표 전체에 대해 묻는 것 — 어느 표인지, 개인정보 열, 합계 행, 첫 줄에만 적힌 값, 모은 방식."""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any

import numpy as np
import pandas as pd

from ada.security.pii_masking import mask_text, pii_kind
from pipelines.tabular_ml.diagnosis import row_checks
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import clean_rows, shifted_rows
from pipelines.tabular_ml.diagnosis.column_names import said, shown
from pipelines.tabular_ml.diagnosis.copy_checks import find_copies
from pipelines.tabular_ml.diagnosis.diagnosis_format import Plan
from pipelines.tabular_ml.diagnosis.diagnosis_report import PURPOSE, TABLE, UNKNOWN, DiagnosisReport, names_of
from pipelines.tabular_ml.diagnosis.meaning_questions import looks_personal, names_person, names_what
from pipelines.tabular_ml.diagnosis.target_checks import MIN_ROWS
from pipelines.tabular_ml.diagnosis.value_checks import find_reversals
from pipelines.tabular_ml.diagnosis.value_shape_checks import find_test_rows
from pipelines.tabular_ml.diagnosis.working_table import WorkingTable

MANY_COPIES = 0.01  # 복사된 행이 이보다 많으면 어떻게 할지 꼭 묻는다
_PLAIN_WORDS = ("가나다", "라마바", "사아자", "abc def")  # 이름만 보고도 개인정보인지 가릴 때 넣어 보는 값
HOLD_COPIES = 0.05  # 이보다 많으면 모르는 채로 넘어가지 않는다


def ask_table(r: DiagnosisReport, info: dict[str, Any]) -> None:
    """① 파일에 표가 여럿이거나 모양을 바꿔야 하면 어느 표를 분석할지 묻는다."""
    tables, question = info.get("tables") or [], info.get("table_question") or {}
    if len(tables) < 2:
        return
    options = [
        (
            t["name"],
            f"{t.get('label') or t['name']} ({t['rows']:,}행 x {t['cols']:,}열"
            f"{', 숨긴 시트' if t.get('hidden') else ''})",
        )
        for t in tables
    ]
    r.ask("sheet", "어느 표를 분석할까요?", question.get("why", ""), options, blocking=bool(question.get("must")),
          default=question.get("default"), phase=TABLE)  # fmt: skip


def ask_combine(r: DiagnosisReport, info: dict[str, Any]) -> None:
    """①-2 함께 올린 다른 파일마다: 이을지(사람이 확인), 이을 수 없으면 왜 분석에 들어가지 않는지 알린다.

    잇기·이어 붙이기는 표의 모양을 바꾸므로 AI 가 혼자 정하지 않는다. 이을 수 없는 파일도 말없이 버리지 않고 알린다.
    """
    for o in info.get("combine_offers") or []:
        part, qid = o["part"], f"combine:{o['part']}"
        if o["kind"] == "join":
            why = f"'{o['key']}' 값의 {o['match']:.0%} 가 '{part}' 에서 짝을 찾습니다."
            why += f" 붙는 열: {names_of(o['columns'][:8])}"
            why += f"{' 외' if len(o['columns']) > 8 else ''}."
            if o.get("sample"):
                why += " 예: " + " / ".join(mask_text(x) for x in o["sample"])
            if o.get("blank_keys"):
                why += f" 기준 표에서 '{o['key']}' 이(가) 빈 {o['blank_keys']:,}행은 짝을 찾을 수 없습니다."
            if o["match"] < 0.9:
                why += f" 짝이 없는 {1 - o['match']:.0%} 행은 붙는 열이 빈 값이 됩니다."
            if o.get("serial"):
                why += (
                    f" 주의: 두 표 모두 '{o['key']}' 이(가) 1부터 차례로 매긴 번호입니다."
                    " 행 번호라면 엉뚱한 행끼리 이어집니다"
                    " — 같은 대상의 번호일 때만 이으세요."
                )
            if o.get("undated"):
                why += (
                    f" '{part}' 에는 날짜가 없어 언제 적힌 값인지 알 수 없습니다."
                    " 결과가 나온 뒤에 바뀐 값(예: 지금의 등급)이면"
                    " 정답이 샙니다 — 이으면 붙는 열마다 예측 시점에 아는 값인지 따로 확인합니다."
                )
            options = [
                ("join", f"잇기 — 열 {len(o['columns'])}개를 붙입니다"),
                ("skip", "잇지 않기 — 이 표 없이 분석합니다"),
            ]
            title = f"'{part}' 표를 '{o['key']}' 열로 이을까요?"
        elif o["kind"] == "stack":
            why = o["why"]
            options = [
                ("stack", "이어 붙이기 — 행을 아래에 더합니다"),
                ("skip", "이어 붙이지 않기 — 이 표 없이 분석합니다"),
            ]
            title = f"'{part}' 표를 기준 표 아래에 이어 붙일까요?"
        else:
            why = o["why"] + " 이 파일 없이 분석합니다."
            options = [
                ("skip", "알겠습니다 — 이 파일 없이 진행합니다"),
                ("stop", "멈추기 — 파일을 고쳐 다시 올리겠습니다"),
            ]
            title = f"'{part}' 파일은 지금 분석에 들어가지 않습니다"
        answer = r.ask(
            qid, title, why, options, blocking=True, group="combine", column=part, phase=TABLE,
            for_person="표를 잇거나 빼는 일은 분석할 자료 자체를 정하는 일이라 사람이 확인합니다.",
        )  # fmt: skip
        if answer == "stop":
            r.stop(f"'{part}' 파일을 고쳐 다시 올리기로 했습니다.")
        elif answer == UNKNOWN and o["kind"] in ("join", "stack"):
            r.find(1, "combine_skipped", "info", f"'{part}' 표는 잇지 않고 분석합니다(답을 모름).")
    unused = [o["part"] for o in info.get("combine_offers") or [] if not o.get("used")]
    if unused:
        r.find(1, "not_combined", "info", f"함께 올렸지만 이번 분석에 들어가지 않은 파일: {names_of(unused)}")
    skipped = (info.get("combined") or {}).get("not_tables") or []
    if skipped:
        r.find(
            1, "not_tables", "info", f"표로 읽을 수 없어(열이 하나뿐이거나 비어 있음) 쓰지 않은 것: {names_of(skipped)}"
        )


_HOME = re.compile(
    r"(?i)(?:배송|배달|수령|수취|거주|주거|발송)\s*(?:지|처|장소|위치|주소)$"
    r"|(?:받는|사는)\s*(?:곳|장소)$|자택|집 ?(?:주소|위치)|\b(?:home|shipping|delivery|mailing) (?:address|location)$"
)


def means_personal(meaning: str) -> bool:
    """사람이 적은 뜻이 개인의 이름이나 주소를 말하는지. '봉우리 이름'처럼 무엇의 이름인지만 모르는 것은 아니다."""
    return names_person(meaning) or bool(_HOME.search(meaning)) or pii_kind(meaning, _PLAIN_WORDS) is not None


def ask_names(r: DiagnosisReport, df: pd.DataFrame, pii: dict[str, str]) -> dict[str, str]:
    """몇 가지 값만 반복되는 '이름·주소' 열은 분류 값일 수도 있다 — 기본은 가리고 빼되, 되돌릴 수 있게 한다.

    AI 는 값을 보지 못하므로, 값의 모양까지 개인정보 같으면 AI 가 풀지 못하고 사람만 풀 수 있다.
    아니라고 답한 뒤에 뜻을 사람 이름·주소로 고쳐 적었으면, 말없이 빼지 않고 꼭 다시 묻는다.
    """
    kept = {}
    for name, kind in pii.items():
        column = df[name].dropna() if name in df.columns and kind in ("이름", "주소") else pd.Series(dtype=object)
        values, distinct = column.head(20_000).unique()[:500], column.nunique()
        # 값의 모양까지 보고 개인정보로 짐작했거나, 사람의 이름이라고 적혀 있다 — 묻지 않고 빼 둔다
        by_values = (
            pii_kind("", values) == kind
            or (pii_kind(said(name), values) == kind and pii_kind(said(name), _PLAIN_WORDS) != kind)
            or looks_personal(name, kind, values)
        )
        sure = names_what(name) == "person" or by_values
        few = distinct <= 50 and distinct * 3 <= len(df)
        twice = f"pii:{name}" in r.again
        # 번호·이메일이 섞인 열은 되돌릴 수 없다
        if (
            distinct
            and (few or not sure or twice)
            and not any(mask_text(v) != v for v in map(str, column.unique()[:5000]))
        ):
            seen = f"값 {distinct:,}가지가 {'반복됩니다' if few else '적혀 있습니다'}"
            answer = r.ask(
                f"pii:{name}", f"'{name}' 은(는) 개인의 {kind}인가요?",
                f"{seen}. {kind}처럼 보여 가리고 분석에서 뺐습니다. 직급·지역·상품 같은 분류 값이면 알려 주세요.",
                [("personal", "네, 개인정보입니다(뺍니다)"), ("keep", "아니요, 분류 값입니다(분석에 씁니다)")],
                blocking=not sure or twice, default="personal" if sure and not twice else None,
                group="pii", column=shown(name),
                reason=f"{kind} · 값 {distinct:,}가지", safe="personal",
            )  # fmt: skip
            if answer == "keep":
                continue
        kept[name] = kind
    return kept


def ask_totals(r: DiagnosisReport, df: pd.DataFrame, info: dict[str, Any], plan: Plan) -> None:
    options = [
        ("drop", "합계 행입니다 — 빼고 분석합니다"),
        ("keep", "실제 자료입니다 — 그대로 둡니다"),
        (UNKNOWN, "모름 — 합계 행으로 보고 뺍니다"),
    ]
    total = info.get("total_rows") or []
    if total:
        answer = r.ask(
            "total_rows", "합계로 보이는 행을 뺄까요?",
            f"합계·소계·평균으로 보이는 행이 {len(total)}개 있습니다. 섞여 있으면 같은 값을 두 번 세게 됩니다.",
            options, blocking=True, default="drop", safe="drop", changes=("drop", UNKNOWN), backed=True, calc="drop",
        )  # fmt: skip
        plan["drop_totals"] = answer != "keep"
        r.find(
            2, "total_rows", "info" if answer != UNKNOWN else "strong", f"합계로 보이는 행 {len(total)}개가 있습니다."
        )
    hidden = row_checks.find_unlabeled_totals(clean_rows(df, info, {**plan, "drop_hidden_totals": False}))
    if hidden:
        answer = r.ask(
            "hidden_totals", "이름표 없는 합계 행이 맞나요?",
            f"바로 앞 행들을 더한 값과 똑같은 행이 {len(hidden)}개 있습니다.",
            options, blocking=True, default="drop", safe="drop", changes=("drop", UNKNOWN), backed=True, calc="drop",
        )  # fmt: skip
        plan["drop_hidden_totals"] = answer != "keep"
        r.find(2, "hidden_totals", "info", f"앞 행들의 합과 같은 행이 {len(hidden)}개 있습니다.")


def ask_test_rows(r: DiagnosisReport, table: pd.DataFrame, plan: Plan, pii: Collection[str] = ()) -> None:
    """시험 삼아 넣은 것으로 보이는 행을 뺄지 묻는다. 실제 기록인지는 만든 사람만 안다. pii: 값을 숨길 열."""
    found = find_test_rows(table)
    if not found:
        return
    n = len(found["rows"])
    where = list(found["where"].items())[:3]
    seen = ", ".join(f"'{shown(c)}'" + ("" if c in pii else f" = '{v}'") for c, v in where)
    answer = r.ask(
        "test_rows", f"시험 삼아 넣은 행인가요? ({n:,}행)",
        f"{seen} 처럼 적힌 행이 {n:,}개 있습니다. 시험으로 넣은 값이면 실제 기록과 섞여 결과를 흐립니다.",
        [("drop", "네, 시험으로 넣은 행입니다 — 빼고 분석합니다"),
         ("keep", "아니요, 실제 기록입니다 — 그대로 둡니다"),
         (UNKNOWN, "모름 — 그대로 둡니다")],
        blocking=True, unknown_ok="실제 기록으로 보고 그대로 둡니다.", changes=("drop",),
        for_person="실제 기록인지 시험 입력인지는 표를 만든 사람이 압니다.",
    )  # fmt: skip
    plan["drop_test_rows"] = answer == "drop"
    r.find(2, "test_rows", "info", f"시험 삼아 넣은 것으로 보이는 행 {n:,}개가 있습니다({seen}).")


def ask_reversals(r: DiagnosisReport, table: pd.DataFrame, plan: Plan, pii: Collection[str] = ()) -> None:
    """음수로 적은 취소·반품 행을 뺄지 묻는다. 그대로 두면 '마이너스 주문'을 배우고, 실제 값이면 빼면 안 된다."""
    found = find_reversals(table, r.answered("reversals"))
    if not found or set(found["columns"]) & set(pii):
        return
    n, columns = len(found["rows"]), found["columns"]
    names = names_of([shown(c) for c in columns])
    pairs = (
        f" 그 가운데 {found['paired']:,}건은 다른 칸이 같고 부호만 반대인 행이 따로 있습니다."
        if found["paired"]
        else ""
    )
    text = f"{names} 이(가) 음수인 행이 {n:,}개 있습니다.{pairs}"
    answer = r.ask(
        "reversals", f"음수로 적힌 {n:,}행은 취소·반품을 적은 행인가요?",
        f"{text} 취소나 반품을 적은 행이면 실제로 있었던 거래와 섞여 결과를 흐립니다.",
        [("drop", "네, 취소·반품을 적은 행입니다 — 빼고 분석합니다"),
         ("keep", "실제 값입니다 — 그대로 둡니다"),
         ("wrong", "잘못 적은 값입니다 — 그 칸을 빈 값으로 둡니다"),
         (UNKNOWN, "모름 — 그대로 둡니다")],
        blocking=True, unknown_ok="음수가 무엇인지 확인하지 못한 채 그대로 둡니다.", changes=("drop", "wrong"),
        for_person="음수를 무엇에 쓰는지는 표를 만든 사람이 압니다.",
    )  # fmt: skip
    plan["drop_reversals"] = columns if answer == "drop" else []
    plan["reversals"] = {"columns": columns, "answer": answer}
    after = "취소된 원래 행은 그대로 남아 있습니다. 그것까지 빼려면 원본에서 지워 올려 주세요." if pairs else ""
    level = "info" if answer in ("drop", "keep", "wrong") else "caution"
    r.find(2, "reversals", level, text, after, columns)


def ask_shifted_rows(
    r: DiagnosisReport, table: pd.DataFrame, info: dict[str, Any], plan: Plan, pii: Collection[str] = ()
) -> None:
    """칸이 옆으로 밀린 것으로 보이는 행을 뺄지 묻는다. 밀린 값은 다른 열의 값이라 그대로 배우면 안 된다.

    pii: 값을 보이지 않을 열 — 이름·연락처가 옆 열로 밀렸으면 어느 열인지만 말한다.
    """
    found = shifted_rows(table, info)
    if not found:
        return
    n, seen = len(found["rows"]), ""
    if found["where"]:
        column, value, home = found["where"]
        what = "값이" if {column, home} & set(pii) else f"값으로 보이는 '{value[:30]}' 이(가)"
        seen = f"예를 들어 '{shown(column)}' 칸에 '{shown(home)}' 의 {what} 있습니다. "
    answer = r.ask(
        "shifted_rows", f"칸이 옆으로 밀린 행인가요? ({n:,}행)",
        f"{seen}값 속의 쉼표에서 칸이 갈라지면 그 뒤의 값이 모두 옆 열로 밀립니다. "
        "그대로 두면 다른 열의 값을 배웁니다.",
        [("drop", "네, 밀린 행입니다 — 빼고 분석합니다"),
         ("keep", "아니요, 제대로 적힌 행입니다 — 그대로 둡니다"),
         (UNKNOWN, "모름 — 그대로 둡니다")],
        blocking=True, unknown_ok="밀린 행인지 확인하지 못한 채 그대로 둡니다.", changes=("drop",),
        for_person="원본 파일을 보아야 알 수 있습니다.",
    )  # fmt: skip
    plan["drop_shifted_rows"] = answer == "drop"
    level = "info" if answer in ("drop", "keep") else "caution"
    r.find(
        2, "shifted_rows", level,
        f"칸이 옆으로 밀린 것으로 보이는 행 {n:,}개가 있습니다. {seen}".strip(),
        "원본에서 그 줄의 쉼표를 확인해 고쳐 올리면 가장 정확합니다.",
    )  # fmt: skip


def ask_summary(r: DiagnosisReport) -> None:
    """요약 통계만 적힌 표로 보이지만 확실하지 않을 때 — 맞다고 하면 분석을 멈춘다."""
    answer = r.ask(
        "summary_table", "여러 건을 요약한 통계표인가요?",
        "평균·표준편차·최소·최대처럼 여러 건을 한 줄로 요약한 값으로 보입니다. 요약표로는 한 건씩 맞히는 예측을 "
        "배울 수 없습니다.",
        [("summary", "네, 요약한 통계표입니다"),
         ("records", "아니요, 한 줄이 한 대상(설비·매장 등)의 기록입니다"),
         (UNKNOWN, "모름 — 한 줄을 한 대상으로 보고 진행합니다")],
        blocking=True, unknown_ok="한 줄을 한 대상의 기록으로 보고 진행합니다.",
        for_person="한 줄이 무엇인지는 표를 만든 사람이 압니다.",
    )  # fmt: skip
    if answer == "summary":
        r.stop("요약 통계표입니다. 요약하기 전의 원자료 — 한 줄이 한 건인 표 — 를 올려 주세요.")


def ask_fill_down(r: DiagnosisReport, table: pd.DataFrame, plan: Plan) -> None:
    columns = row_checks.find_fill_down(table)
    if not columns:
        return
    answer = r.ask(
        f"fill:{columns[0]}", f"'{columns[0]}' 의 빈칸은 바로 위 칸과 같은 값인가요?",
        f"{names_of(columns)} 이(가) 묶음의 첫 줄에만 적혀 있습니다. 합친 칸을 풀면 이렇게 됩니다.",
        [("yes", "네, 위 칸과 같습니다 — 채워서 분석합니다"),
         ("no", "아니요, 정말 빈 값입니다"),
         (UNKNOWN, "모름")],
        blocking=True, default="yes", phase=PURPOSE, unknown_ok="빈 값 그대로 두고 진행합니다.",
    )  # fmt: skip
    if answer == "yes":
        plan["fill_down"] = columns


def ask_copies(r: DiagnosisReport, t: WorkingTable) -> np.ndarray:
    """복사된 행이 있는 표인지 묻는다. 대상의 반복을 볼 행(복사가 의심되면 하나씩만)을 돌려준다."""
    everything = np.arange(len(t.table))
    source = t.plan.get("source_column")
    skip = [c["name"] for c in t.columns if c["role"] in ("id", "unusable") or c["name"] == source]
    copies = find_copies(t.table, skip)
    if copies and not len(copies["rows"]) and skip:  # 값 종류가 적은 표라도 번호까지 같으면 복사다
        numbered = find_copies(t.table, [source] if source else [])
        if numbered and len(numbered["rows"]):
            copies, skip = numbered, [source] if source else []
    if not copies:
        return everything
    n, extra = len(t.table), len(copies["rows"])
    if not extra:
        if copies["by_chance"] >= 0.01 * n:
            r.find(
                2, "same_by_chance", "info",
                f"똑같은 행이 {copies['by_chance']:,}개 더 있지만({copies['by_chance'] / n:.1%}), 값 종류가 적어 "
                "우연히 겹친 것으로 보고 그대로 둡니다.",
            )  # fmt: skip
        return everything
    ids = [c for c in skip if t.by_name[c]["role"] == "id"]
    if not copies["near"]:
        what = f"{names_of(ids)} 만 다르고 나머지가 똑같은 행" if ids else "똑같은 행"
    elif not copies["same"]:
        what = "소수점 아래만 조금 다르고 나머지가 같은 행"
    else:
        what = "똑같거나 소수점 아래만 조금 다른 행"
    r.find(
        2, "copies", "strong" if extra >= HOLD_COPIES * n else "caution",
        f"{what}이 {extra:,}개 더 있습니다(전체 {n:,}행의 {extra / n:.1%}).",
    )  # fmt: skip
    choice = r.ask(
        "copies", "같은 내용의 행이 또 있습니다. 실제로 따로 일어난 일인가요?",
        f"{what}이 {extra:,}개 더 있어, 하나씩만 남기면 {n:,}행이 {n - extra:,}행이 됩니다. "
        "복사된 행이면 이미 본 답을 다시 맞히게 되어 점수가 실제보다 높게 나옵니다.",
        [("keep", "네, 모두 따로 일어난 일입니다"),
         ("dedupe", "아니요, 하나만 남기고 분석합니다"),
         (UNKNOWN, "모름")],
        blocking=extra >= MANY_COPIES * n, default=None if extra >= MANY_COPIES * n else "keep",
        unknown_ok=None if extra >= HOLD_COPIES * n else "그대로 두고 진행합니다.", changes=("dedupe",),
        for_person="복사된 행이면 분석할 수 없을 만큼 자료가 적어지는 일이라" if n - extra < MIN_ROWS else "",
        assumed="같은 내용의 행은 따로 일어난 일로 보고 그대로 두었습니다.",
    )  # fmt: skip
    t.plan["dedupe"], t.plan["copy_ignore"] = choice == "dedupe", skip
    if choice == "keep":
        return everything
    if choice != "dedupe" and n - extra < MIN_ROWS:
        r.find(
            2, "copies_small", "strong",
            f"하나만 남기면 {n - extra}행이라 분석할 수 없습니다(최소 {MIN_ROWS}행).",
        )  # fmt: skip
    return np.delete(everything, copies["rows"])


def ask_context(r: DiagnosisReport, understanding: str) -> None:
    if understanding:
        r.ask(
            "understanding", "AI 가 이 자료를 바르게 이해했나요?", understanding,
            [("right", "네, 맞습니다"), ("wrong", "아니요 — 이 설명은 뒤 단계에서 쓰지 않습니다")],
            blocking=False, default="right", by_target=True,
        )  # fmt: skip
    answer = r.ask(
        "collection", "이 자료는 어떻게 모았나요?",
        "일부만 골라 모은 자료라면 결과를 전체에 그대로 쓸 수 없습니다.",
        [("all", "전체이거나 무작위로 뽑았습니다"), ("part", "조건에 맞는 일부만 모았습니다"), (UNKNOWN, "모름")],
        blocking=False, default=UNKNOWN,
    )  # fmt: skip
    if answer == "part":
        r.find(6, "partial", "caution", "일부만 골라 모은 자료라, 결과는 같은 조건의 대상에만 쓸 수 있습니다.")
    elif answer == UNKNOWN:
        r.assumptions.append("자료를 모은 방식을 확인하지 못했습니다.")
