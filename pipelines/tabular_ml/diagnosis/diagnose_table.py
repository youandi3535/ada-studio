"""표 하나를 8단계로 검사하고, 사람에게 물을 질문과 답을 모아 판정한다 — 통과 · 주의 · 보류 · 거절.

기준은 모두 이 파일과 ``target_checks.py``·``leak_checks.py`` 의 상수에 있다.
에이전트는 질문·주의를 더할 수는 있어도 기준을 낮출 수 없다.

- 거절: 답을 바꿔도 분석할 수 없는 자료 (행 100 미만, 입력 열 0개, 쓸 수 있는 타깃 0개)
- 보류: 답에 따라 결과가 뒤집히는 질문이 남아 있음, 또는 에이전트가 조사를 마치지 못함
- 주의: 분석할 수 있지만 결과를 조심해서 읽어야 함
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from ada.security.pii_masking import mask_text
from pipelines.tabular_ml.diagnosis import row_checks
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import clean_rows, clean_values, drop_copies
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns, has_decimals
from pipelines.tabular_ml.diagnosis.target_checks import (
    MIN_PER_CLASS,
    MIN_ROWS,
    check_target,
    guess_target,
    look_for_leak,
    target_problem,
    target_type,
)

VERDICT_LABEL = {"pass": "통과", "caution": "주의", "hold": "보류", "reject": "거절"}
UNKNOWN = "unknown"


class _Report:
    """찾은 것과 물어볼 것을 모은다."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.findings: list[dict[str, Any]] = []
        self.questions: list[dict[str, Any]] = []
        self.assumptions: list[str] = []
        self.holds: list[str] = []
        self.rejects: list[str] = []

    def find(self, step: int, code: str, level: str, text: str, fix: str = "", columns: Iterable[str] = ()) -> None:
        """level: info | caution | strong | hold | reject."""
        self.findings.append(
            {"step": step, "code": code, "level": level, "text": text, "fix": fix, "columns": [str(c) for c in columns]}
        )
        if level == "reject":
            self.rejects.append(text)

    def ask(
        self,
        qid: str,
        title: str,
        why: str,
        options: list[tuple[str, str]],
        *,
        blocking: bool,
        default: Any = None,
        kind: str = "single",
        unknown_ok: str | None = None,
        assumed: str = "",
        by_target: bool = False,
        group: str = "",
        column: str = "",
        reason: str = "",
    ) -> Any:
        """질문을 등록하고 지금 답(없으면 기본값)을 돌려준다.

        blocking 질문은 답이 없거나 '모름'이면 보류다. unknown_ok 를 주면 '모름'일 때 그 가정으로 진행하고 기록한다.
        assumed: 사람이 손대지 않으면 기본값으로 진행하며 남길 가정. 화면은 이런 기본값을 사람의 답으로 보내지 않는다.
        by_target: 예측할 열에 달린 질문이라, 예측할 열이 바뀌면 다시 묻는다.
        group·column·reason: 화면이 같은 종류의 질문을 한 쪽에 모아 열 이름과 이유만 짧게 보일 때 쓴다.
        """
        values = [v for v, _ in options]
        raw = self.answers.get(qid)
        if kind == "multi":
            answer = [v for v in raw if v in values] if isinstance(raw, list) else None
        else:
            answer = raw if raw in values else None
        self.questions.append(
            {
                "id": qid, "title": title, "why": why, "kind": kind, "blocking": blocking, "default": default,
                "options": [{"value": v, "label": label} for v, label in options], "answer": answer,
                "assumed": assumed, "by_target": by_target, "group": group, "column": column, "reason": reason,
            }
        )  # fmt: skip
        if answer == UNKNOWN and unknown_ok:
            self.assumptions.append(f"{title} → 모름. {unknown_ok}")
        elif blocking and answer in (None, UNKNOWN):
            self.holds.append(title)
        elif answer is None and assumed:
            self.assumptions.append(assumed)
        return answer if answer is not None else default


def diagnose(
    df: pd.DataFrame,
    info: dict[str, Any],
    *,
    answers: dict[str, Any] | None = None,
    target: str | None = None,
    pii: dict[str, str] | None = None,
    extra_questions: Iterable[dict[str, Any]] = (),
    extra_cautions: Iterable[dict[str, Any]] = (),
    understanding: str = "",
    agent_done: bool = True,
    memo: dict[Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """표 하나를 8단계로 진단한다. 같은 입력이면 항상 같은 결과를 낸다(난수 고정).

    extra_questions: 에이전트가 사람에게 묻기로 한 것 {"column", "doubt", "why"}. doubt 는 ``DOUBTS`` 의 키.
    understanding: 에이전트가 이해한 자료 설명. 사람이 맞는지 확인한다.
    """
    r = _Report(dict(answers or {}))
    pii = _ask_names(r, df, dict(pii or {}))
    plan: dict[str, Any] = {"sheet": info.get("sheet")}
    _step_read(r, info)

    # ② 표 구조 — 합계·설명 줄
    rows_raw = len(df)
    _ask_totals(r, df, info, plan)
    table = clean_rows(df, info, plan)
    if info.get("note_rows"):
        r.find(2, "note_rows", "info", f"표 아래 설명 줄 {len(info['note_rows'])}개를 뺐습니다.")

    # ④ 열 이해 (날짜 순서·무응답 코드·단위는 답에 따라 다시 해석)
    work, columns = describe_columns(table, info, _date_orders(r))
    _ask_columns(r, [c for c in columns if c["name"] not in pii], plan)
    if plan["missing_codes"]:
        table = clean_values(table, plan)
        work, columns = describe_columns(table, info, plan["date_order"])
    by_name = {c["name"]: c for c in columns}
    for c in pii:
        if c in by_name:
            by_name[c]["pii"] = pii[c]
    if pii:
        r.find(
            3, "pii", "info",
            f"개인정보로 보이는 열 {len(pii)}개({', '.join(f'{c}: {k}' for c, k in pii.items())})는 "
            "가렸고, 학습에서도 뺍니다.",
            columns=pii,
        )  # fmt: skip
    plan["id_columns"] = [c["name"] for c in columns if c["role"] == "id"]

    # ② 표 구조 — 복제·대상 반복·격자·연도 열
    basis = work  # 대상 반복을 볼 표 — 복제가 의심되면 하나씩만 남긴 표
    copies = row_checks.find_copies(work, [c["name"] for c in columns if c["role"] not in ("id", "unusable")])
    if copies:
        choice = r.ask(
            "copies",
            "같은 행이 여러 번 들어 있습니다. 실제로 따로 일어난 일인가요?",
            f"{copies['rows']:,}행 가운데 서로 다른 행은 "
            f"{copies['distinct']:,}개뿐입니다. 복사된 행이면 점수가 실제보다 높게 나옵니다.",
            [
                ("keep", "네, 모두 따로 일어난 일입니다"),
                ("dedupe", "아니요, 하나만 남기고 분석합니다"),
                (UNKNOWN, "모름"),
            ],
            blocking=True,
        )
        r.find(
            2,
            "copies",
            "strong",
            f"똑같은 행이 많습니다(서로 다른 행 {copies['distinct']:,} / 전체 {copies['rows']:,}).",
        )
        plan["dedupe"] = choice == "dedupe"
        if choice != "keep":
            basis = unique = drop_copies(work, plan)
            if plan["dedupe"]:
                table = drop_copies(table, plan)
                work, columns = describe_columns(table, info, plan["date_order"])
                by_name, basis = {c["name"]: c for c in columns}, work
            elif len(unique) < MIN_ROWS:
                r.find(
                    2,
                    "copies_small",
                    "strong",
                    f"하나만 남기면 {len(unique)}행이라 분석할 수 없습니다(최소 {MIN_ROWS}행).",
                )

    # ⑦ 타깃 정하기
    n = len(work)
    can_be_target = [
        c["name"] for c in columns
        if c["role"] == "input" and c["name"] not in pii and target_problem(work[c["name"]]) is None
    ]  # fmt: skip
    wanted = r.answers.get("target") or target
    aim = wanted if wanted in by_name else guess_target(columns, [c for c in can_be_target if c not in plan["exclude"]])
    late: dict[str, str] = {}  # 에이전트가 '예측할 때는 모르는 값'으로 본 열과 이유
    for q in extra_questions:
        _ask_extra(r, q, plan, by_name, aim, late)
    usable = [c for c in can_be_target if c not in plan["exclude"]]
    chosen = _ask_target(r, columns, usable, wanted)

    inputs = [
        c["name"] for c in columns
        if c["role"] in ("input", "date") and c["name"] != chosen
        and c["name"] not in pii and c["name"] not in plan["exclude"]
    ]  # fmt: skip
    if n < MIN_ROWS:
        r.find(
            8, "few_rows", "reject", f"분석할 행이 {n}개뿐입니다(최소 {MIN_ROWS}개).", "행을 더 모아 다시 올려 주세요."
        )
    if not inputs:
        r.find(8, "no_inputs", "reject", "예측에 쓸 수 있는 열이 하나도 없습니다(빈 열·한 값뿐인 열·번호 열 제외).")
    if not usable and n >= MIN_ROWS:  # 행이 모자라면 그 이유 하나만 말한다
        r.find(
            8,
            "no_target",
            "reject",
            "예측할 값으로 쓸 수 있는 열이 하나도 없습니다.",
            "정답이 든 열을 넣어 다시 올려 주세요.",
        )

    _ask_row_unit(r, basis, columns, chosen, plan)
    _quality_findings(r, columns)
    result = None
    if chosen and chosen in by_name and n >= MIN_ROWS:
        inputs, result = _step_target(r, work, columns, chosen, inputs, plan, memo, late)
    if n >= MIN_ROWS:
        ratio = 50 if result and result["type"] == "regression" else 10
        if n < 500:
            r.find(8, "rows_small", "strong", f"{n}행이라 결과가 크게 흔들릴 수 있습니다(1,000행 이상 권장).")
        elif n < 1000:
            r.find(8, "rows_small", "caution", f"{n}행이라 결과가 흔들릴 수 있습니다(1,000행 이상 권장).")
        if inputs and n < ratio * len(inputs):
            r.find(
                8, "wide", "caution", f"열 {len(inputs)}개에 비해 행이 적습니다({ratio * len(inputs):,}행 이상 권장)."
            )

    if not r.rejects:
        _ask_context(r, understanding)
    for c in extra_cautions:
        r.find(int(c.get("step", 4)), "agent", "caution", f"AI 의견: {c['text']}", "", c.get("columns") or ())

    if not agent_done:
        r.holds.append("AI 진단을 마치지 못했습니다. 1단계는 AI 진단을 꼭 거쳐야 합니다.")

    plan["target"] = chosen
    plan["exclude"] = sorted({*plan["exclude"], *(c for c in pii if c != chosen and c in by_name)})
    level = (
        "reject" if r.rejects
        else "hold" if r.holds
        else "caution" if any(f["level"] in ("caution", "strong") for f in r.findings)
        else "pass"
    )  # fmt: skip
    for c in columns:
        if c["name"] in pii:  # 실제 값이 드러나는 것은 저장하지도, 화면에 보내지도 않는다
            for key in ("top", "stats", "sentinels"):
                c.pop(key, None)
            c["issues"] = [i for i in c["issues"] if i["code"] != "label_variants"]
        c.pop("read", None)
    return {
        "verdict": {"level": level, "label": VERDICT_LABEL[level], "reasons": r.rejects or r.holds},
        "table": {
            "rows": n, "cols": len(columns), "rows_raw": rows_raw, "format": info.get("format"),
            "encoding": info.get("encoding"), "delimiter": info.get("delimiter"), "header_row": info.get("header_row"),
            "sheet": info.get("sheet"), "sheets": info.get("sheets") or [],
        },
        "columns": columns,
        "target": result or ({"name": chosen} if chosen else None),
        "target_options": usable,
        "inputs": inputs,
        "findings": r.findings,
        "questions": r.questions,
        "pii": pii,
        "answers": {q["id"]: q["answer"] for q in r.questions if q["answer"] is not None},
        "assumptions": r.assumptions,
        "plan": plan,
    }  # fmt: skip


# ---------------------------------------------------------------------------
# 단계별
# ---------------------------------------------------------------------------
def _step_read(r: _Report, info: dict[str, Any]) -> None:
    """① 읽기 — 해석한 내역을 공개한다."""
    sheets = [s for s in info.get("sheets") or [] if s["rows"] > 1 and s["cols"] > 1]
    if len(sheets) > 1:
        size = sorted((s["rows"] * s["cols"] for s in sheets), reverse=True)
        r.ask(
            "sheet",
            "어느 시트를 분석할까요?",
            f"시트가 {len(sheets)}개 있습니다. 지금은 가장 큰 '{info.get('sheet')}' 시트를 읽었습니다.",
            [(s["name"], f"{s['name']} ({s['rows']:,}행 x {s['cols']}열)") for s in sheets],
            blocking=size[1] >= 0.2 * size[0],
            default=info.get("sheet"),
        )
    if info.get("truncated"):
        r.find(1, "truncated", "strong", info["truncated"], "원본에서 다시 내려받거나 CSV 로 저장해 올려 주세요.")
    if len(info.get("members") or []) > 1:
        r.find(
            1,
            "members",
            "caution",
            f"압축 파일 안의 표 {len(info['members'])}개 중 가장 큰 '{info['member']}'만 읽었습니다.",
        )
    if info.get("ragged_rows"):
        r.find(
            1,
            "ragged",
            "caution",
            f"칸 수가 맞지 않는 줄 {info['ragged_rows']:,}개를 빈칸으로 채우거나 잘라 맞췄습니다.",
        )
    if "추정" in str(info.get("encoding")) or "깨짐" in str(info.get("encoding")):
        r.find(
            1,
            "encoding",
            "caution",
            f"글자 방식이 확실하지 않아 {info['encoding']}로 읽었습니다. 글자가 깨졌는지 확인해 주세요.",
        )
    if info.get("skipped_lines"):
        r.find(1, "skipped", "info", f"제목 위 설명 줄 {len(info['skipped_lines'])}개를 건너뛰었습니다.")
    if info.get("header_row", 1) is None:
        r.find(1, "no_header", "caution", "제목 줄이 없어 열 이름을 '열1, 열2 …'로 붙였습니다.")
    if info.get("header_row", 1) is None and info.get("header_maybe"):
        r.find(
            1, "header_maybe", "caution",
            f"첫 줄({info['header_maybe']})을 자료의 첫 행으로 읽었습니다. 숫자로 된 열 이름이라면 "
            "첫 줄을 글자로 바꿔 다시 올려 주세요.",
        )  # fmt: skip
    if info.get("header_guess"):
        r.find(
            1, "header_guess", "caution",
            f"첫 줄({info['header_guess']})을 숫자로 된 열 이름으로 "
            "보고 읽었습니다. 자료의 첫 행이라면 제목 줄을 넣어 다시 올려 주세요.",
        )  # fmt: skip
    if info.get("unit_row"):
        r.find(1, "unit_row", "info", f"제목 아래 단위 줄({info['unit_row']})은 자료에서 뺐습니다.")
    if info.get("merged_cells"):
        r.find(
            1,
            "merged",
            "info",
            f"세로로 합쳐진 칸 {info['merged_cells']:,}곳은 아래 칸까지 같은 값으로 채워 읽었습니다.",
        )
    if info.get("merged_numbers"):
        r.find(
            1, "merged_numbers", "caution",
            f"합쳐진 칸 {info['merged_numbers']:,}곳은 숫자입니다. "
            "여러 행의 합계를 한 칸에 적은 것이면 값이 행마다 반복돼 실제보다 커집니다.",
            "합계라면 행별 값으로 나눠 적어 다시 올려 주세요.",
        )  # fmt: skip
    if info.get("renamed_columns"):
        r.find(
            1, "renamed", "info", f"이름이 겹치거나 비어 있는 열 {len(info['renamed_columns'])}개의 이름을 바꿨습니다."
        )
    blank = [f"{info[k]}개 {label}" for k, label in (("blank_rows", "줄"), ("blank_columns", "열")) if info.get(k)]
    if blank:
        r.find(1, "blank", "info", f"완전히 빈 {', '.join(blank)}을 뺐습니다.")

    notes = info.get("columns") or {}
    for code, level, text in (
        ("hidden_missing", "info", "빈 값 표시('-', 'NA' 등)를 빈 값으로 읽었습니다"),
        ("maybe_missing", "caution", "'없음·모름' 같은 글자를 빈 값이 아닌 실제 값으로 두었습니다"),
        ("thousands", "info", "쉼표가 든 숫자(1,234)를 숫자로 읽었습니다"),
        ("unit", "info", "같은 단위가 붙은 값에서 단위를 떼고 숫자로 읽었습니다"),
        ("decimal_comma", "caution", "쉼표를 소수점으로 읽었습니다(3,14 → 3.14)"),
        ("leading_zero", "info", "0으로 시작하는 값은 번호로 보고 글자로 두었습니다"),
        ("paren_negative", "caution", "괄호 친 숫자를 음수로 읽었습니다((1,000) → -1000)"),
        ("code_like", "info", "'10E0' 같은 값은 번호로 보고 글자로 두었습니다"),
        ("long_number", "info", "16자리 이상 긴 번호는 글자로 두었습니다"),
        ("nested", "caution", "한 칸에 목록이 들어 있어 글자로 두었습니다"),
    ):
        cols = [c for c, note in notes.items() if note.get(code)]
        if cols:
            r.find(1, code, level, f"{text}: {_names(cols)}", columns=cols)


def _ask_totals(r: _Report, df: pd.DataFrame, info: dict[str, Any], plan: dict[str, Any]) -> None:
    options = [
        ("drop", "합계 행입니다 — 빼고 분석합니다"),
        ("keep", "실제 자료입니다 — 그대로 둡니다"),
        (UNKNOWN, "모름"),
    ]
    total = info.get("total_rows") or []
    if total:
        answer = r.ask(
            "total_rows", "합계로 보이는 행을 뺄까요?",
            f"'합계·소계·total' 이 적힌 행이 {len(total)}개 있습니다. 섞여 있으면 같은 값을 두 번 세게 됩니다.",
            options, blocking=True, default="drop",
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
            options, blocking=True, default="drop",
        )  # fmt: skip
        plan["drop_hidden_totals"] = answer != "keep"
        r.find(2, "hidden_totals", "info", f"앞 행들의 합과 같은 행이 {len(hidden)}개 있습니다.")


def _date_orders(r: _Report) -> dict[str, str]:
    return {k.split(":", 1)[1]: v for k, v in r.answers.items() if k.startswith("dateorder:") and v in ("mdy", "dmy")}


def _ask_names(r: _Report, df: pd.DataFrame, pii: dict[str, str]) -> dict[str, str]:
    """몇 가지 값만 반복되는 '이름·주소' 열은 분류 값일 수도 있다 — 기본은 가리고 빼되, 사람이 되돌릴 수 있게 한다."""
    kept = {}
    for name, kind in pii.items():
        distinct = df[name].nunique() if kind in ("이름", "주소") and name in df.columns else 0
        # 번호·이메일이 섞인 열은 되돌릴 수 없다
        mixed = 0 < distinct <= 50 and any(mask_text(v) != v for v in map(str, df[name].dropna().unique()))
        if 0 < distinct <= 50 and distinct * 3 <= len(df) and not mixed:
            answer = r.ask(
                f"pii:{name}", f"'{name}' 은(는) 개인의 {kind}인가요?",
                f"값 {distinct}가지가 반복됩니다. {kind}처럼 보여 "
                "가리고 분석에서 뺐습니다. 직급·지역 같은 분류 값이면 알려 주세요.",
                [("personal", "네, 개인정보입니다(뺍니다)"), ("keep", "아니요, 분류 값입니다(분석에 씁니다)")],
                blocking=False, default="personal",
            )  # fmt: skip
            if answer == "keep":
                continue
        kept[name] = kind
    return kept


def _ask_columns(r: _Report, columns: list[dict[str, Any]], plan: dict[str, Any]) -> None:
    """날짜 순서·섞인 단위·무응답 코드."""
    exclude: set[str] = set()
    missing: dict[str, list[float]] = {}
    same_code: dict[float, list[str]] = {}
    for c in columns:
        for v in (c.get("sentinels") or []) if c["role"] == "input" else []:
            same_code.setdefault(v, []).append(c["name"])
    for v, names in same_code.items():
        if len(names) > 3:
            answer = r.ask(
                f"codes:{v:g}", f"열 {len(names)}개에 나오는 {v:g} 은(는) 실제 값인가요, '무응답' 표시인가요?",
                f"{_names(names)} 에서 다른 값과 떨어져 {v:g} "
                "만 반복됩니다. 무응답인데 숫자로 쓰면 평균과 관계가 틀어집니다.",
                [("missing", "모두 무응답·해당 없음 표시입니다"), ("real", "모두 실제 값입니다"), (UNKNOWN, "모름")],
                blocking=True, unknown_ok="빈 값으로 보고 진행합니다.",
            )  # fmt: skip
            if answer in ("missing", UNKNOWN):
                for name in names:
                    missing.setdefault(name, []).append(v)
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
        if c["role"] == "input":
            for v in c.get("sentinels") or []:
                if len(same_code[v]) > 3:  # 설문처럼 여러 열이 같은 표시를 쓰면 한 번만 묻는다
                    continue
                answer = r.ask(
                    f"code:{name}={v:g}", f"'{name}' 의 {v:g} 은(는) 실제 값인가요, '무응답' 표시인가요?",
                    f"다른 값과 떨어져 {v:g} 만 반복됩니다. 무응답인데 숫자로 쓰면 평균과 관계가 틀어집니다.",
                    [("missing", "무응답·해당 없음 표시입니다"), ("real", "실제 값입니다"), (UNKNOWN, "모름")],
                    blocking=True, unknown_ok="빈 값으로 보고 진행합니다.",
                )  # fmt: skip
                if answer in ("missing", UNKNOWN):
                    missing.setdefault(name, []).append(v)
    plan.update(exclude=exclude, missing_codes=missing, date_order=_date_orders(r))


def _ask_target(r: _Report, columns: list[dict[str, Any]], usable: list[str], wanted: str | None) -> str | None:
    """예측할 열을 정한다. 못 정하거나 쓸 수 없는 열이면 사람에게 묻는다."""
    names = {c["name"] for c in columns}
    picked = wanted if wanted in names else guess_target(columns, usable)
    options = [(c, c) for c in usable]
    if picked and picked not in usable:
        options.insert(0, (picked, f"{picked} (지금은 쓸 수 없음)"))
    if usable:
        r.answers["target"] = r.answers.get("target") if r.answers.get("target") in names else None
        good = picked in usable
        r.ask(
            "target", "무엇을 예측할까요?",
            "이 열의 값을 나머지 열로 맞히는 것이 분석의 목표가 됩니다."
            if good else "예측할 열을 확실히 정하지 못했습니다. 직접 골라 주세요." if not picked
            else f"'{picked}' 은(는) 예측할 값으로 쓸 수 없습니다. 다른 열을 골라 주세요.",
            options, blocking=not good, default=picked if good else None, kind="target",
        )  # fmt: skip
        if not good:
            r.questions[-1]["answer"] = None  # 쓸 수 없는 열을 고른 답은 답으로 치지 않고 다시 묻는다
            if "무엇을 예측할까요?" not in r.holds:
                r.holds.append("무엇을 예측할까요?")
    return picked


def _ask_row_unit(
    r: _Report, work: pd.DataFrame, columns: list[dict[str, Any]], target: str | None, plan: dict[str, Any]
) -> None:
    """한 행의 뜻 — 대상 반복, 집계표, 펼쳐진 연도."""
    role = {c["name"]: c for c in columns}
    entities = row_checks.find_entities(work, columns, target)
    hidden = None if entities else row_checks.find_hidden_entity(work, columns, target)
    if hidden:
        r.find(
            2, "hidden_entity", "strong",
            f"{_names(hidden['columns'])} 값이 몇 행씩 함께 "
            f"이어집니다({hidden['runs']:,}묶음). 같은 대상을 여러 번 적은 기록일 수 있습니다.",
            columns=hidden["columns"],
        )  # fmt: skip
        answer = r.ask(
            "hidden_entity", "이어진 행들이 같은 사람·설비의 반복 기록인가요?",
            "그렇다면 대상을 구별하는 번호 열이 있어야 바르게 평가할 수 있습니다.",
            [("separate", "아니요, 행마다 다른 대상입니다"),
             ("repeated", "네, 같은 대상의 반복 기록입니다"),
             (UNKNOWN, "모름")],
            blocking=True,
        )  # fmt: skip
        if answer == "repeated":
            r.holds.append("대상을 구별하는 번호 열을 넣어 다시 올려 주세요.")
    for e in entities:
        name, count = e["column"], e["count"]
        r.find(
            2,
            "entity",
            "caution",
            f"같은 '{name}' 값이 여러 행에 반복됩니다({count:,}가지, 전체 {len(work):,}행).",
            columns=[name],
        )
        answer = r.ask(
            f"entity:{name}",
            f"'{name}' 은(는) 무엇인가요?" if e["named"] or role[name]["kind"] != "number"
            else f"'{name}' 값이 같은 행은 같은 대상의 기록인가요?",
            "같은 사람·설비의 기록이 여러 행이면, 그 대상을 외워서 맞힌 점수가 실력처럼 보입니다.",
            [
                ("group", "소속이나 분류입니다 (지점·지역·제품군 등)"),
                ("new", "기록이 반복되는 대상이고, 처음 보는 대상을 예측합니다"),
                ("same", "기록이 반복되는 대상이고, 이미 아는 대상의 앞날을 예측합니다"),
                (UNKNOWN, "모름"),
            ],
            blocking=e["sure"], default=None if e["sure"] else "group",
            assumed=f"'{name}' 은(는) 소속이나 분류로 보았습니다.",
        )  # fmt: skip
        if target and (work.groupby(name)[target].nunique() <= 1).mean() >= 0.99:
            r.find(
                7, "target_per_entity", "strong",
                f"'{target}' 값이 '{name}' 마다 하나로 "
                "정해져 있습니다. 실제 사례 수는 행 수보다 적습니다.", columns=[name],
            )  # fmt: skip
        if answer in ("new", "same"):
            plan["group_column"], plan["group_purpose"] = name, answer
        if answer == "new":
            small = count < MIN_ROWS
            if (
                not small
                and target
                and role[target]["role"] == "input"
                and target_type(work[target]) == "classification"
            ):
                per_class = work.groupby(target)[name].nunique()
                small = int((per_class >= MIN_PER_CLASS).sum()) < 2
            if small:
                text = f"서로 다른 '{name}' 이(가) {count:,}개라, 처음 보는 대상을 예측하기에 부족합니다."
                r.holds.append(text)
                r.find(
                    2,
                    "entity_few",
                    "hold",
                    text,
                    f"대상을 {MIN_ROWS}개 이상, 종류마다 {MIN_PER_CLASS}개 이상 모아 주세요.",
                    [name],
                )
    grid = row_checks.find_grid(work, columns, target)
    if grid:
        answer = r.ask(
            "grid", f"'{grid[0]}' x '{grid[1]}' 로 정리한 집계표인가요?",
            "두 항목의 모든 조합이 한 번씩만 나옵니다. 합계·평균을 모은 표라면 개별 건의 예측에는 쓸 수 없습니다.",
            [
                ("unit", "집계 단위 그대로 예측합니다 (예: 지역·월 매출 예측)"),
                ("records", "집계표가 아니라 실제 기록입니다"),
                (UNKNOWN, "모름"),
            ],
            blocking=True,
        )  # fmt: skip
        r.find(
            2,
            "grid",
            "caution" if answer != "records" else "info",
            f"'{grid[0]}' 과 '{grid[1]}' 의 모든 조합이 한 번씩 나옵니다.",
        )
    years = row_checks.find_year_columns(columns)
    if years:
        answer = r.ask(
            "wide_years", "연도가 열로 펼쳐져 있습니다. 이대로 분석할까요?",
            f"{_names(years)} 열은 같은 값을 해마다 적은 것으로 보입니다.",
            [("keep", "네, 지난 연도들로 다른 열을 예측합니다"),
             ("reshape", "아니요, 한 행에 한 해씩 바꿔 다시 올리겠습니다"),
             (UNKNOWN, "모름")],
            blocking=True,
        )  # fmt: skip
        r.find(2, "wide_years", "caution", f"연도가 열로 펼쳐져 있습니다({_names(years)}).")
        if answer == "reshape":
            r.holds.append("연도 열을 행으로 바꿔 다시 올려 주세요.")


def _quality_findings(r: _Report, columns: list[dict[str, Any]]) -> None:
    """⑤ 품질 — 같은 문제끼리 묶어 한 줄로."""
    labels = {
        "empty": ("info", "값이 하나도 없는 열은 쓰지 않습니다"),
        "constant": ("info", "값이 한 가지뿐인 열은 쓰지 않습니다"),
        "near_constant": ("info", "거의 한 값으로만 채워진 열입니다"),
        "missing_high": ("caution", "절반 이상이 빈 값입니다"),
        "missing": ("info", "빈 값이 5% 이상입니다"),
        "mixed_values": ("caution", "숫자 열에 섞인 글자를 빈 값으로 읽었습니다"),
        "mixed_types": ("caution", "숫자와 글자가 섞여 글자로 두었습니다"),
        "infinite": ("caution", "무한대 값이 있습니다"),
        "outliers": ("info", "다른 값과 크게 떨어진 값이 있습니다"),
        "impossible": ("caution", "있을 수 없는 값이 있습니다"),
        "label_variants": ("caution", "같은 뜻으로 보이는 표기가 나뉘어 있습니다"),
        "high_cardinality": ("info", "값 종류가 매우 많습니다"),
    }
    hits: dict[str, list[str]] = {}
    for c in columns:
        for issue in c["issues"]:
            hits.setdefault(issue["code"], []).append(c["name"])
    for code, (level, text) in labels.items():
        if code in hits:
            r.find(5, code, level, f"{text}: {_names(hits[code])}", columns=hits[code])


def _step_target(
    r: _Report,
    work: pd.DataFrame,
    columns: list[dict[str, Any]],
    target: str,
    inputs: list[str],
    plan: dict[str, Any],
    memo: dict[Any, dict[str, Any]] | None,
    late: dict[str, str],
) -> tuple[list[str], dict[str, Any]]:
    """⑦ 타깃 점검과 누수 질문. (답을 반영한 입력 열, 결과)."""
    ids = [c["name"] for c in columns if c["role"] == "id" and c["name"] != target]
    guessed = target_type(work[target])
    y = work[target]
    # 숫자로 적힌 타깃은 값만으로 종류인지 크기인지 알 수 없다. 정수이고 50가지 이하면 '크기'로 짐작했어도 묻는다
    few_integers = not has_decimals(y.dropna()) and y.nunique() <= 50
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 2 and (guessed == "classification" or few_integers):
        kind = r.ask(
            "target_kind", f"'{target}' 의 숫자는 종류인가요, 크기인가요?",
            "1·2·3 이 등급 이름이면 '종류 맞히기', 많고 적음이면 '숫자 맞히기'로 분석합니다.",
            [("classification", "종류입니다"), ("regression", "크기입니다")], blocking=False, default=guessed,
            by_target=True,
            assumed=f"'{target}' 의 숫자는 {'종류' if guessed == 'classification' else '크기'}로 보았습니다.",
        )  # fmt: skip
    else:
        kind = guessed

    kept, drop, out = _ask_leaks(r, work, target, inputs, ids, kind, memo, late)
    rare = out.pop("rare_all", [])  # 빼는 데는 전부, 화면에는 앞의 몇 개만
    if inputs:
        r.ask(
            "future_cols", "예측하는 시점에는 아직 모르는 열이 더 있나요?",
            "결과가 나온 뒤에야 적히는 열(해지 사유, 처리 결과 등)을 고르면 분석에서 뺍니다.",
            [(c, c) for c in inputs], blocking=False, default=[], kind="multi", by_target=True,
            assumed="따로 고르지 않은 열은 모두 예측하는 시점에 알 수 있는 값으로 보았습니다.",
        )  # fmt: skip
    plan["exclude"] |= drop
    if drop:
        r.find(7, "excluded", "info", f"예측 시점에 알 수 없어 뺀 열: {_names(sorted(drop))}", columns=drop)
    if inputs and not kept:
        r.find(8, "no_inputs", "reject", "뺄 열을 빼고 나니 예측에 쓸 열이 없습니다.")

    if out["problem"]:
        r.find(7, "target_bad", "strong", f"'{target}': {out['problem']}", columns=[target])
        return kept, out
    if out["missing"]:
        r.find(
            7, "target_missing", "info", f"'{target}' 값이 빈 {out['missing']:,}행은 학습에서 뺍니다.", columns=[target]
        )
    if kind == "classification":
        smallest = out["smallest_class"]
        if smallest < 50:
            r.find(7, "small_class", "strong", f"가장 적은 종류가 {smallest}건뿐이라 그 종류의 점수는 믿기 어렵습니다.")
        elif smallest < 100:
            r.find(
                7, "small_class", "caution", f"가장 적은 종류가 {smallest}건이라 그 종류의 점수가 흔들릴 수 있습니다."
            )
        if out["rare_classes"]:
            answer = r.ask(
                "rare", f"{MIN_PER_CLASS}건도 안 되는 드문 종류를 어떻게 할까요?",
                f"{_names(out['rare_classes'])} 은(는) 너무 적어 배우고 확인하기 어렵습니다.",
                [("drop", "그 행을 빼고 분석합니다"), ("keep", "그대로 둡니다")], blocking=False, default="drop",
                by_target=True,
            )  # fmt: skip
            if answer == "drop":
                plan["drop_classes"] = rare
    order = out["order"]
    if order["ordered"]:
        by = f"'{order['by']}' 순서" if order["by"] else "행 순서"
        r.find(
            7,
            "time_order",
            "caution",
            f"'{target}' 값이 {by}를 따라 이어집니다. 무작위로 나눠 평가하면 점수가 부풀 수 있습니다.",
        )
        plan["time_column"] = order["by"]
    if order["sorted_by_target"]:
        r.find(7, "sorted", "info", f"행이 '{target}' 값 순서로 정렬돼 있습니다.")
    if order["few_runs"] is not None:
        answer = r.ask(
            "independent", f"이어진 '{target}' 구간은 각각 별개의 사건인가요?",
            f"같은 값이 한 덩어리로 길게 이어지고, 적은 쪽은 {order['few_runs']}덩어리뿐입니다. "
            f"한 덩어리가 사건 하나라면 배울 사례가 {order['few_runs']}건인 셈입니다.",
            [("rows", "행마다 별개의 사건입니다"), ("runs", "한 덩어리가 사건 하나입니다"), (UNKNOWN, "모름")],
            blocking=order["few_runs_sure"], default=None if order["few_runs_sure"] else "rows",
            by_target=True, assumed=f"이어진 '{target}' 구간은 행마다 별개의 사건으로 보았습니다.",
        )  # fmt: skip
        r.find(7, "few_runs", "strong", f"'{target}' 값이 {order['few_runs']}덩어리로만 나타납니다.")
        if answer == "runs":
            r.holds.append(f"사건이 {order['few_runs']}건뿐입니다. 사건을 {MIN_PER_CLASS}건 이상 모아 주세요.")
    if out.get("contradictions", 0) >= 0.05:
        r.find(7, "contradiction", "caution", f"입력이 똑같은데 정답이 다른 행이 {out['contradictions']:.0%} 있습니다.")
    if out["linked_ids"]:
        r.find(
            7,
            "linked_id",
            "caution",
            f"번호 열로도 답이 어느 정도 맞습니다: {_names(out['linked_ids'])}. 모은 순서에 답이 섞였을 수 있습니다.",
        )
    if out.get("too_good"):
        r.find(
            7,
            "too_good",
            "strong",
            f"지금 열들을 합치면 '{target}' 을(를) 거의 완벽하게 맞힙니다({out['together']:.1%}).",
            "원래 쉬운 문제가 아니라면, 결과가 나온 뒤에 적는 열이 섞였는지 확인해 주세요.",
        )
    if out.get("signal_p", 0) > 0.05:
        r.find(7, "no_signal", "strong", f"지금 열들로는 '{target}' 을(를) 찍는 것보다 낫게 맞히지 못했습니다.")
    group = plan.get("group_column")
    if group or order["ordered"]:
        r.assumptions.append(
            "학습·평가 단계는 아직 행을 무작위로 나눕니다. 대상이나 "
            "시간이 이어지는 자료라 점수가 실제보다 높게 나올 수 있습니다."
        )
    return kept, out


def _ask_leaks(
    r: _Report,
    work: pd.DataFrame,
    target: str,
    inputs: list[str],
    ids: list[str],
    kind: str,
    memo: dict[Any, dict[str, Any]] | None,
    late: dict[str, str],
) -> tuple[list[str], set[str], dict[str, Any]]:
    """정답이 새는 열을 찾아 열마다 묻는다. (남는 입력 열, 뺄 열, 타깃 점검 결과)."""
    later = r.answers.get("future_cols") if isinstance(r.answers.get("future_cols"), list) else []
    gone = {c for c in later if c in inputs}  # 사람이 이미 빼기로 한 열은 다시 묻지 않는다
    drop = set(gone)
    asked = set()

    def ask(column: str, reason: str, *, sure: bool) -> None:
        asked.add(column)
        if _ask_leak(r, column, reason, sure=sure) in ("later", UNKNOWN):
            drop.add(column)

    # AI 가 의심한 열과 이미 답한 열 — 답이 있으면 점검하기 전에 먼저 뺀다
    answered = [k.removeprefix("leak:") for k in r.answers if k.startswith("leak:")]
    for c in dict.fromkeys([*late, *answered]):
        if c not in inputs or c in gone:
            continue
        score, found = look_for_leak(work, c, target, kind)
        seen = f"(이 열만으로 맞힌 정도 {score:.0%})"
        if c in late:
            ask(c, f"AI 가 본 이유: {late[c]} {seen}", sure=True)
            r.find(7, "leak_by_meaning", "strong", f"AI 의견: '{c}' 은(는) 결과가 나온 뒤에 적는 값일 수 있습니다. "
                   f"{late[c]}", "예측하는 시점에 알 수 있는 값인지 확인해 주세요.", [c])  # fmt: skip
        else:
            ask(
                c,
                f"{found['why']} {seen}." if found else f"앞에서 답한 열입니다 {seen}.",
                sure=not found or found["sure"],
            )

    for _ in range(4):  # 열을 빼면 다른 계산식이 드러날 수 있다
        kept = [c for c in inputs if c not in drop]
        out = check_target(work, target, kept, ids, kind=kind, memo=memo)
        fresh = [s for s in out.get("leaks") or [] if s["column"] not in asked]
        for s in fresh:
            ask(s["column"], f"{s['why']} (이 열만으로 맞힌 정도 {s['score']:.0%}).", sure=s["sure"])
        formula = out.get("formula")
        parts = [c for c in formula["columns"] if c not in asked] if formula else []
        for c in parts:
            ask(c, f"{_formula_text(target, formula)} 함께 정해지는 값이면 예측이 아니라 계산이 됩니다.", sure=True)
        if not drop & set(kept):
            break
    for s in out.get("leaks") or []:
        c, copied = s["column"], s["code"] == "copy"
        r.find(
            7,
            "leak" if copied else "leak_check",
            "strong",
            f"'{c}' 하나만으로 '{target}' 을(를) 거의 맞힙니다." if copied else f"'{c}': {s['why']}.",
            "정답을 옮겨 적은 열인지 확인해 주세요." if copied else "예측하는 시점에 알 수 있는 값인지 확인해 주세요.",
            [c],
        )
    if out.get("formula"):
        text = f"{_formula_text(target, out['formula'])} (설명되는 정도 {out['formula']['fit']:.1%})"
        r.find(7, "formula", "strong", text, "예측하는 시점에 이 열들을 이미 아는지 확인해 주세요.",
               out["formula"]["columns"])  # fmt: skip
    return kept, drop, out


def _ask_leak(r: _Report, column: str, reason: str, *, sure: bool) -> Any:
    return r.ask(
        f"leak:{column}", f"'{column}' 은(는) 예측하기 전에 이미 아는 값인가요?",
        f"{reason} 결과가 나온 뒤에 적는 값이면 실제로 예측할 때는 쓸 수 없습니다.",
        [("known", "네, 미리 압니다"),
         ("later", "아니요, 나중에 적습니다 — 뺍니다"),
         (UNKNOWN, "모름 — 뺍니다")],
        blocking=sure, default=None if sure else "known",
        unknown_ok="예측 시점을 확인할 때까지 이 열을 빼고 진행합니다.",
        assumed=f"'{column}' 은(는) 예측하기 전에 이미 아는 값으로 보았습니다.",
        group="leak", column=column, reason=reason, by_target=True,
    )  # fmt: skip


def _formula_text(target: str, formula: dict[str, Any]) -> str:
    how = {"sum": "더하거나 뺀", "product": "곱하거나 나눈", "mixed": "곱하고 더한"}[formula["how"]]
    return f"'{target}' 은(는) {_names(formula['columns'], 10)} 을(를) {how} 값과 거의 같습니다."


def questions_before_ai(report: dict[str, Any], ask_target: bool) -> list[dict[str, Any]]:
    """AI 가 조사를 시작하기 전에 답을 받을 질문 — 계산만으로 이미 알고, 답에 따라 조사할 표나 정답이 달라지는 것."""
    waiting = [
        q for q in report["questions"]
        if q["blocking"] and q["answer"] is None and not q["by_target"] and q["id"] != "target"
    ]  # fmt: skip
    if any(q["id"] == "sheet" for q in waiting):  # 시트가 바뀌면 나머지 질문도 모두 달라진다
        return [q for q in waiting if q["id"] == "sheet"]
    target = next((q for q in report["questions"] if q["id"] == "target"), None)
    if target and ask_target:
        let_ai = {"value": UNKNOWN, "label": "아직 모르겠습니다 — AI 가 조사해서 권해 줍니다"}
        waiting.insert(0, {**target, "blocking": True, "answer": None, "options": [*target["options"], let_ai]})
    return waiting


def _ask_context(r: _Report, understanding: str) -> None:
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


# 에이전트가 사람에게 물을 수 있는 것. 질문 글과 답의 효과를 짝지어 두어, 답과 어긋나는 질문이 나오지 않게 한다
DOUBTS = {
    "late": "결과가 나온 뒤에 적는 값 같다(예측할 때는 모르는 값)",
    "wrong": "값이 이상하거나 잘못 적힌 것 같다",
    "meaning": "무엇을 뜻하는 열인지 알 수 없다",
}


def _ask_extra(
    r: _Report,
    q: dict[str, Any],
    plan: dict[str, Any],
    by_name: dict[str, Any],
    target: str | None,
    late: dict[str, str],
) -> None:
    """에이전트가 조사하다 만든 질문. late 는 정답이 새는 열 질문으로 넘긴다."""
    column, doubt, why = q.get("column"), q.get("doubt"), str(q.get("why") or "")
    if column not in by_name:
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
    if answer in ("exclude", UNKNOWN):
        plan["exclude"] |= {column}


def _names(names: Iterable[str], limit: int = 5) -> str:
    names = [str(n) for n in names]
    return ", ".join(names[:limit]) + (f" 외 {len(names) - limit}개" if len(names) > limit else "")
