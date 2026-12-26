"""표 하나를 8단계로 검사하고, 정해야 할 질문과 답(AI 의 것·사람의 것)을 모아 판정한다 — 통과 · 주의 · 보류 · 거절.

여기에는 순서와 판정만 있다. 계산은 ``*_checks``, 묻는 글과 답의 효과는 ``*_questions`` 에 있고,
기준은 그 파일들의 상수에 있다. 에이전트는 질문·주의를 더할 수는 있어도 기준을 낮출 수 없다.

- 거절: 답을 바꿔도 분석할 수 없는 자료 (행 100 미만, 입력 열 0개, 쓸 수 있는 타깃 0개)
- 보류: 답에 따라 결과가 뒤집히는 질문이 남아 있음, 또는 에이전트가 조사를 마치지 못함
- 주의: 분석할 수 있지만 결과를 조심해서 읽어야 함
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import date
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.analysis_type_checks import (
    ask_intent,
    ask_only_ids,
    ask_only_time,
    ask_purpose,
    ask_wide_series,
    find_follow_up,
    find_odd_inputs,
    note_survival,
)
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import (
    clean_rows,
    clean_values,
    drop_copies,
    fill_down,
    read_numbers,
    read_points,
)
from pipelines.tabular_ml.diagnosis.basic_facts import collect_facts, find_computed, note_facts
from pipelines.tabular_ml.diagnosis.column_names import using_meanings
from pipelines.tabular_ml.diagnosis.column_questions import (
    ask_agent_doubt,
    ask_columns,
    ask_id_like,
    date_orders,
    note_quality,
    note_same_columns,
)
from pipelines.tabular_ml.diagnosis.diagnosis_format import Diagnosis
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING, UNKNOWN, DiagnosisReport, names_of
from pipelines.tabular_ml.diagnosis.diagnosis_steps import step_log
from pipelines.tabular_ml.diagnosis.meaning_questions import (
    ABOUT_DATA,
    ask_about_data,
    ask_meanings,
    meanings_in,
    pii_by_meaning,
)
from pipelines.tabular_ml.diagnosis.reading_notes import note_reading
from pipelines.tabular_ml.diagnosis.reading_questions import ask_blank_words, ask_reading
from pipelines.tabular_ml.diagnosis.row_unit_questions import ask_row_unit
from pipelines.tabular_ml.diagnosis.table_questions import (
    ask_combine,
    ask_context,
    ask_copies,
    ask_fill_down,
    ask_names,
    ask_table,
    ask_totals,
)
from pipelines.tabular_ml.diagnosis.target_checks import MIN_ROWS, guess_target
from pipelines.tabular_ml.diagnosis.target_questions import (
    NO_TARGET,
    ask_target,
    check_chosen_target,
    settle_meaning,
    target_candidates,
)
from pipelines.tabular_ml.diagnosis.value_questions import ask_number_dates, ask_values
from pipelines.tabular_ml.diagnosis.working_table import WorkingTable
from tools.table_combine import base_of, label_of

MANY_OPTIONS = 8  # 거절하기 전에, 질문마다 바꿔 볼 답의 수
MAX_RETRIES = 20  # 거절하기 전에 다시 진단해 보는 횟수의 상한 — 큰 표에서 오래 걸리지 않게
ASK_AT_ONCE = 3  # 그중 살릴 수 있는 질문을 이만큼 찾으면 먼저 묻는다
BEYOND_LABEL = "파악은 끝났지만 지금은 예측할 수 없음"
VERDICT_LABEL = {"pass": "통과", "caution": "주의", "hold": "보류", "reject": "거절"}


def diagnose(
    df: pd.DataFrame,
    info: dict[str, Any],
    *,
    answers: dict[str, Any] | None = None,
    decided: dict[str, dict[str, Any]] | None = None,
    target: str | None = None,
    suggested: str | None = None,
    pii: dict[str, str] | None = None,
    extra_questions: Iterable[dict[str, Any]] = (),
    extra_cautions: Iterable[dict[str, Any]] = (),
    understanding: str = "",
    purpose: str = "",
    analysis: str = "",
    agent_done: bool = True,
    today: str = "",
    memo: dict[Any, dict[str, Any]] | None = None,
    what_if: bool = False,
    unsure: Iterable[str] = (),
    guesses: dict[str, str] | None = None,
    ask_when: bool = False,
    unclear: bool | Sequence[str] = False,
    id_like: Sequence[str] = (),
    former_targets: Sequence[str] = (),
) -> Diagnosis:
    """표 하나를 8단계로 진단한다. 같은 입력이면 항상 같은 결과를 낸다(난수 고정).

    answers: 사람의 답. decided: AI 가 정한 답과 근거(``DiagnosisReport``) — 사람의 답이 먼저다.
    target: 사람이 정한 예측할 열. suggested: 에이전트가 조사하고 고른 열(아무도 정하지 않았을 때 쓴다).
    extra_questions: 에이전트가 조사하다 의심한 것 {"column", "doubt", "why"}. doubt 는 ``DOUBTS`` 의 키.
    understanding: 에이전트가 이해한 자료 설명. 사람이 맞는지 확인한다.
    doubt 가 wrong 이면 "values" 에 이상한 값들을 적을 수 있다 — 그 값만 빈 값으로 둘지 묻는다.
    today: 처음 진단한 날(연-월-일). 다시 진단할 때 같은 날을 주어야 결과가 같다.
    what_if: 답을 바꿔 보는 시험 진단(다시 그 안에서 답을 바꿔 보지 않는다).
    purpose: 사용자가 적은 분석 목적. analysis: 에이전트가 본 분석 종류(``OTHER_ANALYSIS`` 의 키 또는 predict).
    unsure: 에이전트가 조사하고도 뜻을 모르겠다고 한 열. guesses: 에이전트가 짐작한 열의 뜻(질문에 함께 보인다).
    unclear: 무슨 자료인지 알 실마리가 없다 — 사람에게 묻는다. 글 목록이면 AI 가 짐작한 자료들(보기로 보인다).
    ask_when: 조사까지 끝난 마지막 판정 — 나머지 열이 예측 시점에 이미 아는 값인지 꼭 확인받는다.
    id_like: AI 가 하나를 가리키는 번호·이름으로 본 열. former_targets: 앞서 맞힐 열이었다가 바뀐 열(결과일 수 있다).
    """
    given = dict(answers or {})
    meanings = meanings_in(given, df.columns)
    with using_meanings(meanings):
        return _diagnose(
            df, info, answers=given, decided=decided, target=target, suggested=suggested, pii=pii,
            extra_questions=list(extra_questions),
            extra_cautions=extra_cautions, understanding=understanding, purpose=purpose, analysis=analysis,
            agent_done=agent_done, today=today, memo=memo, what_if=what_if, unsure=list(unsure),
            guesses=guesses or {}, ask_when=ask_when, meanings=meanings, unclear=unclear,
            id_like=list(id_like), former_targets=list(former_targets),
        )  # fmt: skip


def _diagnose(
    df: pd.DataFrame,
    info: dict[str, Any],
    *,
    answers: dict[str, Any],
    decided: dict[str, dict[str, Any]] | None,
    target: str | None,
    suggested: str | None,
    pii: dict[str, str] | None,
    extra_questions: list[dict[str, Any]],
    extra_cautions: Iterable[dict[str, Any]],
    understanding: str,
    purpose: str,
    analysis: str,
    agent_done: bool,
    today: str,
    memo: dict[Any, dict[str, Any]] | None,
    what_if: bool,
    unsure: list[str],
    guesses: dict[str, str],
    ask_when: bool,
    meanings: dict[str, str],
    unclear: bool | Sequence[str],
    id_like: list[str],
    former_targets: list[str],
) -> Diagnosis:
    """적어 준 뜻으로 이름을 읽으며 차례대로 진단한다."""
    r = DiagnosisReport(answers, decided)
    given_pii = dict(pii or {})
    ask_table(r, info)
    if r.holds:  # 어느 표인지 정해지기 전에는 나머지를 봐도 소용이 없다
        return _waiting_for_table(r, df, info)
    ask_combine(r, info)  # 함께 올린 다른 파일 — 기준 표를 진단하는 동안 이을지 묻는다
    if unclear or ABOUT_DATA in r.answers:
        ask_about_data(r, [] if isinstance(unclear, bool) else list(unclear))
    puzzles = [q["column"] for q in extra_questions if q.get("doubt") == "meaning"]
    all_pii = pii_by_meaning(df, meanings, given_pii)
    ask_meanings(r, df, given_pii, [*puzzles, *unsure], hide=all_pii)
    pii = ask_names(r, df, all_pii)
    ask_reading(r, info)
    note_reading(r, info)
    # 다른 분석이 필요한지 사람이 답했으면, 예측할 열을 함께 골랐어도 그 답을 듣는다
    target_by_person = bool(target or answers.get("target")) and "purpose" not in answers
    ask_purpose(r, purpose, analysis, target_by_person=target_by_person)
    ask_intent(r)  # S7 무엇을 하려는가 — 예측하는 때·기간·성공 기준

    t = WorkingTable(df, info)
    t.plan["today"] = today or date.today().isoformat()
    t.plan["meanings"] = meanings
    wanted = r.answers.get("target") or target or suggested
    rows = _settle_rows(r, t, pii, wanted, extra_questions)
    plan, n = t.plan, len(t.work)
    basis = t.work if len(rows) == n else t.work.iloc[rows].reset_index(drop=True)

    # ⑦ 예측할 열과 그 뜻
    candidates = target_candidates(t.work, t.columns, pii)
    late = _hear_agent(r, t, candidates, wanted, extra_questions)
    usable = [c for c in candidates if c not in plan["exclude"]]
    chosen, kind = ask_target(r, t.work, t.columns, usable, wanted), None
    if wanted and chosen not in usable:  # 그 열을 어떻게 읽을지에 달렸을 수 있다 — 지나치지 않게 꼭 묻는다
        for q in r.questions:
            if q["id"].partition(":")[2] == chosen and q["answer"] is None and not q["blocking"]:
                q["blocking"] = True
                r.holds.append(q["title"])
    if chosen in usable and n >= MIN_ROWS:
        y, kind = settle_meaning(r, t.work, t.table, t.columns, chosen, plan)
        basis = basis.assign(**{chosen: y.to_numpy()[rows]})
        t.work = t.work.assign(**{chosen: y})
    ask_wide_series(r, t.columns, chosen, plan)
    ask_id_like(r, t.work, t.columns, id_like, chosen, plan)
    plan["former_targets"] = [c for c in dict.fromkeys(former_targets) if c in t.by_name and c != chosen]

    inputs = [
        c["name"] for c in t.columns
        if c["role"] in ("input", "date") and c["name"] != chosen
        and c["name"] not in pii and c["name"] not in plan["exclude"]
    ]  # fmt: skip
    _reject_if_empty(r, n, inputs, usable, wanted, info)

    plan["exclude"] = sorted({*plan["exclude"], *(c for c in pii if c != chosen and c in t.by_name)})
    # ② 한 행의 뜻, ⑤ 품질, ⑦ 예측할 열 점검
    computed = find_computed(t.work, [c for c in t.columns if c["name"] not in pii])
    only_ids = bool(chosen) and ask_only_ids(r, t.columns, inputs)
    only_time = bool(chosen) and not only_ids and ask_only_time(r, t.work, t.columns, inputs)
    if not only_ids and not only_time or "go" in (r.answers.get("only_ids"), r.answers.get("only_time")):
        ask_row_unit(r, basis, t.columns, chosen, plan, computed={x["column"] for x in computed})
        inputs = [c for c in inputs if c not in plan["exclude"]]  # 처음 보는 대상의 번호처럼 여기서 뺀 열
    find_odd_inputs(r, t.work, t.columns, inputs)
    note_quality(r, t.columns)
    note_same_columns(r, t.work, t.columns, chosen)
    result = None
    if kind:
        inputs, result = check_chosen_target(
            r, t.work, t.columns, chosen, kind, inputs, plan, memo, late,
            ask_when=ask_when, guesses=guesses, computed=computed, former=plan["former_targets"],
            undated=info.get("undated_columns"),
        )  # fmt: skip
    facts = {} if what_if else collect_facts(t.work, t.columns, plan, pii, computed)
    if not what_if and (pair := find_follow_up(t.work, t.columns)):
        facts["followed"] = list(pair)  # 무엇을 맞힐 자료인지 알려 주는 큰 실마리다
    note_facts(r, facts, chosen)
    if not chosen:
        note_survival(r, t.work, t.columns)
        _advise_gathering(r)
    if n >= MIN_ROWS:
        _note_size(r, n, len(inputs), regression=bool(result and result["type"] == "regression"))

    if not r.rejects:
        ask_context(r, understanding)
    for c in extra_cautions:
        r.find(int(c.get("step", 4)), "agent", "caution", f"AI 의견: {c['text']}", "", c.get("columns") or ())
    if not agent_done:
        r.holds.append("AI 진단을 마치지 못했습니다. 1단계는 AI 진단을 꼭 거쳐야 합니다.")

    if r.waiting(ABOUT_DATA):  # 무슨 자료인지 들으면 나머지를 모두 다시 본다 — 그때까지 다른 것은 묻지 않는다
        r.ask_only(ABOUT_DATA)
    if r.rejects and not what_if:
        if len(df) >= MIN_ROWS:  # 원래 행이 모자라면 무슨 답을 해도 살릴 수 없다
            retry = partial(
                diagnose, df, info, target=target, suggested=suggested, pii=given_pii,
                extra_questions=extra_questions, purpose=purpose,
                analysis=analysis, today=today, memo=memo, what_if=True, unsure=unsure, guesses=guesses,
                id_like=id_like, former_targets=former_targets,
            )  # fmt: skip
            _keep_answerable(r, lambda changed: retry(answers=changed), target_set=bool(wanted))
        _offer_other_table(r, info)
    plan["target"] = chosen
    plan["exclude"] = sorted(set(plan["exclude"]))
    _hide_personal_values(t, pii)
    level = _level(r)
    beyond = r.beyond and level == "hold"
    plan["value_calls"] = value_calls(r)
    out: Diagnosis = {
        "verdict": {"level": level, "label": BEYOND_LABEL if beyond else VERDICT_LABEL[level],
                    "reasons": r.rejects or r.holds,
                    # 거절이면 처음(업로드)으로 되돌린다 — 어느 파일을 고쳐 올릴지 함께 알린다
                    "back_to": "upload" if level == "reject" else None,
                    "problem_file": (info.get("member") or info.get("sheet")) if level == "reject" else None},
        "stopped_by_answer": bool(r.stops) and level == "hold",
        "beyond": beyond,
        "table": _table_facts(info, n, len(t.columns), len(df)),
        "columns": t.columns,
        "target": result or ({"name": chosen} if chosen else None),
        "target_options": usable,
        "inputs": inputs,
        "findings": r.findings,
        "questions": r.questions,
        "pii": pii,
        "answers": {q["id"]: q["answer"] for q in r.questions if q["by"] == "person"},
        "assumptions": r.assumptions,
        "facts": facts,
        "plan": plan,
    }  # fmt: skip
    out["step_log"] = step_log(out)
    return out


_BY_RULE = ("infinite", "unread_date", "mixed_values")  # 형식상 있을 수 없어 묻지 않고 빈 값으로 둔 것


def value_calls(r: DiagnosisReport) -> list[dict[str, Any]]:
    """전처리가 값·행을 바꾸게 될 판정과 누가 정했는지(person | ai | default | rule).

    1단계는 원본을 고치지 않고 기록만 한다.
    """
    out = []
    for q in r.questions:
        if not q.get("changes"):
            continue
        answer = q["answer"] if q["answer"] is not None else (None if q["blocking"] else q["default"])
        if answer in q["changes"]:
            out.append({"id": q["id"], "answer": answer, "by": q["by"] or "default"})
    for f in r.findings:
        if f.get("code") in _BY_RULE:
            out.append({"id": f["code"], "answer": "missing", "by": "rule", "columns": f.get("columns") or []})
    return out


# ---------------------------------------------------------------------------
# 차례대로 하는 일
# ---------------------------------------------------------------------------
def _settle_rows(
    r: DiagnosisReport, t: WorkingTable, pii: dict[str, str], wanted: str | None, doubts: list[dict[str, Any]]
) -> np.ndarray:
    """②③④ 표를 정리하는 질문을 차례로 하고 답을 적용한다. 대상의 반복을 볼 행(몇 번째인지)을 돌려준다.

    wanted: 정해진 예측할 열(사람이나 AI 가). doubts: 에이전트가 만든 질문(이상한 값을 짚은 것은 여기서 묻는다).
    """
    ask_totals(r, t.table, t.info, t.plan)
    t.apply(clean_rows)
    if t.info.get("note_rows"):
        r.find(2, "note_rows", "info", f"표 아래 설명 줄 {len(t.info['note_rows'])}개를 뺐습니다.")
    ask_fill_down(r, t.table, t.plan)
    t.apply(fill_down)

    t.plan["date_order"] = date_orders(r)
    t.read()
    ask_columns(r, [c for c in t.columns if c["name"] not in pii], t.plan, wanted)
    t.apply(read_points)
    t.apply(read_numbers)
    t.read(only=[*t.plan["point_thousands"], *t.plan["as_number"]])
    ask_number_dates(r, t, pii)
    inputs = [c["name"] for c in t.columns if c["role"] == "input" and c["name"] not in pii]
    changed = ask_values(r, t, _likely_target(t, inputs, wanted), wanted, pii, doubts)
    ask_blank_words(r, t.info, t.plan, _likely_target(t, inputs, wanted))
    t.apply(clean_values)
    t.read(only=list(dict.fromkeys([*changed, *t.plan["missing_codes"]])))
    if pii:
        r.find(
            3, "pii", "info",
            f"개인정보로 보이는 열 {len(pii)}개({', '.join(f'{c}: {k}' for c, k in pii.items())})는 "
            "가렸고, 학습에서도 뺍니다.",
            columns=pii,
        )  # fmt: skip
    rows = ask_copies(r, t)
    if t.plan.get("dedupe"):
        t.apply(drop_copies)
        t.read()
        rows = np.arange(len(t.work))
    t.plan["id_columns"] = [c["name"] for c in t.columns if c["role"] == "id"]
    for c in t.columns:
        if c["name"] in pii:
            c["pii"] = pii[c["name"]]
    return rows


def _likely_target(t: WorkingTable, usable: list[str], wanted: str | None) -> str | None:
    """예측할 열. 아직 정해지지 않았으면 이름으로 짐작한다(맞힐 열이 없다고 했으면 None)."""
    if wanted == NO_TARGET:
        return None
    return wanted if wanted in t.by_name else guess_target(t.columns, usable)


def _hear_agent(
    r: DiagnosisReport,
    t: WorkingTable,
    candidates: list[str],
    wanted: str | None,
    extra_questions: Iterable[dict[str, Any]],
) -> dict[str, str]:
    """에이전트가 조사하며 만든 질문을 묻는다. '예측할 때는 모르는 값'으로 본 열과 이유를 돌려준다."""
    aim = _likely_target(t, [c for c in candidates if c not in t.plan["exclude"]], wanted)
    late: dict[str, str] = {}
    for q in extra_questions:
        ask_agent_doubt(r, q, t.plan, t.by_name, aim, late)
    return late


# ---------------------------------------------------------------------------
# 판정
# ---------------------------------------------------------------------------
def _reject_if_empty(
    r: DiagnosisReport, n: int, inputs: list[str], usable: list[str], wanted: str | None, info: dict[str, Any]
) -> None:
    """⑧ 답을 바꿔도 분석할 수 없는 자료."""
    if n < MIN_ROWS and _looks_like_summary(r, info):  # 행이 적은 까닭이 '요약표'라서면 그 까닭을 말한다
        r.find(
            8, "summary_report", "reject",
            f"요약·집계 보고서로 보입니다(행 {n}개, 합계 줄이나 제목·여러 줄 머리가 있음). 예측은 한 줄이 한 건인 "
            "원자료로 배웁니다.", "요약하기 전의 원자료 — 한 줄이 사람·거래·기록 한 건인 표 — 를 올려 주세요.",
        )  # fmt: skip
    elif n < MIN_ROWS:
        r.find(
            8, "few_rows", "reject", f"분석할 행이 {n}개뿐입니다(최소 {MIN_ROWS}개).", "행을 더 모아 다시 올려 주세요."
        )
    if not inputs:
        r.find(
            8,
            "no_inputs",
            "reject",
            "예측에 쓸 수 있는 열이 하나도 없습니다(빈 열·한 값뿐인 열·번호 열·개인정보 제외).",
        )
    if not usable and n >= MIN_ROWS and wanted != NO_TARGET:  # 행이 모자라면 그 이유 하나만 말한다
        r.find(
            8,
            "no_target",
            "reject",
            "예측할 값으로 쓸 수 있는 열이 하나도 없습니다.",
            "정답이 든 열을 넣어 다시 올려 주세요.",
        )


def _looks_like_summary(r: DiagnosisReport, info: dict[str, Any]) -> bool:
    """합계 줄·이름표 없는 합계·제목 줄이 있는 작은 표 — 원자료가 아니라 요약 보고서다."""
    codes = {f["code"] for f in r.findings}
    totals = bool(info.get("total_rows") or info.get("maybe_totals")) or bool({"total_rows", "hidden_totals"} & codes)
    titled = (info.get("header_row") or 1) > 1 or bool(info.get("header_guess"))
    return totals or (titled and bool({"merged_numbers", "side_by_side"} & codes))


def _advise_gathering(r: DiagnosisReport) -> None:
    """맞힐 열이 없는 거래·접속 기록은, 대상마다 모으면 예측할 수 있는 표가 된다."""
    again = next((f["columns"][0] for f in r.findings if f["code"] == "entity" and f["columns"]), None)
    if again:
        r.find(
            8, "gather", "info",
            f"한 가지 일을 한 줄씩 적은 기록입니다. 대상('{again}')마다 한 줄로 모으고 맞힐 값을 붙이면 예측할 수 "
            "있습니다.", "예: 지난 석 달의 횟수·금액을 열로, 다음 달에 일어난 일을 맞힐 값으로 적습니다.", [again],
        )  # fmt: skip


def _note_size(r: DiagnosisReport, n: int, inputs: int, *, regression: bool) -> None:
    """⑧ 행 수가 넉넉한지."""
    if n < 500:
        r.find(8, "rows_small", "strong", f"{n}행이라 결과가 크게 흔들릴 수 있습니다(1,000행 이상 권장).")
    elif n < 1000:
        r.find(8, "rows_small", "caution", f"{n}행이라 결과가 흔들릴 수 있습니다(1,000행 이상 권장).")
    enough = (50 if regression else 10) * inputs
    if inputs and n < enough:
        r.find(8, "wide", "caution", f"열 {inputs}개에 비해 행이 적습니다({enough:,}행 이상 권장).")


def _level(r: DiagnosisReport) -> str:
    if r.rejects:
        return "reject"
    if r.holds:
        return "hold"
    return "caution" if any(f["level"] in ("caution", "strong") for f in r.findings) else "pass"


def _keep_answerable(r: DiagnosisReport, retry: Callable[[dict[str, Any]], Diagnosis], *, target_set: bool) -> None:
    """답을 바꾸면 분석할 수 있는 표는 거절하지 않고 그 답을 묻는다.

    어느 질문이 상관있는지 짐작하지 않고, 답을 바꿔 실제로 다시 진단해 본다.
    """

    def saved_by(answers: dict[str, Any]) -> bool:
        d = retry(answers)
        return d["verdict"]["level"] != "reject" and not d["stopped_by_answer"]

    saving, reasons = _saving_questions(r, saved_by), list(r.rejects)
    meant = [q for q in r.questions if q["kind"] == "text" and q["answer"] not in (None, UNKNOWN)]
    if not saving and meant and saved_by({k: v for k, v in r.answers.items() if k not in {q["id"] for q in meant}}):
        saving = meant  # 사람이 적은 뜻 때문에 막혔다 — 거절하지 않고 뜻을 고칠 수 있게 한다
        reasons = [f"{x} 적어 주신 뜻({names_of(q['id'].partition(':')[2] for q in meant)})이 맞는지 확인해 주세요."
                   for x in reasons]  # fmt: skip
    if not saving:
        return
    for f in r.findings:
        if f["level"] == "reject":
            f["level"] = "strong"
    r.rejects.clear()
    left = [q for q in saving if q["answer"] is None and not (q["id"] == "target" and target_set)]
    for q in left:
        if not q["blocking"]:
            why = f"{q['why']} 이 답에 따라 분석할 수 있는지가 정해집니다. 지금대로면: {reasons[0]}"
            q.update(blocking=True, default=None, why=why)
            r.holds.append(q["title"])
    if not left:  # 이미 답한 것뿐이다 — 답을 바꿀 수 있게 멈춘다
        for reason in reasons:
            r.stop(reason)


def _saving_questions(r: DiagnosisReport, saved_by: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
    """답을 바꾸면 거절을 면하는 질문."""
    asked = [q for q in r.questions if q["id"] not in ("sheet", "understanding", "collection") and q["kind"] != "text"]
    saving, tries = [], 0
    for at, q in enumerate(asked):
        others = [[NOTHING]] if q["kind"] == "multi" else [o["value"] for o in q["options"][:MANY_OPTIONS]]
        used = q["answer"] if q["answer"] is not None else q["default"]
        for value in others:
            if value in (used, UNKNOWN, NO_TARGET):
                continue
            if (
                tries == MAX_RETRIES
            ):  # 다 해 보지 못했다 — 거절하지 않고, 남은 것 가운데 꼭 답할 것과 답한 것을 보여 준다
                return saving + [x for x in asked[at:] if x["blocking"] or x["answer"] is not None]
            tries += 1
            if saved_by({**r.answers, q["id"]: value}):
                saving.append(q)
                break
        if len(saving) == ASK_AT_ONCE:
            break
    answered = [q for q in asked if q["answer"] is not None and q["id"] != "target"]
    if not saving and len(answered) > 1 and saved_by(_basics(r.answers)):
        return answered  # 여러 답이 함께 막고 있다
    return saving


def _basics(answers: dict[str, Any]) -> dict[str, Any]:
    """어느 표의 무엇을 맞힐지와 열의 뜻만 남긴 답."""
    return {k: v for k, v in answers.items() if k in ("sheet", "target") or k.startswith("meaning:")}


def _offer_other_table(r: DiagnosisReport, info: dict[str, Any]) -> None:
    """고른 표는 분석할 수 없어도 파일에 다른 표가 있으면, 거절하지 않고 다시 고르게 한다."""
    base = base_of(info.get("sheet"))
    others = [t for t in info.get("tables") or [] if t["name"] != base and t["rows"] >= MIN_ROWS]
    question = next((q for q in r.questions if q["id"] == "sheet"), None)
    if not r.rejects or not others or question is None:
        return
    reason = f"'{label_of(info.get('sheet'))}' 표로는 분석할 수 없습니다: {r.rejects[0]}"
    default = question["default"] if question["default"] != base else None
    question.update(answer=None, blocking=True, default=default, why=f"{reason} 다른 표를 골라 주세요.")
    r.questions[:] = [question]
    r.holds[:] = [reason]
    r.rejects.clear()
    r.stops.clear()
    r.beyond = False


# ---------------------------------------------------------------------------
# 결과에 담을 것
# ---------------------------------------------------------------------------
def _table_facts(info: dict[str, Any], rows: int, cols: int, rows_raw: int) -> dict[str, Any]:
    return {
        "rows": rows, "cols": cols, "rows_raw": rows_raw, "format": info.get("format"),
        "encoding": info.get("encoding"), "delimiter": info.get("delimiter"), "header_row": info.get("header_row"),
        "sheet": info.get("sheet"), "sheets": info.get("sheets") or [],
    }  # fmt: skip


def _waiting_for_table(r: DiagnosisReport, df: pd.DataFrame, info: dict[str, Any]) -> Diagnosis:
    """어느 표인지 답을 기다리는 동안의 진단 — 다른 계산은 하지 않는다."""
    out: Diagnosis = {
        "verdict": {"level": "hold", "label": VERDICT_LABEL["hold"], "reasons": r.holds},
        "stopped_by_answer": False, "waiting_table": True, "table": _table_facts(info, len(df), df.shape[1], len(df)),
        "columns": [], "target": None, "target_options": [], "inputs": [], "findings": r.findings,
        "questions": r.questions, "pii": {}, "answers": {}, "assumptions": [], "facts": {},
        "plan": {"sheet": info.get("sheet"), "target": None, "exclude": [], "id_columns": []},
    }  # fmt: skip
    out["step_log"] = step_log(out)
    return out


def _hide_personal_values(t: WorkingTable, pii: dict[str, str]) -> None:
    """실제 값이 드러나는 것은 저장하지도, 화면에 보내지도 않는다."""
    for c in t.columns:
        if c["name"] in pii:
            for key in ("top", "stats"):
                c.pop(key, None)
            c["issues"] = [i for i in c["issues"] if i["code"] != "label_variants"]
        c.pop("read", None)
