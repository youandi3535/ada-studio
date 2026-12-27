"""1단계 고정 단계(G0·S1~S15) — 어떤 표든 같은 순서로 보고, 막힌 곳이 어느 단계인지 남긴다.

단계 번호·단계 기록, 그리고 AI 혼자 닫지 못하는 관문(결측 표시를 실제 값으로 두기, 분석을 멈추게 하는 반복 대상),
사용자 의도(S7), 요약 보고서 거절(S12), 1단계 전체에 하나인 시계를 지킨다.
"""

from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker
from agents.data_diagnosis.data_diagnosis_agent import intent_answers
from agents.data_diagnosis.own_decisions import MARKER_KEPT, decide, is_gate
from agents.data_diagnosis.saved_diagnosis import unreadable_report
from agents.data_diagnosis.time_plan import Clock
from pipelines.tabular_ml.diagnosis import diagnosis_steps as steps
from pipelines.tabular_ml.diagnosis.column_rename import ascii_name
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose
from tools.person_notes import PersonNotes, read_notes

ROOT = Path(__file__).resolve().parents[1]


def _literal_head(node: ast.expr) -> str | None:
    """'code:나이=99' 나 f'code:{name}={v}' 에서 앞머리('code')."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.split(":", 1)[0]
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        text = str(node.values[0].value)
        return text.split(":", 1)[0] if ":" in text else f"{text}*"  # f"intent_{key}" → 'intent_*'
    return None


def _known(head: str) -> bool:
    if head.endswith("*"):
        return any(steps.known_question(k) for k in steps._QUESTION_STEP if k.startswith(head[:-1]))
    return steps.known_question(head)


def _asked_and_found() -> tuple[set[str], set[str]]:
    """1단계 코드가 묻는 질문 번호의 앞머리와 남기는 찾은 것 이름 — 글자 그대로 적힌 것만."""
    asked, found = set(), set()
    files = [*(ROOT / "pipelines/tabular_ml/diagnosis").glob("*.py"), *(ROOT / "agents/data_diagnosis").glob("*.py")]
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            if not (isinstance(owner, ast.Name) and owner.id in ("r", "report")):
                continue
            if node.func.attr == "ask" and node.args:
                head = _literal_head(node.args[0])
                if head:
                    asked.add(head)
            elif node.func.attr == "find" and len(node.args) >= 2:
                code = node.args[1]
                if isinstance(code, ast.Constant) and isinstance(code.value, str):
                    found.add(code.value)
    return asked, found


def test_steps_come_in_one_fixed_order_and_only_lean_on_earlier_steps():
    seen: set[str] = set()
    for s in steps.STEPS:
        assert set(s["needs"]) <= seen, f"{s['id']} 가 뒤 단계에 기댄다"
        seen.add(s["id"])
    assert steps.STEP_IDS[0] == "G0" and steps.STEP_IDS[-1] == "S15" and len(steps.STEP_IDS) == 16
    assert steps.STEP_IDS.index("S6") < steps.STEP_IDS.index("S10")  # 값 판정은 열의 뜻을 안 뒤
    assert steps.STEP_IDS.index("S13") == steps.STEP_IDS.index("S12") + 1  # 열 이름은 모든 판정이 끝난 뒤 한 곳에서


def test_every_question_and_finding_in_the_code_belongs_to_a_named_step():
    """새 질문·찾은 것이 단계 없이 끼어들면 막힌 곳을 추적할 수 없다 — 단계 표에 적어야 한다."""
    asked, found = _asked_and_found()
    assert len(asked) > 30 and len(found) > 40  # 찾기 자체가 깨지지 않았는지
    assert sorted(h for h in asked if not _known(h)) == []
    assert sorted(c for c in found if not steps.known_finding(c)) == []


def _table(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, n)
    return pd.DataFrame(
        {"나이": rng.integers(20, 70, n), "요금": rng.normal(50, 10, n).round(1), "지역": rng.choice(list("가나다"), n),
         "해지": y}
    )  # fmt: skip


def test_the_diagnosis_keeps_one_line_per_step_and_points_at_the_first_problem():
    d = diagnose(_table(), {}, target="해지")
    log = d["step_log"]
    assert [x["step_id"] for x in log] == list(steps.STEP_IDS)
    assert all(q["step_id"] in steps.STEP_IDS for q in d["questions"])
    assert all(f["step_id"] in steps.STEP_IDS for f in d["findings"])
    waiting = {q["step_id"] for q in d["questions"] if q["blocking"] and q["answer"] is None}
    first = steps.first_problem(log)
    if waiting:
        assert first is not None and first["step_id"] in waiting and first["status"] == "waiting"
    else:
        assert first is None or first["status"] != "waiting"


def test_intent_chosen_in_the_popup_is_the_persons_answer_and_the_rest_are_written_as_assumptions():
    notes = read_notes({"about": "", "goal": "", "version": 3, "when": "before", "horizon": "nonsense"})
    assert notes.intent == {"when": "before"}  # 보기에 없는 값은 버린다
    assert "예측하는 때: 결과가 생기기 전에 미리" in notes.text  # AI 에게 보이는 글에도 들어간다
    d = diagnose(_table(), {}, target="해지", answers=intent_answers(notes))
    by_id = {q["id"]: q for q in d["questions"]}
    assert by_id["intent_when"]["by"] == "person" and by_id["intent_when"]["step_id"] == "S7"
    assert not by_id["intent_success"]["blocking"] and by_id["intent_success"]["answer"] is None
    assert any("성공 기준을 듣지 못해" in a for a in d["assumptions"])
    s7 = next(x for x in d["step_log"] if x["step_id"] == "S7")
    # 하나만 답하고 나머지는 가정으로 진행했다 — '끝'이 아니라 '가정'으로 드러낸다(판정은 바꾸지 않는다)
    assert "person" in s7["decided_by"] and s7["status"] == "assumed"
    assert PersonNotes().intent == {}


def test_a_small_summary_report_is_refused_for_being_a_summary_and_sent_back_to_upload():
    rows = [["서울", 120, 30], ["부산", 80, 20], ["대구", 60, 15], ["합계", 260, 65]]
    df = pd.DataFrame(rows, columns=["지역", "매출", "건수"])
    info = {"total_rows": [3], "sheet": "보고서.xlsx"}
    d = diagnose(df, info)
    codes = {f["code"] for f in d["findings"]}
    assert d["verdict"]["level"] == "reject" and "summary_report" in codes and "few_rows" not in codes
    assert d["verdict"]["back_to"] == "upload" and d["verdict"]["problem_file"] == "보고서.xlsx"
    assert next(x for x in d["step_log"] if x["step_id"] == "S12")["status"] == "rejected"


def test_an_unreadable_file_goes_back_to_upload_and_names_the_file():
    r = unreadable_report("'b.csv' 을(를) 읽을 수 없습니다: 깨짐", "b.csv")
    assert r["verdict"]["back_to"] == "upload" and r["verdict"]["problem_file"] == "b.csv"
    assert r["findings"][0]["step_id"] == "G0"


def test_the_ai_does_not_keep_a_marker_shaped_value_as_real_on_its_own():
    """나이 99 — 흔한 무응답 표시 모양을 AI 가 '실제 값'으로 두면 조용히 틀린다. 사람이 정한다."""
    rng = np.random.default_rng(2)
    df = _table(600)
    df.loc[rng.random(600) < 0.04, "나이"] = 99
    report = diagnose(df, {}, target="해지")
    q = next(q for q in report["questions"] if q["id"] == "code:나이=99")
    assert q["backed"] and is_gate(q)

    async def ask(rules, text, limit):  # 보기 순서를 뒤집어도 늘 '실제 값'을 고른다
        line = next(x for x in text.split("[질문 1]")[1].splitlines() if re.match(r"\s+\d+\) 실제 값", x))
        return {"질문 1": {"why": "나이일 수 있다", "answer": line.strip().split(")")[0]}}

    out = asyncio.run(decide(ask, report, [q], Masker({}), ""))
    assert out[q["id"]]["value"] is None and out[q["id"]]["why"].startswith(MARKER_KEPT.split("{")[0])


def test_a_repeated_subject_answer_that_would_stop_the_analysis_is_left_to_a_person():
    rng = np.random.default_rng(1)
    pid = np.repeat(np.arange(4), 150)  # 대상이 4명뿐 — '처음 보는 대상' 이라 하면 나눌 수 없어 멈춘다
    df = pd.DataFrame({"patient_id": pid, "dose": rng.normal(5, 1, 600).round(2), "y": rng.integers(0, 2, 600)})
    d = diagnose(df, {}, target="y")
    q = next((q for q in d["questions"] if q["id"] == "entity:patient_id"), None)
    assert q is not None and "none" in {o["value"] for o in q["options"]}
    if q["blocking"]:
        assert q["safe"] is None and q["for_person"]  # 안전한 답이 분석을 멈추게 하지 않는다
    # 30명이면 나눌 수는 있다 — '처음 보는 대상'이 분석을 멈추지 않고 주의로 남는다
    many = df.assign(patient_id=np.repeat(np.arange(30), 20))
    new = diagnose(many, {}, target="y", answers={"entity:patient_id": "new"})
    assert not new["stopped_by_answer"] and any(f["code"] == "group_split" for f in new["findings"])
    plain = diagnose(df, {}, target="y", answers={"entity:patient_id": "none"})
    assert not plain["stopped_by_answer"] and plain["plan"].get("group_column") is None


def test_only_gate_questions_are_asked_twice():
    report = diagnose(_table(), {}, target="해지")
    calm = {"id": "x:1", "kind": "single", "options": [{"value": "a", "label": "가"}, {"value": "b", "label": "나"}],
            "title": "t", "why": "w", "for_person": "", "hard_to_know": False, "safe": "a", "changes": [],
            "by_target": False, "blocking": True}  # fmt: skip
    gate = {**calm, "id": "x:2", "changes": ["missing"]}
    assert not is_gate(calm) and is_gate(gate)
    sent: list[str] = []

    async def ask(rules, text, limit):
        sent.append(text)
        return {f"질문 {n}": {"why": "", "answer": 1} for n in (1, 2)}

    asyncio.run(decide(ask, report, [calm], Masker({}), ""))
    assert len(sent) == 1  # 표를 바꾸지 않는 질문은 한 번만
    sent.clear()
    asyncio.run(decide(ask, report, [gate], Masker({}), ""))
    assert len(sent) >= 2  # 관문 질문은 보기를 뒤집어 한 번 더


def test_one_clock_runs_through_every_round_and_counts_each_step():
    clock = Clock()
    clock.step = "S6"
    clock.spend("가" * 100, "나" * 20)
    clock.step = "S11"
    clock.spend("x" * 50)
    again = Clock.resume(clock.saved())  # 사람의 답을 듣고 다시 볼 때 이어서 센다
    assert round(again.used, 1) == round(clock.used, 1) > 0
    assert again.by_step["S6"][0] == 1 and again.by_step["S11"][0] == 1
    assert Clock.resume({"used": "x", "by_step": {"S6": [1]}}).used == 0  # 모양이 다르면 처음부터
    assert Clock.resume(None).used == 0


def test_symbols_in_english_names_become_words():
    assert ascii_name("A+B") == "a_plus_b" and ascii_name("A-B") == "a_b"
    assert ascii_name("Rate%") == "rate_pct" and ascii_name("Ticket #") == "ticket_no"
    assert ascii_name("x<=5") == "x_le_5"


def test_a_later_round_keeps_counting_but_still_lets_the_ai_look_at_new_questions():
    """앞 차례에 5분을 다 썼어도, 사람의 답으로 새로 생긴 질문을 AI 가 하나도 못 보고 모두 사람에게 넘기지 않는다."""
    again = Clock.resume({"used": 310, "by_step": {"S6": [9, 200.0]}})
    assert again.total == 310 and again.used <= 90 and not again.stopped()
    again.step = "S10"
    again.spend("가" * 10)
    assert again.saved()["used"] > 310 and again.by_step["S6"] == [9, 200.0]


def test_an_old_saved_diagnosis_without_step_numbers_still_gets_a_step_log():
    old = {
        "questions": [{"id": "copies", "blocking": True, "answer": None, "phase": 1}],
        "findings": [{"code": "few_rows", "level": "reject", "step": 8}],
        "verdict": {"level": "reject"},
    }
    log = {x["step_id"]: x for x in steps.step_log(old)}
    assert log["S9"]["status"] == "waiting" and log["S12"]["status"] == "rejected"


def test_a_rare_99_far_above_real_ages_is_still_asked_about():
    """나이 18~65 옆의 99 가 2% — 드물어도 9 로만 된 동떨어진 값은 묻는다(실제 값으로 조용히 남지 않게)."""
    rng = np.random.default_rng(5)
    age = rng.integers(18, 66, 1000)
    age[rng.random(1000) < 0.02] = 99
    df = pd.DataFrame({"나이": age, "요금": rng.normal(50, 10, 1000).round(1), "해지": rng.integers(0, 2, 1000)})
    ids = {q["id"] for q in diagnose(df, {}, target="해지")["questions"]}
    assert "code:나이=99" in ids


def test_a_step_that_stopped_or_was_cut_short_is_never_written_as_done():
    """찾은 것이 없다고 '끝'이 아니다 — 멈춤·못 봄·오지 못함·시간에 줄임을 그대로 적고, 멈춤·못 봄은 통과를 막는다."""
    d = diagnose(_table(), {}, target="해지")
    d = {**d, "held_steps": ["S9"], "agent_done": False}
    log = steps.step_log(d, {"S10": {"time_cut": ["time_cut"]}, "S11": {"single_vote": ["single_vote"]}})
    by = {x["step_id"]: x for x in log}
    assert by["S9"]["status"] in ("held", "waiting")
    assert by["S6"]["status"] in ("skipped", "waiting") and by["S8"]["status"] in ("skipped", "waiting")
    assert by["S10"]["status"] in ("time_cut", "waiting") and by["S11"]["status"] in (
        "single_vote",
        "skipped",
        "waiting",
    )
    # 멈췄거나 AI 가 보지 못한 단계만 통과를 막는다. 시간에 줄인 단계(S10)는 장부에 드러나고 판정은 올리지 않는다
    blocking = {x["step_id"] for x in steps.unfinished_alters(log)}
    assert {"S9", "S11"} <= blocking and ("S10" not in blocking or by["S10"]["status"] == "waiting")
    gone = steps.step_log({**d, "verdict": {"level": "reject"}, "agent_done": True, "held_steps": []})
    after = gone[steps.STEP_IDS.index("S12") + 1 :]
    assert all(x["status"] != "done" or x["question_ids"] or x["findings"] for x in after)


def test_the_wall_clock_and_shortcuts_carry_over_to_the_next_round():
    clock = Clock()
    clock.note("time_cut", "S10")
    clock.note("time_cut", "S10")
    saved = {**clock.saved(), "wall": 1000.0}
    again = Clock.resume(saved)
    assert again.shortcuts == {"S10": ["time_cut"]}
    assert again.wall() >= 1000 and again.stopped()  # 1단계 전체 상한은 차례를 넘어 이어진다
    assert again.for_one_answer() == Clock.resume(None).for_one_answer() or again.for_one_answer() > 0


def test_intent_answers_reach_the_plan():
    notes = read_notes({"about": "", "goal": "", "version": 3, "when": "before"})
    d = diagnose(_table(), {}, target="해지", answers=intent_answers(notes))
    assert d["plan"].get("intent") == {"when": "before"}
