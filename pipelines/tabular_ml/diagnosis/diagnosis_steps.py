"""1단계 진단의 고정 단계 — 어떤 표든 같은 순서로 하나씩 본다.

앞 단계는 사실만 재고(판정하지 않는다), 열의 뜻·하려는 일·맞힐 값·한 행의 단위를 안 뒤에 값과 누출을 판정한다.
열 이름은 진단 내내 원래 이름을 쓰고, 영어 소문자 이름은 S13 에서 한 번 정해 2단계로 넘길 때 적용한다.

질문·찾은 것마다 어느 단계의 것인지(step_id)를 붙이고, 단계마다 결과를 한 줄로 남긴다(build_step_log).
문제가 생기면 어느 단계에서, 무엇에 기대어 생겼는지 보인다.
"""

from __future__ import annotations

from typing import Any, TypedDict


class Step(TypedDict):
    id: str
    name: str
    asks: str  # 이 단계가 답하는 질문
    needs: tuple[str, ...]  # 이 단계가 기대는 앞 단계
    ai: bool  # AI 가 판단하는 단계
    person: str  # 반드시 사람에게 묻는 경우('' 이면 없음)


STEPS: tuple[Step, ...] = (
    {"id": "G0", "name": "분석할 수 있는 파일인가", "asks": "읽을 수 있고 크기·형식이 범위 안인가",
     "needs": (), "ai": False, "person": ""},
    {"id": "S1", "name": "파일 결합·기준 표", "asks": "어느 표를 기준으로, 다른 표를 어떻게 잇나",
     "needs": ("G0",), "ai": False, "person": "다른 표를 이을 때"},
    {"id": "S2", "name": "읽기", "asks": "머리줄·합계 줄·설명 줄·합친 칸을 바르게 읽었나",
     "needs": ("S1",), "ai": False, "person": "어떻게 읽을지 애매할 때"},
    {"id": "S3", "name": "크기·형식", "asks": "행·열 수와 열마다 숫자·글자·날짜",
     "needs": ("S2",), "ai": False, "person": "날짜 순서·숫자 표기가 애매할 때"},
    {"id": "S4", "name": "개인정보", "asks": "가려야 할 열",
     "needs": ("S3",), "ai": False, "person": "사람 이름으로 보이는 열"},
    {"id": "S5", "name": "사실 재기", "asks": "결측·빈값·무응답 모양·튀는 값·중복·상수·번호 열 후보(판정하지 않음)",
     "needs": ("S3", "S4"), "ai": False, "person": ""},
    {"id": "S6", "name": "분야·열의 뜻", "asks": "무슨 자료이고 열마다 무슨 뜻·단위인가",
     "needs": ("S5",), "ai": True, "person": "분야 실마리가 없거나 뜻을 모를 때"},
    {"id": "S7", "name": "하려는 일", "asks": "무엇을, 언제 예측하고, 어느 기간을 맞히고, 무엇이면 성공인가",
     "needs": ("G0",), "ai": False, "person": "항상(답이 없으면 가정으로 표시)"},
    {"id": "S8", "name": "맞힐 값(타겟)", "asks": "무엇을 맞히나",
     "needs": ("S6", "S7"), "ai": True, "person": "후보가 비슷하거나 AI 두 답이 엇갈릴 때"},
    {"id": "S9", "name": "한 행의 단위", "asks": "한 행이 무엇이고 같은 대상·같은 행이 되풀이되나",
     "needs": ("S6", "S8"), "ai": True, "person": "같은 대상이 되풀이될 때"},
    {"id": "S10", "name": "값 판정", "asks": "S5 후보가 결측 표시·잘못 적은 값·실제 값 중 무엇인가",
     "needs": ("S6", "S9"), "ai": True, "person": "값을 바꾸는데 계산이 받치지 않을 때"},
    {"id": "S11", "name": "누출·시점", "asks": "예측할 때 아직 모르는 열이 있나",
     "needs": ("S7", "S8", "S9"), "ai": True, "person": "맞힐 값을 꽤 잘 맞히는 열"},
    {"id": "S12", "name": "분석할 수 있나 — 최종", "asks": "통과·주의·보류·거절",
     "needs": ("S8", "S9", "S10", "S11"), "ai": False, "person": "답을 바꾸면 살릴 수 있을 때"},
    {"id": "S13", "name": "열 이름 영어 소문자", "asks": "원래 이름 → 새 이름(2단계로 넘길 때 적용)",
     "needs": ("S6",), "ai": True, "person": ""},
    {"id": "S14", "name": "데이터 사전·품질 보고", "asks": "열마다 뜻과 찾은 문제(고치지 않고 목록으로)",
     "needs": ("S12",), "ai": False, "person": ""},
    {"id": "S15", "name": "주제", "asks": "AI 추천 3개 + 직접 입력",
     "needs": ("S7", "S8", "S12"), "ai": True, "person": "항상(팝업)"},
)  # fmt: skip

STEP_IDS = tuple(s["id"] for s in STEPS)

# 질문 번호의 앞부분(':' 앞) → 단계
_QUESTION_STEP = {
    "sheet": "S1", "combine": "S1",
    "header_two": "S2", "header_guess": "S2", "header_maybe": "S2", "row_names_maybe": "S2", "last_name_missing": "S2",
    "side_by_side": "S2", "long_table": "S2", "merged_numbers": "S2", "comma": "S2", "total_rows": "S2",
    "hidden_totals": "S2", "fill": "S2", "test_rows": "S2", "shifted_rows": "S2", "reversals": "S2",
    "dateorder": "S3", "datemixed": "S3", "number": "S3", "point": "S3", "decimal": "S3", "unit": "S3",
    "datenumber": "S3",
    "pii": "S4",
    "summary_table": "S12",
    "about_data": "S6", "meaning": "S6", "nameless": "S6", "understanding": "S6", "collection": "S6",
    "purpose": "S7", "intent_when": "S7", "intent_horizon": "S7", "intent_success": "S7",
    "target": "S8", "target_kind": "S8", "target_blank": "S8", "target_many": "S8", "target_spelling": "S8",
    "target_tags": "S8", "rare": "S8", "survival": "S8", "wide_series": "S8", "only_ids": "S8", "only_time": "S8",
    "censoring": "S8",
    "entity": "S9", "hidden_entity": "S9", "grid": "S9", "row_time": "S9", "row_date": "S9", "copies": "S9",
    "id_like": "S9", "independent": "S9",
    "code": "S10", "range": "S10", "scale": "S10", "future": "S10", "reversed": "S10", "blank_words": "S10",
    "agent": "S10",
    "leak": "S11", "future_cols": "S11",
}  # fmt: skip

# 찾은 것의 코드 → 단계. 없으면 옛 번호(1~8)로 짐작한다
_FINDING_STEP = {
    "not_tables": "S1", "joined": "S1", "linked": "S1", "not_combined": "S1", "combine_skipped": "S1",
    "key_twice": "S1",
    "test_rows": "S2", "shifted_rows": "S2", "reversals": "S2", "broken_dates": "S3", "one_value_pile": "S10",
    "encoding": "S2", "no_header": "S2", "header_maybe": "S2", "hidden_cells": "S2", "note_rows": "S2",
    "total_rows": "S2", "hidden_totals": "S2", "reshaped": "S2", "upside_down": "S2", "skipped": "S2",
    "number_date": "S3", "date_mixed": "S3", "unread_date": "S3", "mixed_values": "S3", "mixed_types": "S3",
    "mixed_times": "S3", "mixed_units": "S3", "zones": "S3", "month_only": "S3",
    "unit_by_column": "S3", "text_columns": "S3",
    "only_text": "S3",
    "pii": "S4",
    "empty": "S5", "constant": "S5", "near_constant": "S5", "missing_high": "S5", "missing_some": "S5",
    "outliers": "S5", "label_variants": "S5", "high_cardinality": "S5", "skewed": "S5", "same_columns": "S5",
    "blank": "S5", "imbalance": "S5", "drift": "S5", "capped": "S5", "over_midnight": "S5",
    "meaning_mismatch": "S6", "agent": "S6",
    "target_missing": "S8", "target_bad": "S8", "small_class": "S8", "other_outcomes": "S8", "ordered": "S8",
    "count": "S8", "percent": "S8", "ratio": "S8", "few_runs": "S8", "survival": "S8", "wide_series": "S8",
    "only_ids": "S8", "only_time": "S8", "split_answer": "S8", "two_in_one": "S8",
    "entity": "S9", "entity_few": "S9", "entity_once": "S9", "group_split": "S9", "hidden_entity": "S9", "grid": "S9",
    "no_entity_id": "S9",
    "target_per_entity": "S9", "time_order": "S9", "time_twice": "S9", "time_gaps": "S9", "sorted": "S9",
    "copies": "S9", "copies_small": "S9", "id_like": "S9", "linked_id": "S9", "same_by_chance": "S9",
    "impossible": "S10", "infinite": "S10", "unit_mix": "S10", "future_date": "S10", "dates_reversed": "S10",
    "partial": "S10", "answer_lost": "S10", "not_yet_rows": "S10",
    "leak_pair": "S11", "leak_by_meaning": "S11", "too_good": "S11", "formula": "S11", "later_series": "S11",
    "contradiction": "S11", "excluded": "S11", "no_signal": "S11",
    "few_rows": "S12", "no_inputs": "S12", "no_target": "S12", "rows_small": "S12", "wide": "S12",
    "gather": "S12", "summary_report": "S12", "pair_matrix": "S12",
    # 점검 장부의 새 탐지기(value_shape_checks)
    "multi_value": "S5", "code_label_mix": "S5", "pct_mix": "S3", "unit_shift": "S10", "text_in_number": "S3",
    "duplicates": "S9", "test_split": "S8", "censoring": "S8", "later_date": "S11", "leak": "S11", "leak_check": "S11",
    # 표 읽기가 값을 어떻게 읽었는지(reading_notes) — 머리줄·줄 모양은 S2, 값 해석은 S3
    "unreadable": "G0", "renamed": "S2", "header_guess": "S2", "two_row_header": "S2", "repeated_header": "S2",
    "unit_row": "S2", "maybe_totals": "S2", "hidden_missing": "S3", "maybe_missing": "S3", "open_date": "S3",
    "decimal_comma": "S3", "decimal_mixed": "S3", "point_thousands": "S3", "euro_amount": "S3", "paren_negative": "S3",
    "triangle_sign": "S3", "limits": "S3",
    "nested": "S3", "thousands": "S3", "shortened": "S3", "sign_last": "S3", "unit": "S3", "leading_zero": "S3",
    "code_like": "S3", "long_number": "S3", "swapped": "S10", "stuck": "S10", "numeric_code": "S3", "long_table": "S2",
    "side_by_side": "S2",
}  # fmt: skip

_OLD_STEP = {1: "S2", 2: "S2", 3: "S4", 4: "S5", 5: "S10", 6: "S9", 7: "S11", 8: "S12"}
_PHASE_STEP = {1: "S2", 2: "S6", 3: "S7", 4: "S6", 5: "S8"}  # 질문 차례(diagnosis_report) → 단계


def find_step_of_question(qid: str, phase: int | None = None) -> str:
    head = qid.split(":", 1)[0]
    return _QUESTION_STEP.get(head) or _PHASE_STEP.get(phase or 0, "S6")


def find_step_of_finding(code: str, old_step: int | None = None) -> str:
    return _FINDING_STEP.get(code) or _OLD_STEP.get(old_step or 0, "S5")


def is_known_question(qid: str) -> bool:
    return qid.split(":", 1)[0] in _QUESTION_STEP


def is_known_finding(code: str) -> bool:
    return code in _FINDING_STEP


# 단계 상태. 여러 개에 해당하면 먼저 적은 것이 된다.
#   rejected 이 단계에서 거절 · waiting 꼭 답해야 하는 질문이 남음 · held 고른 답 때문에 이 단계에서 멈춤
#   skipped AI 가 판정하지 못함(연결 끊김 등) · not_reached 앞에서 멈춰 이 단계까지 오지 못함
#   too_many 비슷한 질문이 많아 일부만 판정함
#   assumed 답이 없어 가정으로 진행함 · done 그 단계가 실제로 판정을 마침(문제가 없어 보인다는 뜻이 아니다)
PROBLEMS = ("rejected", "waiting", "held", "skipped", "not_reached", "too_many")
# 표·행·타겟·입력을 바꾸는 판단이 나는 단계 — 여기서 판정이 덜 끝나면 '통과'라고 하지 않는다
ALTERS_STEPS = ("S2", "S3", "S8", "S9", "S10", "S11")
_AI_STEPS_WHEN_OFFLINE = ("S6", "S8", "S11")  # AI 가 끊기면 판정하지 못하는 단계


def build_step_log(diagnosis: dict[str, Any], agent: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """단계마다 한 줄 — 무엇을 정했고, 누가 정했고, 무엇이 남았나.

    agent: 에이전트가 단계마다 남긴 것 {step_id: {"ai_calls", "elapsed_sec", "skipped", "too_many",
    "not_reached", "note"}}.
    찾은 것이 없다고 '끝'이 아니다 — 멈춘 단계(held), AI 가 못 본 단계(skipped), 오지 못한 단계(not_reached),
    질문이 많아 줄인 단계를 그대로 적는다.
    """
    agent = agent or {}
    questions = diagnosis.get("questions") or []
    findings = diagnosis.get("findings") or []
    level = (diagnosis.get("verdict") or {}).get("level")
    held = set(diagnosis.get("held_steps") or [])
    offline = diagnosis.get("agent_done") is False
    out = []
    for s in STEPS:
        mine_q = [q for q in questions if _get_question_step(q) == s["id"]]
        mine_f = [f for f in findings if _get_finding_step(f) == s["id"]]
        waiting = [q["id"] for q in mine_q if q.get("blocking") and q.get("answer") is None]
        rejected = [f["code"] for f in mine_f if f.get("level") == "reject"]
        by = sorted({q.get("by") or "default" for q in mine_q if q.get("answer") is not None or q.get("default")})
        assumed = [q["assumed"] for q in mine_q if q.get("answer") is None and q.get("assumed")]
        extra = agent.get(s["id"]) or {}
        if rejected:
            status = "rejected"
        elif waiting:
            status = "waiting"
        elif s["id"] in held:
            status = "held"
        elif extra.get("skipped") or offline and s["id"] in _AI_STEPS_WHEN_OFFLINE:
            status = "skipped"
        elif extra.get("not_reached"):
            status = "not_reached"
        elif extra.get("too_many"):
            status = "too_many"
        elif assumed:
            status = "assumed"
        else:
            status = "done"
        note = extra.get("note") or ""
        if offline and s["id"] in _AI_STEPS_WHEN_OFFLINE and not note:
            note = "AI 진단을 마치지 못해 이 단계를 판정하지 못했습니다."
        out.append({
            "step_id": s["id"], "name": s["name"], "needs": list(s["needs"]), "status": status,
            "decided_by": by, "question_ids": [q["id"] for q in mine_q], "waiting": waiting,
            "findings": [f["code"] for f in mine_f], "rejected": rejected, "assumptions": assumed,
            "ai_calls": int(extra.get("ai_calls") or 0), "elapsed_sec": round(float(extra.get("elapsed_sec") or 0), 1),
            "note": note,
        })  # fmt: skip
    if level == "reject" and not any(x["status"] == "rejected" for x in out):
        out[STEP_IDS.index("S12")]["status"] = "rejected"
    if level == "reject":  # 거절한 단계 뒤는 보지 않았다 — 판정할 것이 없던 단계를 '끝'이라 하지 않는다
        at = next(i for i, x in enumerate(out) if x["status"] == "rejected")
        for x in out[at + 1 :]:
            if x["status"] == "done" and not x["question_ids"] and not x["findings"]:
                x["status"] = "not_reached"
    return out


def list_unfinished_steps(log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """표·행·타겟을 바꾸는 단계 가운데 멈췄거나 AI 가 보지 못한 단계 — 있으면 '통과'가 아니다."""
    # 질문이 많아 줄인 것(too_many)은 장부에 드러나고 판정을 올리지 않는다.
    # 멈췄거나 AI 가 보지 못한 단계만 '통과'를 막는다
    return [
        x for x in log if x["step_id"] in ALTERS_STEPS and x["status"] in ("rejected", "waiting", "held", "skipped")
    ]


def _get_question_step(q: dict[str, Any]) -> str:
    """옛 진단의 질문에는 단계 번호가 없다 — 번호로 찾는다."""
    return q.get("step_id") or find_step_of_question(str(q.get("id") or ""), q.get("phase"))


def _get_finding_step(f: dict[str, Any]) -> str:
    return f.get("step_id") or find_step_of_finding(str(f.get("code") or ""), f.get("step"))


def find_first_problem(log: list[dict[str, Any]]) -> dict[str, Any] | None:
    """가장 앞에서 막힌 단계 — 문제가 어디서 생겼는지."""
    return next((x for x in log if x["status"] in PROBLEMS), None)
