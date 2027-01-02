"""진단 결과를 상태에 저장하고 꺼내기 — 저장 모양, 통과 표시, 다음 진단이 참고할 사례 글."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ada.core.stage_records import digest_of
from ada.core.state import PipelineState
from agents.data_diagnosis.ai_report import trusted_report
from pipelines.tabular_ml.diagnosis.data_profile_and_card import sanitize_for_serialization


def saved_diagnosis(state: Any) -> dict[str, Any]:
    tabular = (getattr(state, "category_extras", None) or {}).get("tabular") or {}
    return tabular.get("diagnosis") or {}


def next_round(previous: dict[str, Any]) -> int:
    """몇 번째 판정인지 — 화면이 방금 보낸 답의 결과인지 구분하는 데 쓴다."""
    return int(previous.get("round") or 0) + 1


def with_diagnosis(state: PipelineState, report: dict[str, Any]) -> PipelineState:
    extras = dict(state.category_extras or {})
    extras["tabular"] = {**(extras.get("tabular") or {}), "diagnosis": sanitize_for_serialization(report)}
    return state.with_update(category_extras=extras)


def make_diagnosis_fingerprint(file_id: str, answers: dict[str, Any], target: str | None) -> str:
    body = json.dumps([file_id, {**answers, "target": target}], ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def make_passed_mark(file_id: str, records: str, target: str) -> str:
    """통과한 진단의 표시 — 파일이나 세부 단계 기록이나 맞힐 열이 달라지면 달라진다."""
    return digest_of([file_id, records, target])[:16]


def validation_summary(report: dict[str, Any]) -> dict[str, Any]:
    level = report["verdict"]["level"]
    return {
        "is_valid": level in ("pass", "caution"),
        "errors": list(report["verdict"]["reasons"]),
        "warnings": [f["text"] for f in report["findings"] if f["level"] in ("caution", "strong")],
        "verdict": level,
    }


def unreadable_report(reason: str, file: str | None = None) -> dict[str, Any]:
    """표로 읽을 수 없는 파일 — 오류가 아니라 '거절'이라는 진단 결과다(G0). 업로드로 되돌린다."""
    return {
        "verdict": {"level": "reject", "label": "거절", "reasons": [reason], "back_to": "upload",
                    "problem_file": file},
        "table": {}, "columns": [], "target": None, "target_options": [], "inputs": [], "questions": [], "answers": {},
        "assumptions": [], "plan": {}, "agent": None, "gate": "G1",
        "findings": [{"step": 1, "step_id": "G0", "code": "unreadable", "level": "reject", "text": reason,
                      "columns": [], "fix": "엑셀에서 CSV(UTF-8)로 다시 저장해 올려 주세요."}],
    }  # fmt: skip


def case_summary(report: dict[str, Any]) -> str:
    """다음 진단이 참고할 한 덩어리 글. 실제 값은 넣지 않고 열 이름과 결정만 남긴다."""
    agent = trusted_report(report)
    plan, target = report["plan"], report["target"] or {}
    answered = [
        q for q in report["questions"] if q["answer"] is not None and q["id"] != "target" and q["kind"] != "text"
    ]
    by = {
        who: [f"{q['title']} → {_write_answer_label(q)}" for q in answered if q["by"] == who]
        for who in ("person", "ai")
    }
    parts = [
        f"주제: {(report.get('topic') or {}).get('title') or '미정'}",
        f"분야: {agent.get('domain') or '미확인'}. {agent.get('summary') or ''}",
        f"열: {', '.join(_add_meaning_to_name(c['name'], plan) for c in report['columns'][:25])}",
        f"예측: {target.get('name')} ({target.get('type')}), {report['table'].get('rows')}행",
        f"뺀 열: {', '.join(plan.get('exclude') or []) or '없음'}",
        f"사람의 결정: {' / '.join(by['person'][:8]) or '없음'}",
        f"AI 가 정한 것(사람이 확인하지 않음): {' / '.join(by['ai'][:6]) or '없음'}",
    ]
    return "\n".join(parts)[:1000]


def _add_meaning_to_name(name: str, plan: dict[str, Any]) -> str:
    meaning = (plan.get("meanings") or {}).get(name)
    return f"{name}({meaning})" if meaning else name


def _write_answer_label(q: dict[str, Any]) -> str:
    if q["by_target"] and not q["column"]:  # 정답의 뜻을 묻는 질문은 선택지 글에 실제 값이 들어 있다
        return str(q["answer"]) or "없음"
    return answer_label(q, q["answer"])


def answer_label(q: dict[str, Any], answer: Any) -> str:
    """고른 답을 화면에 보이는 글로."""
    labels = {o["value"]: o["label"] for o in q["options"]}
    picked = answer if isinstance(answer, list) else [answer]
    return ", ".join(str(labels.get(v, v)) for v in picked) or "없음"
