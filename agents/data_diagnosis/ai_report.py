"""AI 가 조사를 마치고 낸 답 — 정해진 모양으로 옮기고, 앞 조사와 합치고, 믿을 수 있는 것만 넘긴다."""

from __future__ import annotations

import re
from typing import Any

from agents.data_diagnosis.diagnosis_tools import DiagnosisTools
from pipelines.tabular_ml.diagnosis.analysis_type_checks import OTHER_ANALYSIS

NO_END = 1e300  # 범위의 끝이 없다는 뜻. 무한대는 JSON 으로 저장할 수 없다


def looked_into(agent: dict[str, Any] | None) -> bool:
    """에이전트가 조사를 했는지. 연결이 안 됐거나 답을 내지 못한 조사는 진단으로 치지 않는다.

    ``cut`` 이 있으면 조사는 했지만, 남은 것을 정하다 연결이 끊긴 것이다.
    """
    return (agent or {}).get("status") in ("done", "out_of_steps")


def _texts(value: Any) -> list[str]:
    """LLM 이 목록 대신 다른 모양을 줘도 글자 목록으로 읽는다."""
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def read_late_columns(value: Any) -> dict[str, str]:
    """{열: 이유}. LLM 이 이름만 적어도 읽는다."""
    out = {}
    for item in value if isinstance(value, list) else []:
        column = item.get("column") if isinstance(item, dict) else item
        if isinstance(column, str):
            out[column] = str(item.get("why") or "")[:240] if isinstance(item, dict) else ""
    return out


def read_when_known(value: Any) -> dict[str, str]:
    """언제 적히는 값인지 답한 것 가운데 '일이 끝나야 적힌다(after)'고 한 열과 이유."""
    out = {}
    for column, said in value.items() if isinstance(value, dict) else ():
        text = str(said)
        last = max(("before", "after"), key=text.lower().rfind)  # 이유를 먼저 쓰고 끝에 고른다
        if last in text.lower() and last == "after":
            out[str(column)] = re.sub(r"\s*(?:→|->|=>)?\s*after\b.*$", "", text, flags=re.I | re.S).strip()[:240]
    return out


def read_ranges(value: Any) -> list[dict[str, Any]]:
    """AI 가 열의 뜻을 보고 말한 범위. {"column", "doubt": "range", "low", "high"} 의 목록."""
    out = []
    for column, said in value.items() if isinstance(value, dict) else ():
        if isinstance(said, str):  # "[0, 24]" 나 "0 ~ 24" 처럼 글로 적기도 한다
            said = [None if x == "null" else float(x) for x in re.findall(r"null|(?<![\d.])-?\d+(?:\.\d+)?", said)]
        if not isinstance(said, list) or len(said) != 2:
            continue
        ends = [_end(v) for v in said]
        low, high = (-NO_END if ends[0] is None else ends[0]), (NO_END if ends[1] is None else ends[1])
        if low < high and (ends[0] is not None or ends[1] is not None):
            out.append({"column": str(column), "doubt": "range", "why": "", "low": low, "high": high})
    return out


def _end(value: Any) -> float | None:
    """범위의 한쪽 끝. 숫자가 아니거나 무한대·터무니없이 큰 수면 끝이 없는 것으로 본다."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not abs(value) < NO_END:
        return None
    return float(value)


def build_agent_part(
    status: str, steps: list[dict[str, Any]], answer: dict[str, Any], kit: DiagnosisTools, report: dict[str, Any]
) -> dict[str, Any]:
    """에이전트의 마지막 답을 정해진 모양으로 옮긴다. 자료에 없는 열과 모양이 다른 값은 버린다."""
    meanings = answer.get("column_meanings")
    meanings = meanings if isinstance(meanings, dict) else {}
    target = answer.get("target")
    if status == "out_of_steps" and not answer.get("summary"):
        status = "failed"  # 차례를 다 쓰고도 무슨 자료인지 답하지 못했다 — 진단으로 치지 않는다
    if status in ("done", "out_of_steps") and not kit.looked:
        status = "failed"  # 자료를 한 번도 들여다보지 않은 답이다
    asked = {q["column"] for q in kit.questions if q["doubt"] == "late"}
    late = [
        {"column": c, "doubt": "late", "why": why}
        for c, why in {
            **read_when_known(answer.get("when_known")),
            **read_late_columns(answer.get("late_columns")),
        }.items()
        if c in kit.facts and c not in asked
    ]
    return {
        "status": status,
        "steps": steps,
        "report": {
            "domain": str(answer.get("domain") or "")[:80],
            "summary": str(answer.get("summary") or "")[:400],
            "row_meaning": str(answer.get("row_meaning") or "")[:200],
            "analysis": _analysis(answer.get("analysis")),
            "target": target if isinstance(target, str) and target in report["target_options"] else None,
            "target_reason": str(answer.get("target_reason") or "")[:300],
            "column_meanings": {str(k): str(v)[:120] for k, v in meanings.items() if str(k) in kit.facts},
            "unsure_columns": [c for c in _texts(answer.get("unsure_columns")) if c in kit.facts],
        },
        "questions": [
            *(q for q in kit.questions if q["column"] not in {x["column"] for x in late}),
            *late,
            *(q for q in read_ranges(answer.get("possible_range")) if q["column"] in kit.facts),
        ],
        "cautions": kit.notes,
        "past_cases": [c for c in _texts(answer.get("past_cases")) if c in kit.cited],
    }


def _analysis(value: Any) -> str:
    """에이전트가 적은 분석 종류. 'recommend(추천)' 처럼 설명을 붙여 적어도 읽는다."""
    word = str(value or "").strip().lower().split("(")[0].strip()
    return word if word in OTHER_ANALYSIS else "predict" if word == "predict" else ""


def join_agent_parts(old: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """타깃이 바뀌어 다시 조사해도 앞 조사에서 묻고 적어 둔 것은 남긴다 — 사람이 뺀 열이 되살아나지 않게."""
    if not old:
        return new
    asked = {(q["column"], q["doubt"] == "range") for q in new["questions"]}
    noted = {c["text"] for c in new["cautions"]}
    before, after = old.get("report") or {}, new["report"]
    return {
        **new,
        "questions": [q for q in old.get("questions") or [] if (q["column"], q["doubt"] == "range") not in asked]
        + new["questions"],
        "cautions": [c for c in old.get("cautions") or [] if c["text"] not in noted] + new["cautions"],
        "past_cases": list(dict.fromkeys([*(old.get("past_cases") or []), *new["past_cases"]])),
        "report": {
            **{k: after[k] or before.get(k) for k in ("domain", "summary", "row_meaning")},
            "analysis": after["analysis"],
            "target": after["target"],
            "target_reason": after["target_reason"],
            "column_meanings": {**(before.get("column_meanings") or {}), **after["column_meanings"]},
            "unsure_columns": list(dict.fromkeys([*(before.get("unsure_columns") or []), *after["unsure_columns"]])),
        },
    }


def understanding_text(agent_report: dict[str, Any]) -> str:
    """사람이 맞는지 확인할 AI 의 설명."""
    summary, row = agent_report.get("summary"), agent_report.get("row_meaning")
    return f"{summary} 한 행의 뜻: {row or '알아내지 못함'}" if summary else ""


def trusted_report(report: dict[str, Any]) -> dict[str, Any]:
    """뒤 단계에 넘길 AI 의 설명. 사람이 틀렸다고 하면 넘기지 않는다."""
    if report["answers"].get("understanding") == "wrong":
        return {}
    return (report.get("agent") or {}).get("report") or {}
