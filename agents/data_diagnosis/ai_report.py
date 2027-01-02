"""AI 가 조사를 마치고 낸 답 — 정해진 모양으로 옮기고, 앞 조사와 합치고, 믿을 수 있는 것만 넘긴다."""

from __future__ import annotations

import re
from typing import Any

from agents.data_diagnosis.diagnosis_tools import DiagnosisTools
from pipelines.tabular_ml.diagnosis.analysis_type_checks import OTHER_ANALYSIS
from pipelines.tabular_ml.diagnosis.data_description import GUESSED, is_description_rejected, is_domain_confirmed
from pipelines.tabular_ml.diagnosis.meaning_questions import write_guess_as_answer

NO_END = 1e300  # 범위의 끝이 없다는 뜻. 무한대는 JSON 으로 저장할 수 없다


def looked_into(agent: dict[str, Any] | None) -> bool:
    """에이전트가 조사를 했는지. 연결이 안 됐거나 답을 내지 못한 조사는 진단으로 치지 않는다.

    ``cut`` 이 있으면 조사는 했지만, 남은 것을 정하다 연결이 끊긴 것이다.
    """
    return (agent or {}).get("status") in ("done", "out_of_steps")


def _read_text_list(value: Any) -> list[str]:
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


def read_ranges(value: Any) -> list[dict[str, Any]]:
    """AI 가 열의 뜻을 보고 말한 범위. {"column", "doubt": "range", "low", "high"} 의 목록."""
    out = []
    for column, said in value.items() if isinstance(value, dict) else ():
        if isinstance(said, str):  # "[0, 24]" 나 "0 ~ 24" 처럼 글로 적기도 한다
            said = [None if x == "null" else float(x) for x in re.findall(r"null|(?<![\d.])-?\d+(?:\.\d+)?", said)]
        if not isinstance(said, list) or len(said) != 2:
            continue
        ends = [_read_range_end(v) for v in said]
        low, high = (-NO_END if ends[0] is None else ends[0]), (NO_END if ends[1] is None else ends[1])
        if low < high and (ends[0] is not None or ends[1] is not None):
            out.append({"column": str(column), "doubt": "range", "why": "", "low": low, "high": high})
    return out


def _read_range_end(value: Any) -> float | None:
    """범위의 한쪽 끝. 숫자가 아니거나 무한대·터무니없이 큰 수면 끝이 없는 것으로 본다."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not abs(value) < NO_END:
        return None
    return float(value)


def build_agent_part(
    status: str, steps: list[dict[str, Any]], answer: dict[str, Any], kit: DiagnosisTools, report: dict[str, Any]
) -> dict[str, Any]:
    """에이전트의 마지막 답을 정해진 모양으로 옮긴다. 자료에 없는 열과 모양이 다른 값은 버린다.

    무슨 자료인지와 열의 뜻은 조사 전에 따로 파악했으므로 ``with_understanding`` 이 채운다.
    """
    target = answer.get("target")
    if status == "out_of_steps" and not answer:
        status = "failed"  # 차례를 다 쓰고도 결론을 내지 못했다 — 진단으로 치지 않는다
    if status in ("done", "out_of_steps") and not kit.looked:
        status = "failed"  # 자료를 한 번도 들여다보지 않은 답이다
    asked = {q["column"] for q in kit.questions if q["doubt"] == "late"}
    late = [
        {"column": c, "doubt": "late", "why": why}
        for c, why in read_late_columns(answer.get("late_columns")).items()
        if c in kit.facts and c not in asked
    ]
    return {
        "status": status,
        "steps": steps,
        "report": {
            "analysis": _read_analysis_type(answer.get("analysis")),
            "target": target if isinstance(target, str) and target in report["target_options"] else None,
            "target_reason": str(answer.get("target_reason") or "")[:300],
        },
        "questions": [
            *(q for q in kit.questions if q["column"] not in {x["column"] for x in late}),
            *late,
            *(q for q in read_ranges(answer.get("possible_range")) if q["column"] in kit.facts),
        ],
        "cautions": kit.notes,
        "past_cases": [c for c in _read_text_list(answer.get("past_cases")) if c in kit.cited],
    }


def _read_analysis_type(value: Any) -> str:
    """에이전트가 적은 분석 종류. 'recommend(추천)' 처럼 설명을 붙여 적어도 읽는다."""
    word = str(value or "").strip().lower().split("(")[0].strip()
    return word if word in OTHER_ANALYSIS else "predict" if word == "predict" else ""


def join_agent_parts(old: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """타깃이 바뀌어 다시 조사해도 앞 조사에서 묻고 적어 둔 것은 남긴다 — 사람이 뺀 열이 되살아나지 않게."""
    if not old:
        return new
    asked = {(q["column"], q["doubt"] == "range") for q in new["questions"]}
    noted = {c["text"] for c in new["cautions"]}
    return {
        **new,
        "steps": [*(s for s in old.get("steps") or [] if s not in new["steps"]), *new["steps"]],
        "questions": [q for q in old.get("questions") or [] if (q["column"], q["doubt"] == "range") not in asked]
        + new["questions"],
        "cautions": [c for c in old.get("cautions") or [] if c["text"] not in noted] + new["cautions"],
        "past_cases": list(dict.fromkeys([*(old.get("past_cases") or []), *new["past_cases"]])),
    }


def no_investigation(status: str) -> dict[str, Any]:
    """조사를 시작하지도 못했다 — 열의 뜻을 파악하다 연결이 끊겼다."""
    return {"status": status, "steps": [], "report": {}, "questions": [], "cautions": [], "past_cases": []}


def meanings_of(known: dict[str, Any] | None) -> dict[str, str]:
    """{열: 뜻}. 모르는 열은 들어가지 않는다."""
    return {
        c: f"{v['meaning']} ({v['unit']})" if v.get("unit") and v["unit"] not in v["meaning"] else v["meaning"]
        for c, v in ((known or {}).get("columns") or {}).items()
        if v["meaning"]
    }


_ID_WORDS = re.compile(r"(?:번호|식별자?|식별 ?값|아이디|ID|이름|명칭|성명)$")


def id_like_columns(known: dict[str, Any] | None) -> list[str]:
    """AI 가 하나를 가리키는 번호나 이름으로 본 열 — 열의 종류(id·name)나 뜻의 끝말('학구 번호')로."""
    return [
        c for c, v in ((known or {}).get("columns") or {}).items()
        if v.get("type") in ("id", "name") or _ID_WORDS.search((v.get("meaning") or "").strip())
    ]  # fmt: skip


def unknown_columns(known: dict[str, Any] | None) -> list[str]:
    return [c for c, v in ((known or {}).get("columns") or {}).items() if v["state"] == "unknown"]


def columns_to_confirm(known: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """AI 가 짐작했을 뿐이라 사람에게 맞는지 물을 열 → 짐작한 뜻과 같은 답을 쓸 묶음.

    이미 답한 열도 원래 짐작과 함께 남긴다 — 답을 바꾸려고 다시 열었을 때 사람의 답을 AI 의 짐작처럼 보이지 않게.
    """
    out = {}
    for c, v in ((known or {}).get("columns") or {}).items():
        guess = v.get("was") or v
        if guess.get("ask") and guess["state"] == "guess":
            out[c] = {"guess": write_guess_as_answer(guess), "family": guess.get("family") or []}
    return out


def with_understanding(agent: dict[str, Any] | None, understood: dict[str, Any] | None) -> dict[str, Any] | None:
    """파악한 자료의 뜻을 조사 결과에 싣는다. 판정과 뒤 단계는 여기서 읽는다."""
    if not agent:
        return agent
    about = (understood or {}).get("about") or {}
    what = about.get("what") or ""
    said = {
        "domain": about.get("domain") or "",
        "summary": what + ("." if what and not what.endswith((".", "다", "요")) else ""),
        "row_meaning": about.get("row") or "",
        "column_meanings": meanings_of(understood),
        "unsure_columns": unknown_columns(understood),
        "confirm_columns": columns_to_confirm(understood),
        "id_like": id_like_columns(understood),
    }
    return {**agent, "report": {**(agent.get("report") or {}), **said}}


def understanding_text(agent_report: dict[str, Any]) -> str:
    """사람이 맞는지 확인할 AI 의 설명."""
    summary, row = agent_report.get("summary"), agent_report.get("row_meaning")
    return f"{summary} 한 행의 뜻: {row or '알아내지 못함'}" if summary else ""


def trusted_report(report: dict[str, Any]) -> dict[str, Any]:
    """뒤 단계에 넘길 AI 의 설명. 사람이 틀렸다고 한 것은 '무슨 자료인지'이므로 그 설명만 빼고, 열의 뜻은 남긴다."""
    said = (report.get("agent") or {}).get("report") or {}
    if is_description_rejected(report):
        said = {**said, "domain": "", "summary": "", "row_meaning": ""}
    return {
        **said, "column_meanings": _mark_guessed_meanings(said.get("column_meanings") or {}, report),
        "domain_confirmed": is_domain_confirmed(report),  # 아니면 뒤 단계는 분야·요약을 사실 문장에 쓰지 않는다
    }  # fmt: skip


def _mark_guessed_meanings(meanings: dict[str, str], report: dict[str, Any]) -> dict[str, str]:
    """짐작한 뜻에는 짐작이라고 적는다 — 뒤 단계가 확인된 사실로 읽지 않게."""
    known = (report.get("understood") or {}).get("columns") or {}
    wrong = is_description_rejected(report)

    def is_sure_meaning(column: str) -> bool:
        k = known.get(column) or {}
        return k.get("state") == "sure" and (not wrong or k.get("basis") != "name")

    return {c: m if is_sure_meaning(c) or m.endswith(GUESSED) else m + GUESSED for c, m in meanings.items()}
