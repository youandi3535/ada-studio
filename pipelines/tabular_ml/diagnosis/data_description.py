"""1단계의 결과 — 이 자료가 무엇인지 적은 한 장의 설명서.

무슨 자료인지, **모든 열**의 뜻, 맞힐 값, 상태, 다음 단계들이 할 일을 담는다.
진단은 아무것도 고치지 않는다. 고칠 것(``fix``)은 전처리 단계가, 더 볼 것(``explore``)은 EDA 단계가 쓴다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker
from pipelines.tabular_ml.diagnosis.basic_facts import write_fact_lines
from pipelines.tabular_ml.diagnosis.column_checks import FAR_MOST, FAR_TIMES, is_number

_MAX_NUMBERS = 400  # 튀는 값을 찾은 열이 이만큼이면 그만 센다
GUESSED = " (추측)"  # 사람이 확인하지 않은 AI 의 짐작에 붙인다 — 뒤 단계가 사실로 읽지 않게

READY = {
    "ready": "바로 분석할 수 있음",
    "fixable": "고치면 분석할 수 있음",
    "ask": "확인이 필요해요",
    "known": "파악은 끝났지만 지금은 예측할 수 없음",
    "unfit": "분석할 수 없음",
}


def describe_data(report: dict[str, Any], odd: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """odd: 유난히 튀는 값이 있는 열(``list_far_values``)."""
    about = {} if is_description_rejected(report) else (report.get("understood") or {}).get("about") or {}
    columns = describe_every_column(report)
    target, level = report["target"] or {}, report["verdict"]["level"]
    fix = list_things_to_fix(report)
    waiting = "known" if report.get("beyond") else "ask"
    ready = "unfit" if level == "reject" else waiting if level == "hold" else "fixable" if fix else "ready"
    known = {c["name"]: c for c in columns}.get(target.get("name"), {})
    return {
        "what": about.get("what", ""), "domain": about.get("domain", ""), "row": about.get("row", ""),
        "who": about.get("who", ""), "purpose": about.get("purpose", ""),
        "domain_confirmed": is_domain_confirmed(report),
        "rows": report["table"].get("rows"), "cols": report["table"].get("cols"),
        "ready": ready, "ready_label": READY[ready],
        "target": {"name": target["name"], "type": target.get("type"), "meaning": known.get("meaning", "")}
        if target.get("name") else None,
        "facts": write_fact_lines(report.get("facts") or {}), "kinds": list_table_kinds(report),
        "columns": columns,
        "counts": count_known(columns),
        "watch": [f["text"] for f in report["findings"] if f["level"] == "strong"],
        "fix": fix, "explore": list_things_to_explore(report, odd or [], columns),
    }  # fmt: skip


def list_table_kinds(report: dict[str, Any]) -> list[str]:
    """어떤 모양의 자료인지. 여럿일 수 있고, 분석할 수 있는지를 가르지 않는다."""
    facts, codes = report.get("facts") or {}, {f["code"] for f in report["findings"]}
    marks = {
        "한 대상을 여러 번 적은 자료": facts.get("repeats"),
        "때를 함께 적은 자료": facts.get("period") or report["plan"].get("time_column"),
        "결과로 보이는 열이 여럿인 자료": "other_outcomes" in codes or facts.get("split_answer"),
    }
    return [k for k, v in marks.items() if v] or ["한 줄이 한 대상인 자료"]


def is_domain_confirmed(report: dict[str, Any]) -> bool:
    """무슨 분야·자료인지를 사람이 확인했는지. AI 의 짐작에 아무 말도 안 한 것은 확인이 아니다.

    확인: '이해한 내용이 맞나요?' 에 직접 '맞음', '어떤 자료인가요?' 에 직접 적음, 메모의 '어떤 자료인지' 칸,
    주제 팝업에서 지금 분야에 '맞아요'(domain_ok 에 그 분야 글이 남는다 — 분야가 바뀌면 다시 확인).
    업로드할 때 적은 요청(goal)은 목적이지 분야 확인이 아니다.
    """
    if is_description_rejected(report):
        return False
    answers = report.get("answers") or {}
    told = answers.get("about_data")
    if answers.get("understanding") == "right" or (isinstance(told, str) and told.strip() not in ("", "unknown")):
        return True
    if str((report.get("notes") or {}).get("about") or "").strip():
        return True
    domain = str(((report.get("understood") or {}).get("about") or {}).get("domain") or "").strip()
    return bool(domain) and report.get("domain_ok") == domain


def is_description_rejected(report: dict[str, Any]) -> bool:
    """무슨 자료인지 적은 설명을 사람이 틀렸다고 했는지."""
    return (report.get("answers") or {}).get("understanding") == "wrong"


def list_far_values(table: pd.DataFrame, report: dict[str, Any], masker: Masker) -> list[dict[str, Any]]:
    """열마다 가운데 절반에서 아주 멀리 떨어진 값의 수. 많은 것부터.

    long_tail: 그런 값이 너무 많아서, 튀는 값이 아니라 한쪽으로 길게 퍼진 열로 본다. 맨 뒤에 둔다.
    """
    out = []
    for c in report["columns"]:
        name, stats = c["name"], c.get("stats")
        if not can_measure_far(c) or masker.hides(name) or name not in table:
            continue
        width = FAR_TIMES * (stats["q3"] - stats["q1"])
        low, high = stats["q1"] - width, stats["q3"] + width
        if (stats["min"] >= low and stats["max"] <= high) or not is_number(table[name]):
            continue
        values = table[name].replace([np.inf, -np.inf], np.nan)  # 무한대는 잰 값이 아니다
        below, above = int((values < low).sum()), int((values > high).sum())
        if below + above:
            share = (below + above) / max(1, int(values.notna().sum()))
            out.append({"name": name, "count": below + above, "low_count": below, "high_count": above,
                        "low": low, "high": high, "share": share, "long_tail": share > FAR_MOST})  # fmt: skip
        if len(out) >= _MAX_NUMBERS:
            break
    return sorted(out, key=lambda x: (x["long_tail"], -x["count"]))


def can_measure_far(column: dict[str, Any]) -> bool:
    """튀는 값을 잴 수 있는 열인지. 값이 몇 가지뿐이거나 대부분 같은 값이면 '멀다'를 잴 자가 없다."""
    stats = column.get("stats")
    return bool(stats) and column["role"] == "input" and column["n_unique"] >= 10 and stats["q3"] > stats["q1"]


def count_known(columns: list[dict[str, Any]]) -> dict[str, int]:
    """뜻을 어떻게 알았는지 세기 — 사람이 알려 준 것(told)과 이름으로 파악한 것(named)은 믿을 정도가 다르다."""
    out = {"told": 0, "named": 0, "guess": 0, "unknown": 0}
    for c in columns:
        out[("named" if c["basis"] == "name" else "told") if c["state"] == "sure" else c["state"]] += 1
    return out


def describe_every_column(report: dict[str, Any]) -> list[dict[str, Any]]:
    """모든 열의 사전. 뜻을 모르는 열도 '모름'으로 적는다."""
    known = (report.get("understood") or {}).get("columns") or {}
    told = report["plan"].get("meanings") or {}
    target, inputs = (report["target"] or {}).get("name"), set(report["inputs"])
    late, out = list_late_columns(report), []
    bulk = {q["column"] for q in report.get("questions") or [] if q.get("bulk")}  # 한 열씩 보지 않고 넘긴 뜻
    for c in report["columns"]:
        name = c["name"]
        k = known.get(name) or {"meaning": "", "unit": "", "codes": {}, "state": "unknown", "basis": "", "why": ""}
        if told.get(name):
            k = {**k, "meaning": told[name], "state": "sure", "basis": "person", "why": ""}
        use = "target" if name == target else "input" if name in inputs else "left_out" if target else "undecided"
        out.append(
            {"name": name, "meaning": k["meaning"], "unit": k["unit"], "codes": k["codes"], "state": k["state"],
             "basis": k["basis"], "why": k.get("why", ""), "kind": c["kind"], "role": c["role"],
             "missing": c["missing"], "n_unique": c["n_unique"], "pii": c.get("pii", ""), "use": use,
             "late": name in late, "bulk": name in bulk}
        )  # fmt: skip
    return out


def list_things_to_fix(report: dict[str, Any]) -> list[str]:
    """뒤 단계가 살펴볼 것 — 무엇이 있는지만 적는다. 어떻게 할지는 2단계가 살피고 3단계가 한다."""
    plan, columns = report["plan"], {c["name"]: c for c in report["columns"]}
    used = {*report["inputs"], (report["target"] or {}).get("name")}
    blank = sorted((c for c in columns.values() if c["n_missing"] and c["name"] in used), key=lambda c: -c["n_missing"])
    out = []
    if blank:
        out.append(f"빈칸이 있는 열: {_join_names([c['name'] for c in blank])}")
    if plan.get("missing_codes"):
        out.append("없다는 뜻으로 적은 값이 있는 열: " + _join_names(list(plan["missing_codes"])))
    if plan.get("valid_range"):
        out.append("있을 수 없는 값이 있는 열: " + _join_names(list(plan["valid_range"])))
    if plan.get("unit_scale"):
        out.append("단위가 섞인 열: " + _join_names(list(plan["unit_scale"])))
    if plan.get("point_thousands"):
        out.append("천 단위 표시로 점을 쓴 열: " + _join_names(list(plan["point_thousands"])))
    facts = report.get("facts") or {}
    if facts.get("units"):
        out.append("서로 단위가 다른 열: " + _join_names(facts["units"][0]["columns"]))
    if (facts.get("key") or {}).get("twice"):
        out.append("번호가 겹치는 열: " + _join_names(facts["key"]["columns"]))
    wrong = [f"{x['low']} > {x['high']}" for x in facts.get("upside_down") or []]
    wrong += [x["text"] for x in facts.get("computed") or [] if x["off"]]
    if wrong:
        out.append("서로 맞지 않는 값: " + _join_names(wrong))
    if plan.get("as_number"):
        out.append("글자가 섞인 숫자 열: " + _join_names(plan["as_number"]))
    ruled = [c for x in plan.get("value_calls") or [] if x["by"] == "rule" for c in x.get("columns") or []]
    if ruled:
        out.append("형식상 읽을 수 없는 값이 있는 열(원본에 그대로 있음): " + _join_names(list(dict.fromkeys(ruled))))
    spelled = [c["name"] for c in columns.values() if c["name"] in used and "label_variants" in _list_issue_codes(c)]
    if spelled:
        out.append("같은 값을 다르게 적은 열: " + _join_names(spelled))
    if plan.get("dedupe"):
        out.append("복사된 줄이 있음")
    same = [f["columns"] for f in report["findings"] if f["code"] == "same_columns"]
    if same:
        out.append("내용이 같은 열: " + " / ".join(_join_names(g) for g in same[:3]))
    late = list_late_columns(report)
    if late:
        out.append("결과가 나온 뒤에 적히는 열: " + _join_names([c for c in columns if c in late]))
    unread = [c for c in plan.get("exclude") or [] if c in columns and c not in late and c not in report["pii"]]
    if unread:
        out.append("읽을 수 없는 열: " + _join_names(unread))
    if report["pii"]:
        out.append("개인정보 열: " + _join_names(list(report["pii"])))
    return out


def list_things_to_explore(
    report: dict[str, Any], odd: list[dict[str, Any]], columns: list[dict[str, Any]]
) -> list[str]:
    """EDA 단계가 깊이 볼 것."""
    target, out = report["target"] or {}, []
    classes = target.get("classes") or []
    if len(classes) > 1 and classes[-1][1] < 0.2 * sum(n for _, n in classes):
        out.append(f"맞힐 값 ‘{target['name']}’이(가) 한쪽으로 치우친 정도")
    strong = [c for c, s in (target.get("scores") or {}).items() if s >= 0.3]
    if strong:
        out.append("맞힐 값과 관계가 깊은 열: " + _join_names(strong))
    far = [x["name"] for x in odd if not x["long_tail"]]
    if far:
        out.append("유난히 튀는 값이 실제 값인지: " + _join_names(far))
    tails = [x["name"] for x in odd if x["long_tail"]]
    if tails:
        out.append("한쪽으로 길게 퍼진 열을 어떻게 다룰지: " + _join_names(tails))
    often = sorted((c for c in columns if c["missing"] >= 0.2), key=lambda c: -c["missing"])
    if often:
        out.append("왜 많이 비었는지: " + _join_names([c["name"] for c in often]))
    vague = [c["name"] for c in columns if c["state"] == "unknown"]
    if vague:
        out.append("뜻을 모르는 열이 무엇을 말하는지: " + _join_names(vague))
    if report["plan"].get("time_column"):
        out.append(f"시간에 따라 달라지는지: {report['plan']['time_column']}")
    return out


def build_stage_record(report: dict[str, Any]) -> dict[str, Any]:
    """다음 단계들이 읽을 1단계의 모든 것 — 결과뿐 아니라 어떻게 그렇게 보았는지도 남긴다."""
    agent = report.get("agent") or {}
    asked = [q for q in report["questions"] if q["answer"] is not None]
    return {
        "name": "데이터 진단",
        "topic": report.get("topic"),
        "person_notes": report.get("notes") or {},
        "description": report["description"],
        "statistics": _collect_statistics(report),
        "verdict": report["verdict"],
        "decisions": [
            {"title": q["title"], "answer": _write_answer_label(q), "why": q["ai_why"], "by": q["by"]} for q in asked
        ],
        "process": [
            {
                "target": s.get("target") or "",  # 어느 열을 맞히려고 본 것인지
                "thought": s["thought"],
                "looked": [f"{a['label']} {a['on']}".strip() for a in s["actions"]],
            }
            for s in agent.get("steps") or []
        ],
        "findings": [{k: f[k] for k in ("level", "text", "columns")} for f in report["findings"]],
        "assumptions": report["assumptions"],
        "target": {k: v for k, v in (report["target"] or {}).items() if k in (
            "name", "type", "classes", "scores", "leaks", "rows", "missing", "n_unique", "event")},
        "past_cases": agent.get("past_cases") or [],
        # 2단계 이후가 1단계를 다시 하지 않고 이어받는 것 — 어떤 열을 어떻게 쓰기로 했는지와, 무엇을 확인했는지
        "plan": {k: v for k, v in (report.get("plan") or {}).items() if k in _CARRIED_PLAN},
        "inputs": list(report.get("inputs") or []),
        "columns": [{k: c[k] for k in ("name", "kind", "role", "missing", "n_unique") if k in c}
                    for c in report["columns"]],
        "rename": dict((report.get("plan") or {}).get("rename") or {}),
        "steps": [{k: s.get(k) for k in ("step_id", "name", "status", "decided_by", "elapsed_sec", "note")}
                  for s in report.get("step_log") or []],
        "ledger": _mask_ledger(report),
        "walk": report.get("walk") or [],  # 세부 단계마다 확인한 것과 사람의 답
    }  # fmt: skip


# 다음 단계로 넘기는 처리 계획 — 실제 값(개인정보)이 아니라 열 이름·규칙만 담긴 것
_CARRIED_PLAN = (
    "target",
    "target_rule",
    "time_column",
    "group_column",
    "group_purpose",
    "exclude",
    "id_columns",
    "as_number",
    "drop_test_rows",
    "drop_shifted_rows",
    "drop_reversals",
    "missing_codes",
    "valid_range",
    "unit_scale",
    "date_order",
    "point_thousands",
    "comma_decimals",
    "intent",
    "meanings",
    "sheet",
    "source_column",
    "rename",
    "split_column",
    "censoring",
    "blank_why",
    "limits",
    "directions",
    "links",
    "later",
    "target_aim",
    "same_labels",
    "relations",
    "kind_numbers",
    "look_when",
    "undated",
    "look_into",
)


def _mask_ledger(report: dict[str, Any]) -> dict[str, Any]:
    """점검 장부 — 개인정보로 본 열은 '개인정보' 칸 말고는 근거 글을 싣지 않는다(값이 섞일 수 있다)."""
    ledger = report.get("ledger") or {}
    pii = set(report.get("pii") or {}) | {c["name"] for c in report["columns"] if c.get("pii")}
    cells = []
    for c in ledger.get("cells") or []:
        if c.get("col") in pii and c["p"] != "pii":
            c = {k: v for k, v in c.items() if k != "why"}
        cells.append(c)
    return {"cells": cells, "summary": ledger.get("summary") or {}}


def _collect_statistics(report: dict[str, Any]) -> dict[str, Any]:
    """열마다 잰 값. 개인정보로 알아본 열과 줄마다 다른 글은 누구인지 드러날 수 있어 싣지 않는다."""
    out = {}
    for c in report["columns"]:
        if c.get("pii"):
            continue
        if c.get("stats"):
            out[c["name"]] = {k: float(f"{v:.6g}") for k, v in c["stats"].items()}
        elif c.get("top") and c["kind"] == "category" and c["n_unique"] <= report["table"]["rows"] / 2:
            out[c["name"]] = {"top": c["top"][:5]}
    return out


def _list_issue_codes(column: dict[str, Any]) -> set[str]:
    return {i["code"] for i in column["issues"]}


def list_late_columns(report: dict[str, Any]) -> set[str]:
    """예측하는 시점에는 알 수 없어 빼기로 한 열."""
    return {c for f in report["findings"] if f["code"] == "excluded" for c in f["columns"]}


def _write_answer_label(q: dict[str, Any]) -> str:
    labels = {o["value"]: o["label"] for o in q["options"]}
    picked = q["answer"] if isinstance(q["answer"], list) else [q["answer"]]
    return ", ".join(str(labels.get(v, v)) for v in picked)


def _join_names(names: list[str], limit: int = 4) -> str:
    more = f" 외 {len(names) - limit}개" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more
