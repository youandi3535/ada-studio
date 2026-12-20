"""조사할 때 AI 에게 주는 글 — 목표, 마지막에 낼 답의 모양, 기본 검진 요약."""

from __future__ import annotations

from typing import Any

from ada.security.pii_masking import Masker
from agents.data_diagnosis.saved_diagnosis import answer_label
from pipelines.tabular_ml.diagnosis.target_checks import NOTABLE

GOAL = """처음 보는 표를 진단해, 머신러닝으로 분석해도 되는 자료인지 판단할 근거를 모읍니다.
1) 무슨 자료이고 한 행이 무엇을 뜻하는지 알아냅니다.
2) 무엇을 예측하는 것이 자연스러운지 정하고 check_target 으로 확인합니다.
3) 예측하는 시점에는 알 수 없는 열(결과가 나온 뒤에 적히는 값)을 빠짐없이 찾습니다. 점수가 낮아도 열의 뜻을 보고
   의심합니다. 일이 끝나야 알 수 있는 걸린 시간·처리 건수·정산 금액도 여기에 듭니다.
   찾으면 note_doubt(doubt="late") 로 남기고 마지막 답의 late_columns 에도 적습니다.
4) 열 하나를 맞히는 분석으로 풀 수 있는지 봅니다. 맞힐 값이 없거나 추천·생존·글 분석이 맞는 자료면
   analysis 에 적고 target 은 null 로 둡니다.
5) 자동 검진이 놓친 문제(뜻이 이상한 값, 섞인 단위, 이름과 내용이 다른 열, 숨은 반복)를 찾습니다.
   몇몇 값만 이상하면 note_doubt(doubt="wrong", values=[그 값]) 로 남겨 열을 살립니다.
계산으로 알 수 없고 결과를 바꾸는 것만 note_doubt 로 남깁니다. 어떻게 할지는 조사가 끝난 뒤에 한꺼번에 정합니다.
조심할 점은 add_caution 으로 남깁니다."""

STRONGEST = 6  # 언제 적히는 값인지 꼭 답하게 할 열의 수
MAX_RANGES = 30  # 있을 수 있는 값의 범위를 답하게 할 열의 수
RANGE_RULES = """열의 뜻을 보고, 그 값이 현실에서 벗어날 수 없는 최솟값과 최댓값을 답합니다.
- 자료를 짐작하지 말고 물리·제도·상식의 한계로 정합니다. 예: 하루의 시간은 0~24, 비율(%)은 0~100, 사람의 나이는 0~120.
- 드물어도 있을 수 있는 값은 범위 안에 넣습니다. 한계가 없거나 확실하지 않으면 null.
- 살아 있는 사람의 혈압처럼 0 일 수 없는 값은 최솟값을 0 보다 크게 적습니다.
JSON 하나로만 답합니다: {"열 이름": [최솟값, 최댓값], ...}"""

FINISH = {
    "domain": "자료의 분야(짧게)",
    "summary": "무슨 자료인지 한두 문장",
    "row_meaning": "한 행이 뜻하는 것",
    "analysis": "predict(열 하나 맞히기) | cluster(묶기) | anomaly(정답 없이 이상 찾기) | recommend(추천) "
    "| survival(생존 분석) | causal(인과 분석) | text(글의 뜻)",
    "target": "예측할 열 이름. 정할 수 없으면 null",
    "target_reason": "그 열을 고른 근거 한 문장",
    "late_columns": [
        {"column": "결과가 나온 뒤에 적히는 열 이름", "why": "그렇게 본 이유. 그런 열이 없으면 빈 목록 []"}
    ],
    "column_meanings": {"열 이름": "뜻(한국어, 짧게). 열이 많으면 중요한 30개까지만"},
    "unsure_columns": ["이름과 값을 보고도 뜻을 알 수 없는 열 이름. 없으면 []"],
    "past_cases": ["참고한 과거 사례 번호"],
}


def finish_for(report: dict[str, Any]) -> dict[str, Any]:
    """마지막에 낼 답의 모양. 답을 잘 맞히는 열은 언제 적히는 값인지 하나씩 쓰게 한다 — 묻지 않으면 지나친다."""
    scores = (report["target"] or {}).get("scores") or {}
    strong = [c for c in sorted(scores, key=lambda c: -scores[c]) if scores[c] >= NOTABLE][:STRONGEST]
    out = dict(FINISH)
    if strong:
        how = "이 값은 언제 적히는지 한 구절 → before(예측하는 순간에 이미 적혀 있음) 또는 after(일이 끝나야 적힘)"
        out = {"when_known": dict.fromkeys(strong, how), **out}
    return out


def _wide_columns(report: dict[str, Any]) -> list[str]:
    """0 이 섞였거나 한쪽 끝이 유난히 먼 숫자 열 — 있을 수 없는 값이 숨어 있다면 이 가운데 있다."""
    asked = {q["id"] for q in report["questions"]}
    far: dict[str, float] = {}
    for c in report["columns"]:
        name, s = c["name"], c.get("stats")
        known = any(i == f"scale:{name}" or i.startswith(f"code:{name}=") for i in asked)
        if not s or c["role"] != "input" or c.get("pii") or c["n_unique"] < 8 or known:
            continue
        width = max(s["q3"] - s["q1"], 1e-12)
        ends = max(s["max"] - s["q3"], s["q1"] - s["min"]) / width
        if ends >= 1.5 or s["min"] <= 0:
            far[name] = ends + (10 if s["min"] <= 0 < s["q1"] else 0)
    return sorted(far, key=lambda c: -far[c])[:MAX_RANGES]


def write_range_question(report: dict[str, Any], guesses: dict[str, str]) -> str:
    """열의 뜻과 보통 값만 적은 글. 없으면 빈 글.

    자료의 가장 작은 값과 큰 값을 보이면 그대로 베껴 답하므로, 조사와 따로 묻고 그 값들을 감춘다.
    """
    meanings = {**guesses, **(report["plan"].get("meanings") or {})}
    stats = {c["name"]: c.get("stats") for c in report["columns"]}
    return "\n".join(
        f"- {c}: {meanings.get(c) or '이름으로 짐작'} (보통 값 {stats[c]['median']:.3g})" for c in _wide_columns(report)
    )


def describe_table(report: dict[str, Any], masker: Masker, asked: str) -> str:
    """무슨 표인지 — 목적, 크기, 열마다 종류와 값의 범위. 개인정보 값은 들어가지 않는다.

    앞부분이 같으면 모델이 읽어 둔 것을 다시 쓰므로, 진단하는 동안 바뀌는 것은 뒤에 적는다.
    """
    said = (report.get("agent") or {}).get("report") or {}
    lines = []
    for c in report["columns"][:80]:
        bits = [c["kind"], c["role"], f"종류 {c['n_unique']}", f"빈 값 {c['missing']:.0%}"]
        if c.get("pii"):
            bits.append(f"개인정보({c['pii']})")
        if c.get("stats"):
            bits.append(f"{c['stats']['min']:g}~{c['stats']['max']:g}")
        elif c.get("top"):
            bits.append("예: " + ", ".join(str(masker.value(c["name"], v, limit=20)) for v, _ in c["top"][:4]))
        meaning = (report["plan"].get("meanings") or {}).get(c["name"])
        if meaning:
            bits.insert(0, f"사람이 알려 준 뜻: {meaning}")
        elif (said.get("column_meanings") or {}).get(c["name"]):
            bits.insert(0, f"뜻: {said['column_meanings'][c['name']]}")
        lines.append(f"- {c['name']}: {' | '.join(bits)}")
    if len(report["columns"]) > 80:
        lines.append(f"- … 외 {len(report['columns']) - 80}개 열")
    table = report["table"]
    about = [f"무슨 자료: {said['summary']} 한 행의 뜻: {said.get('row_meaning')}"] if said.get("summary") else []
    return "\n".join(
        [
            f"사용자가 적은 목적: {asked[:300] or '없음'}",
            f"크기: {table['rows']:,}행 x {table['cols']}열",
            "열:",
            *lines,
            *about,
        ]
    )


def write_briefing(report: dict[str, Any], masker: Masker, asked: str) -> str:
    """조사를 시작할 때 주는 글 — 무슨 표인지와 기본 검진에서 찾은 것."""
    scores = (report["target"] or {}).get("scores") or {}
    settled = [f"{q['title']} → {answer_label(q, q['answer'])}" for q in report["questions"] if q["answer"] is not None]
    return "\n".join(
        [
            describe_table(report, masker, asked),
            "자동 검진에서 찾은 것:",
            *(f"- [{f['level']}] {f['text']}" for f in report["findings"] if f["code"] not in ("label_variants",)),
            "이미 정한 것: " + (" / ".join(settled[:20]) or "없음"),
            f"예측할 값으로 쓸 수 있는 열: {report['target_options'][:40]}",
            f"이름으로 짐작한 예측 대상: {(report['target'] or {}).get('name') or '정하지 못함'}",
            f"그 대상을 혼자서 맞히는 정도(0~1): {dict(list(scores.items())[:8]) or '아직 계산하지 않음'}",
        ]
    )
