"""조사할 때 AI 에게 주는 글 — 목표, 마지막에 낼 답의 모양, 기본 검진 요약."""

from __future__ import annotations

from typing import Any

from ada.security.pii_masking import Masker
from pipelines.tabular_ml.diagnosis.target_checks import NOTABLE

GOAL = """처음 보는 표를 진단해, 머신러닝으로 분석해도 되는 자료인지 판단할 근거를 모읍니다.
1) 무슨 자료이고 한 행이 무엇을 뜻하는지 알아냅니다.
2) 무엇을 예측하는 것이 자연스러운지 정하고 check_target 으로 확인합니다.
3) 예측하는 시점에는 알 수 없는 열(결과가 나온 뒤에 적히는 값)을 빠짐없이 찾습니다. 점수가 낮아도 열의 뜻을 보고
   의심합니다. 일이 끝나야 알 수 있는 걸린 시간·처리 건수·정산 금액도 여기에 듭니다.
   찾으면 바로 ask_person(doubt="late") 로 묻고 마지막 답의 late_columns 에도 적습니다.
4) 열 하나를 맞히는 분석으로 풀 수 있는지 봅니다. 맞힐 값이 없거나 추천·생존·글 분석이 맞는 자료면
   analysis 에 적고 target 은 null 로 둡니다.
5) 자동 검진이 놓친 문제(뜻이 이상한 값, 섞인 단위, 이름과 내용이 다른 열, 숨은 반복)를 찾습니다.
   몇몇 값만 이상하면 ask_person(doubt="wrong", values=[그 값]) 로 물어 열을 살립니다.
계산으로 알 수 없고 결과를 바꾸는 것만 ask_person 으로 묻습니다. 답은 조사가 끝난 뒤에 받습니다.
조심할 점은 add_caution 으로 남깁니다."""

STRONGEST = 6  # 언제 적히는 값인지 꼭 답하게 할 열의 수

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
    "unsure_columns": ["뜻을 확신할 수 없는 열 이름"],
    "past_cases": ["참고한 과거 사례 번호"],
}


def finish_for(report: dict[str, Any]) -> dict[str, Any]:
    """마지막에 낼 답의 모양. 답을 잘 맞히는 열은 언제 적히는 값인지 하나씩 쓰게 한다 — 묻지 않으면 지나친다."""
    scores = (report["target"] or {}).get("scores") or {}
    strong = [c for c in sorted(scores, key=lambda c: -scores[c]) if scores[c] >= NOTABLE][:STRONGEST]
    if not strong:
        return FINISH
    how = "이 값은 언제 적히는지 한 구절 → before(예측하는 순간에 이미 적혀 있음) 또는 after(일이 끝나야 적힘)"
    return {"when_known": dict.fromkeys(strong, how), **FINISH}


def write_briefing(report: dict[str, Any], masker: Masker, asked: str) -> str:
    """기본 검진 요약. 개인정보 값은 들어가지 않는다."""
    lines = []
    for c in report["columns"][:80]:
        bits = [c["kind"], c["role"], f"종류 {c['n_unique']}", f"빈 값 {c['missing']:.0%}"]
        if c.get("pii"):
            bits.append(f"개인정보({c['pii']})")
        if c.get("stats"):
            bits.append(f"{c['stats']['min']:g}~{c['stats']['max']:g}")
        elif c.get("top"):
            bits.append("예: " + ", ".join(str(masker.value(c["name"], v, limit=20)) for v, _ in c["top"][:4]))
        lines.append(f"- {c['name']}: {' | '.join(bits)}")
    if len(report["columns"]) > 80:
        lines.append(f"- … 외 {len(report['columns']) - 80}개 열")
    table, scores = report["table"], (report["target"] or {}).get("scores") or {}
    return "\n".join(
        [
            f"사용자가 적은 목적: {asked[:300] or '없음'}",
            f"크기: {table['rows']:,}행 x {table['cols']}열",
            "열:",
            *lines,
            "자동 검진에서 찾은 것:",
            *(f"- [{f['level']}] {f['text']}" for f in report["findings"] if f["code"] not in ("label_variants",)),
            "사람에게 이미 묻기로 한 것: " + (" / ".join(q["title"] for q in report["questions"]) or "없음"),
            f"예측할 값으로 쓸 수 있는 열: {report['target_options'][:40]}",
            f"이름으로 짐작한 예측 대상: {(report['target'] or {}).get('name') or '정하지 못함'}",
            f"그 대상을 혼자서 맞히는 정도(0~1): {dict(list(scores.items())[:8]) or '아직 계산하지 않음'}",
        ]
    )
