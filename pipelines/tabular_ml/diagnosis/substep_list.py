"""1단계의 세부 단계 15개 — 어떤 표든 이 순서로 하나씩 처리한다.

old: 이 일을 하던 옛 단계 번호(``diagnosis_steps``). 질문과 찾은 것은 번호의 앞부분으로 한 번만 자리를 정한다.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

STEPS: tuple[dict[str, str], ...] = (
    {
        "id": "file",
        "old": "G0",
        "name": "분석할 수 있는 표인가",
        "goal": "크기, 형식, 표의 모양, 맞힐 결과가 있는지를 먼저 봅니다. 하나라도 안 되면 여기서 끝냅니다.",
        "say": "분석할 수 있는 표인지 먼저 보고 있어요.",
    },
    {
        "id": "read",
        "old": "S2",
        "name": "표 읽기",
        "goal": "제목 줄, 합계 줄, 밀린 줄이 있는지 봅니다.",
        "say": "표를 바르게 읽었는지 보고 있어요.",
    },
    {
        "id": "join",
        "old": "S1",
        "name": "파일 합치기",
        "goal": "파일이 여러 개면 무엇을 기준으로 합칠지 정합니다.",
        "say": "파일들을 어떻게 이을지 보고 있어요.",
    },
    {
        "id": "form",
        "old": "S3",
        "name": "크기와 형식",
        "goal": "열마다 숫자, 날짜, 글자 중 무엇인지 정합니다.",
        "say": "열마다 형식을 살펴보고 있어요.",
    },
    {
        "id": "pii",
        "old": "S4",
        "name": "개인정보",
        "goal": "사람을 알아볼 수 있는 값이 있는지 봅니다.",
        "say": "가려야 할 값이 있는지 보고 있어요.",
    },
    {
        "id": "row",
        "old": "S9",
        "name": "무엇을 적은 표인가와 중복",
        "goal": "신청 한 건, 고객 한 명처럼 무엇을 하나씩 적은 표인지 적고, 겹치는 줄을 봅니다.",
        "say": "똑같은 줄이 겹쳐 있는지 보고 있어요.",
    },
    {
        "id": "meaning",
        "old": "S6",
        "name": "무슨 자료인지와 열의 뜻",
        "goal": "무엇에 관한 표이고 열과 값이 무슨 뜻인지 봅니다. 애매하거나 모르는 것만 여쭙니다.",
        "say": "열 이름과 값을 읽으며 무슨 뜻인지 짚어 보고 있어요.",
    },
    {
        "id": "purpose",
        "old": "S7",
        "name": "분석 목적",
        "goal": "이 자료로 무엇을 알고 싶은지 정합니다.",
        "say": "무엇을 알아보려는 자료인지 짚어 보고 있어요.",
    },
    {
        "id": "blank",
        "old": "S5",
        "name": "빈값과 결측치",
        "goal": "값이 없는 칸을 모양별로 모두 셉니다. 채우거나 지우지 않습니다.",
        "say": "빈칸이 왜 생겼는지 다른 열과 맞춰 보고 있어요.",
    },
    {
        "id": "odd",
        "old": "S10",
        "name": "이상치와 틀린 값",
        "goal": "있을 수 없는 값, 유난히 크거나 작은 값, 한 값에 몰린 열을 봅니다.",
        "say": "있을 수 있는 값인지 따져 보고 있어요.",
    },
    {
        "id": "target",
        "old": "S8",
        "name": "맞힐 값(타겟)",
        "goal": "무엇을 맞힐지, 그 값에 결과가 아닌 것이 섞였는지 봅니다.",
        "say": "무엇을 맞히는 자료인지 살펴보고 있어요.",
    },
    {
        "id": "late",
        "old": "S11",
        "name": "결과를 알려 주는 열",
        "goal": "답이 그대로 비치는 열이 있는지 값으로 봅니다. 빼지는 않습니다.",
        "say": "답이 그대로 비치는 열이 있는지 보고 있어요.",
    },
    {
        "id": "verdict",
        "old": "S12",
        "name": "진단 결과",
        "goal": "지금까지 본 것을 모아 분석을 이어 가도 되는지 봅니다.",
        "say": "마지막으로 다시 세어 보고 있어요.",
    },
    {
        "id": "names",
        "old": "S13",
        "name": "열 이름 바꾸기",
        "goal": "뒤 단계에서 쓰기 쉽게 영어 소문자 이름을 붙입니다.",
        "say": "알아보기 쉬운 새 이름을 짓고 있어요.",
    },
    {
        "id": "topic",
        "old": "S15",
        "name": "주제 고르기",
        "goal": "2단계부터 발표 자료까지 쓸 주제를 정합니다. 고르시면 1단계가 끝납니다.",
        "say": "정한 내용으로 주제 3개를 고르고 있어요.",
    },
)
INDEX = {s["id"]: i for i, s in enumerate(STEPS)}

_FROM_OLD = {
    "G0": "file",
    "S1": "join",
    "S2": "read",
    "S3": "form",
    "S4": "pii",
    "S5": "odd",
    "S6": "meaning",
    "S7": "purpose",
    "S8": "target",
    "S9": "row",
    "S10": "odd",
    "S11": "late",
    "S12": "verdict",
    "S13": "names",
    "S14": "verdict",
    "S15": "topic",
}
# 옛 단계와 자리가 다른 질문
_QUESTION = {
    "sheet": "file",
    "purpose": "file",  # 예측이 아닌 분석이 필요하면 뒤 단계를 볼 까닭이 없다
    "summary_table": "row",
    "code": "blank",
    "blank_words": "blank",
    "fill": "blank",
    "row_time": "target",
    "row_date": "target",
    "independent": "target",
    "grid": "target",
    "hidden_entity": "target",
    "entity": "target",
    "id_like": "target",
    "collection": "verdict",
    "understanding": "verdict",
}
_FINDING = {
    "blank": "blank",
    "missing_high": "blank",
    "missing_some": "blank",
    "partial": "blank",
    "missing": "blank",
    "hidden_missing": "blank",
    "maybe_missing": "blank",
    "duplicates": "row",
    "copies": "row",
    "copies_small": "row",
    "computed": "meaning",  # '금액 = 수량 × 단가' 는 열의 뜻이다
    "computed_off": "odd",  # 식과 맞지 않는 줄은 잘못 적은 값일 수 있다
    "upside_down": "odd",
}


def find_substep_of_question(q: dict[str, Any]) -> str:
    """질문이 속한 세부 단계. 맞힐 값에 달린 질문은 맞힐 값을 정하는 단계보다 앞에 두지 않는다."""
    if q.get("decides") and not q.get("by_target"):  # 이 답에 분석할 수 있는지가 달렸다
        return "file"
    home = _QUESTION.get(q["id"].partition(":")[0]) or _FROM_OLD[q["step_id"]]
    return "target" if q.get("by_target") and INDEX[home] < INDEX["target"] else home


def find_substep_of_finding(f: dict[str, Any], old_step: Callable[..., str]) -> str:
    return _FINDING.get(f["code"]) or _FROM_OLD[f.get("step_id") or old_step(f["code"], f.get("step"))]
