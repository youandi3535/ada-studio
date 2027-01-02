"""파일에 표가 여럿일 때 어느 표를 분석할지 AI 가 먼저 고른다.

작은 모델은 스스로 매긴 확신이 잘 맞지 않는다. 그래서 같은 질문을 보기 순서를 뒤집어 두 번 묻고,
두 답이 같으면 그것을 권한다. 엇갈리면 value 를 None 으로 두어 사람에게 넘기고, 두 근거를 함께 적는다.
"""

from __future__ import annotations

from typing import Any

from agents.data_diagnosis.table_prompts import JUDGE_RULES, AskModel
from pipelines.tabular_ml.diagnosis.target_checks import MIN_ROWS

SPLIT = "AI 가 거듭 따져 보았지만 하나로 정하지 못했습니다."
CHOICE_TASK = "[할 일] 질문마다 보기 하나를 고릅니다. 빠뜨리지 않습니다."

_WHICH_TABLE = """한 행이 한 대상이나 한 사건이고, 맞힐 만한 결과와 그 조건이 함께 든 표를 고릅니다.
설명·코드표·합계만 든 표는 고르지 않습니다. 같은 모양으로 나뉜 표는 이어 붙인 것을 고릅니다."""


async def choose_table(ask: AskModel, info: dict[str, Any], asked: str) -> dict[str, Any]:
    """파일에 든 표 가운데 하나. 다른 질문은 표를 고른 뒤에야 생기므로 따로 묻는다."""
    fit = [t for t in info["tables"] if t["rows"] >= MIN_ROWS and t["cols"] >= 2]  # 나머지는 골라도 거절된다
    tables = fit or info["tables"]
    if copies := info.get("copies"):  # 줄이 모두 다른 파일에 들어 있는 옛 파일은 권하지 않는다
        tables = [t for t in tables if t["name"] not in copies] or tables
    if len(tables) == 1:
        few = "다른 표는 행이나 열이 모자라 분석할 수 없습니다."
        return {"value": tables[0]["name"], "why": "다른 파일은 이 표의 사본입니다." if copies else few}
    picked = []
    for flip in (False, True):
        listed = tables[::-1] if flip else tables
        lines = [f"  {i}) {t['name']} — {t['rows']:,}행 x {t['cols']}열. 열: {', '.join(t.get('columns') or []) or '-'}"
                 for i, t in enumerate(listed, 1)]  # fmt: skip
        why = info["table_question"].get("why", "")
        text = [
            f"사용자가 적은 목적: {asked[:300] or '없음'}",
            "",
            CHOICE_TASK,
            _write_answer_shape(1),
            "",
            "[판단하는 법]",
            _WHICH_TABLE,
            "",
        ]
        text += ["[질문 1] 어느 표를 분석할까요?", why, *lines]
        answer = await ask(JUDGE_RULES, "\n".join(text), 300)
        picked.append(_read_picked_option(_answer_to(answer, 1), [t["name"] for t in listed]))
    return _merge_two_answers(*picked) or {"value": None, "why": _join_two_reasons(*picked)}


def _write_answer_shape(count: int) -> str:
    """답의 모양. 질문 수만큼만 적는다 — 질문이 하나인데 둘을 보이면 보기마다 답을 적어 온다."""
    one = '"질문 1": {"why": "그렇게 판단한 근거 한 문장(짧게)", "answer": 고른 보기의 번호}'
    return "답: {" + ", ".join([one, *(f'"질문 {n}": {{...}}' for n in range(2, count + 1))]) + "}"


def _answer_to(answer: dict[str, Any], n: int) -> Any:
    return answer.get(f"질문 {n}", answer.get(str(n)))


def _read_picked_option(said: Any, values: list[Any]) -> tuple[Any, str]:
    """(고른 답, 근거). 알아들을 수 없으면 (None, "")."""
    said = said if isinstance(said, dict) else {"answer": said}
    digits = "".join(ch for ch in str(said.get("answer")).split(".")[0] if ch.isdecimal())
    at = int(digits) if digits else 0
    return (values[at - 1] if 1 <= at <= len(values) else None), str(said.get("why") or "")[:240]


def _merge_two_answers(first: tuple[Any, str], second: tuple[Any, str]) -> dict[str, Any] | None:
    """두 답이 같으면 그것으로 정한다. 엇갈리면 None."""
    same = first[0] is not None and first[0] == second[0]
    return {"value": first[0], "why": first[1] or second[1]} if same else None


def _join_two_reasons(first: tuple[Any, str], second: tuple[Any, str]) -> str:
    return " / ".join(dict.fromkeys(x for x in (SPLIT, first[1], second[1]) if x))
