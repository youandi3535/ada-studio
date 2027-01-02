"""파일에 표가 여럿일 때 AI 의 표 고르기 — 보기 순서에 끌린 답과 엇갈린 답은 정한 것으로 보지 않는다."""

from __future__ import annotations

import re

from agents.data_diagnosis.table_choice import _read_picked_option, choose_table


def _info(*tables, **more):
    listed = [{"name": n, "rows": rows, "cols": 5, "columns": ["a", "b"]} for n, rows in tables]
    return {"tables": listed, "table_question": {"why": "표가 여럿입니다."}, **more}


def _model(pick):
    """pick(보기 이름들) → 고른 번호."""
    asked = []

    async def ask(rules, question, max_tokens):
        names = re.findall(r"^  \d+\) (\S+) —", question, re.M)
        asked.append(names)
        return {"질문 1": {"why": "까닭", "answer": pick(names)}}

    return ask, asked


async def test_the_same_table_picked_in_both_orders_is_recommended():
    ask, asked = _model(lambda names: names.index("회원") + 1)
    said = await choose_table(ask, _info(("회원", 500), ("결제", 900)), "")
    assert said == {"value": "회원", "why": "까닭"} and asked == [["회원", "결제"], ["결제", "회원"]]


async def test_picking_by_position_is_handed_to_the_person():
    ask, _ = _model(lambda names: 1)
    said = await choose_table(ask, _info(("회원", 500), ("결제", 900)), "")
    assert said["value"] is None and "하나로 정하지 못했습니다" in said["why"]


async def test_one_usable_table_is_taken_without_asking():
    ask, asked = _model(lambda names: 1)
    assert (await choose_table(ask, _info(("회원", 500), ("설명", 3)), ""))["value"] == "회원"
    copied = _info(("새것", 900), ("옛것", 500), copies=["옛것"])
    assert (await choose_table(ask, copied, ""))["value"] == "새것" and asked == []


def test_odd_digits_in_an_answer_are_unread_not_an_error():
    assert [_read_picked_option({"answer": x}, ["a", "b"])[0] for x in ("②", "²", "2", 1)] == [None, None, "b", "a"]
