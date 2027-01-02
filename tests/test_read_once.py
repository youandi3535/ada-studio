"""AI 가 한 번 읽은 것을 두 번 읽지 않는지 — 표 설명, 묶음마다 같은 지시, 이미 들은 답."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import tools.saved_ai_answers as saved
from agents.base import _conversation
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.read_once import HEARD, SAME_SO_FAR, ReadOnce, add_table_text

TABLE = "\n".join(["크기: 10행 x 6열", *(f"- c{i}: number | input" for i in range(6)), "사람이 알려 준 것: 없음"])


def test_what_is_learned_later_is_only_added():
    read, learned = ReadOnce(), f"{TABLE}\n열의 뜻:\n- c1 = 나이"
    assert TABLE in read.get_unread_text(TABLE) and read.get_unread_text(TABLE) == ""
    more = read.get_unread_text(learned)
    assert "- c1 = 나이" in more and "c2" not in more and read.get_unread_text(learned) == ""
    read.get_unread_text(learned.replace("- c2: number | input", "- c2: number | target"))
    back = read.get_unread_text(learned)  # 되돌아가면 되돌아간 것을 다시 알린다
    assert "- c2: number | input" in back and "c1" not in back


def test_table_is_written_anew_when_it_grew_too_long():
    read, whole = ReadOnce(), 0
    for i in range(30):
        told = f"{TABLE}\n사람의 말 {i}"
        text = read.get_unread_text(told)
        whole += TABLE in text
        assert f"사람의 말 {i}" in text and len(read._said) < 3 * len(told)
    assert 1 < whole < 15


class _Reader(DataDiagnosisAgent):
    def __init__(self, broken=()):
        super().__init__()
        self.asked, self.broken = [], list(broken)

    async def _call_llm(self, **kw):
        self.asked.append([kw["system_prompt"], *_conversation(kw.get("earlier", ()), kw["user_prompt"])])
        if self.broken and self.broken.pop(0):
            raise RuntimeError("끊김")
        return '{"ok": 1}' if HEARD in kw["user_prompt"] else '{"answer": 1}'


async def test_table_is_read_alone_and_every_question_starts_from_there(monkeypatch):
    monkeypatch.setattr(saved, "load_answer", lambda key: None)
    me, learned = _Reader(), f"{TABLE}\n- c1 = 나이"
    for table, q in ((TABLE, "하나"), (TABLE, "둘"), (learned, "셋"), (learned, "넷")):
        assert await me._ask_model("규칙", add_table_text(table, q), 50) == {"answer": 1}
    read, one, two, more, three, four = me.asked
    assert TABLE in read[1]["content"] and "하나" not in read[1]["content"]
    start = [*read, {"role": "assistant", "content": '{"ok": 1}'}]
    assert one == [*start, {"role": "user", "content": "하나"}]
    assert two == [*start, {"role": "user", "content": "둘"}]  # 앞의 질문과 답은 보이지 않는다
    assert more[: len(start)] == start and "- c1 = 나이" in more[-1]["content"] and TABLE not in more[-1]["content"]
    assert three[:-1] == four[:-1] == [*more, start[-1]]
    await me._ask_model("다른 규칙", add_table_text(learned, "다섯"), 50)
    assert learned in me.asked[-2][1]["content"]  # 규칙 글이 다르면 처음부터 읽힌다


async def test_table_is_read_again_when_reading_failed(monkeypatch):
    monkeypatch.setattr(saved, "load_answer", lambda key: None)
    me = _Reader(broken=[True])
    assert await me._ask_model("규칙", add_table_text(TABLE, "하나"), 50) == {"answer": 1}
    assert [TABLE in x[-1]["content"] for x in me.asked] == [True, True, False]


async def test_a_reading_cut_off_midway_is_read_again(monkeypatch):
    """사람이 멈춰 끊긴 표는 읽은 것이 아니다. 다음 물음 앞에서 처음부터 다시 읽힌다."""
    monkeypatch.setattr(saved, "load_answer", lambda key: None)

    class Cut(_Reader):
        cut = 1

        async def _call_llm(self, **kw):
            if self.cut:
                self.cut -= 1
                raise asyncio.CancelledError
            return await super()._call_llm(**kw)

    me, learned = Cut(), f"{TABLE}\n- c1 = 나이"
    with pytest.raises(asyncio.CancelledError):
        await me._ask_model("규칙", add_table_text(TABLE, "하나"), 50)
    await me._ask_model("규칙", add_table_text(TABLE, "하나"), 50)
    assert len(me.asked) == 2 and TABLE in me.asked[-1][1]["content"]
    me.cut = 1  # 덧붙인 것을 읽다가 끊겨도 마찬가지다
    with pytest.raises(asyncio.CancelledError):
        await me._ask_model("규칙", add_table_text(learned, "둘"), 50)
    await me._ask_model("규칙", add_table_text(learned, "둘"), 50)
    assert learned in me.asked[-1][1]["content"]


def test_another_sheet_is_not_read_after_the_first_one():
    small, big = [f"작은 열 {i}" for i in range(5)], [f"큰 열 {i}" for i in range(16)]
    read = ReadOnce()
    read.get_unread_text("\n".join(["표", *small]))
    read.turns.append(("앞", "답"))
    text = read.get_unread_text("\n".join(["표", *big]))
    assert "작은 열" not in text and "큰 열 15" in text and read.turns == []


def test_a_changed_line_is_only_added():
    read = ReadOnce()
    read.get_unread_text(TABLE)
    more = read.get_unread_text(TABLE.replace("- c2: number | input", "- c2: number | target"))
    assert "- c2: number | target" in more and "c1" not in more


async def test_an_instruction_used_for_every_batch_is_read_once(monkeypatch):
    """목록만 바꿔 여러 번 묻는 질문은 표와 지시까지 읽힌 자리에서 갈라진다."""
    monkeypatch.setattr(saved, "load_answer", lambda key: None)
    me, learned = _Reader(), f"{TABLE}\n- c1 = 나이"
    for table, listed in ((TABLE, "1) 가"), (TABLE, "1) 나"), (learned, "1) 다")):
        question = add_table_text(table, f"지시{SAME_SO_FAR}{listed}")
        assert await me._ask_model("규칙", question, 50) == {"answer": 1}
    said = [x[-1]["content"] for x in me.asked]
    assert all(SAME_SO_FAR.strip() not in x for x in said)
    assert [x for x in said if HEARD not in x] == ["1) 가", "1) 나", "1) 다"]
    # 표 · 지시 · 가 · 나 까지는 지시를 한 번만 읽힌다. 표에 새로 안 것이 붙으면 자리가 달라져 다시 읽힌다
    assert [x.startswith("지시") for x in said] == [False, True, False, False, False, True, False]
    first, second = (x for x in me.asked if x[-1]["content"] in ("1) 가", "1) 나"))
    assert first[:-1] == second[:-1] and first[-3]["content"].startswith("지시")


@pytest.fixture
def memory(monkeypatch):
    kept = {}
    store = SimpleNamespace(get=kept.get, set=lambda key, value, ex=None: kept.update({key: value.encode()}))
    monkeypatch.setattr(saved, "get_redis", lambda: store)
    return kept


class _Answers(DataDiagnosisAgent):
    def __init__(self, *replies):
        super().__init__()
        self.replies, self.asked = list(replies), 0

    async def _call_llm(self, **kw):
        self.asked += 1
        return self.replies.pop(0)


async def test_same_question_is_answered_from_memory(memory):
    agent = _Answers('{"a": 1}', '{"a": 2}', '{"a": 3}')
    ask = agent._ask_once
    assert await ask("지시", "질문", max_tokens=10) == await ask("지시", "질문", max_tokens=10) == '{"a": 1}'
    assert await ask("지시", "다른 질문", max_tokens=10) == '{"a": 2}'
    assert await ask("지시", "질문", max_tokens=10, earlier=[("앞", "답")]) == '{"a": 3}'
    assert agent.asked == 3 and not any("질문" in key for key in memory)


@pytest.mark.parametrize("bad", ["??", "", '{"질문 1": {"why": "x", "answer": 1}, "질문 2": {"wh'])
async def test_unreadable_or_cut_answer_is_not_kept(memory, bad):
    agent = _Answers(bad, '{"a": 1}')
    assert await agent._ask_once("지시", "질문", max_tokens=10) == bad
    assert await agent._ask_once("지시", "질문", max_tokens=10) == '{"a": 1}'


async def test_no_store_still_asks():
    agent = _Answers('{"a": 1}', '{"a": 2}')
    assert await agent._ask_once("지시", "질문", max_tokens=10) == '{"a": 1}'
    assert await agent._ask_once("지시", "질문", max_tokens=10) == '{"a": 2}'
