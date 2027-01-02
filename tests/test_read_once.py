"""AI 가 한 번 읽은 것을 두 번 읽지 않는지 — 표 설명, 조사하며 주고받은 말, 이미 들은 답."""

from __future__ import annotations

import asyncio
import json

import pytest

import tools.saved_ai_answers as saved
from agents.base import _conversation
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.read_once import HEARD, SAME_SO_FAR, ReadOnce, add_table_text
from agents.tool_use_loop import ToolUsingAgent
from tools.tool_definition import Tool

TABLE = "\n".join(["크기: 10행 x 6열", *(f"- c{i}: number | input" for i in range(6)), "사람이 알려 준 것: 없음"])


def _start(text):
    return text.partition("\n(")[0]


def test_every_question_starts_with_the_same_table():
    read = ReadOnce()
    a, b = (
        read.arrange_question(add_table_text(TABLE, "질문 하나")),
        read.arrange_question(add_table_text(TABLE, "질문 둘")),
    )
    assert _start(a) == _start(b) == f"[자료]\n{TABLE}"
    assert a.endswith("\n(가) 질문 하나") and b.endswith("\n(나) 질문 둘")  # 질문은 표 바로 뒤에서 갈라진다


def test_what_is_learned_later_is_only_added():
    read = ReadOnce()
    first = read.arrange_question(add_table_text(TABLE, "q"))
    learned = f"{TABLE}\n열의 뜻:\n- c1 = 나이"
    second = read.arrange_question(add_table_text(learned, "q"))
    assert _start(second).startswith(_start(first)) and _start(second).endswith("열의 뜻:\n- c1 = 나이")
    assert _start(read.arrange_question(add_table_text(learned, "q"))) == _start(second)
    third = read.arrange_question(add_table_text(learned.replace("- c2: number | input", "- c2: number | target"), "q"))
    assert _start(third).startswith(_start(second)) and "- c2: number | target" in third
    back = read.arrange_question(add_table_text(learned, "q"))  # 되돌아가면 되돌아간 것을 다시 알린다
    assert _start(back).endswith("- c2: number | input")


def test_table_is_written_anew_when_something_is_gone_or_it_grew_too_long():
    read = ReadOnce()
    read.arrange_question(add_table_text(TABLE, "q"))
    other = "크기: 3행 x 1열\n- z: text"
    assert _start(read.arrange_question(add_table_text(other, "q"))) == f"[자료]\n{other}"
    for i in range(30):
        told = f"{TABLE}\n사람의 말 {i}"
        sent = _start(read.arrange_question(add_table_text(told, "q")))
        assert f"사람의 말 {i}" in sent and len(sent) < 3 * len(told)


def test_question_without_a_table_is_left_alone():
    assert ReadOnce().arrange_question("어느 표를 볼까요?") == "어느 표를 볼까요?"


class _Reader(DataDiagnosisAgent):
    def __init__(self, broken=()):
        super().__init__()
        self.reads_table_first, self.asked, self.broken = True, [], list(broken)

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


class _Agent(ToolUsingAgent):
    def __init__(self, replies):
        super().__init__()
        self.replies, self.asked = list(replies), []

    async def __call__(self, state):
        return state

    async def _call_llm(self, **kw):
        talk = _conversation(kw.get("earlier", ()), kw["user_prompt"])
        self.asked.append([{"role": "system", "content": kw["system_prompt"]}, *talk])
        return self.replies.pop(0)


def _use(n):
    return json.dumps({"thought": "본다", "actions": [{"tool": "add", "args": {"a": n}}]}, ensure_ascii=False)


ADD = [Tool("add", "더하기", lambda a: "가" * 2500 + str(a), {"a": "수"})]
DONE = '{"thought": "끝", "finish": {"answer": 1}}'


async def test_investigation_only_adds_to_what_was_said():
    agent = _Agent([_use(1), _use(2), _use(3), _use(4), _use(5), DONE])
    got = await agent.investigate(
        goal="g", briefing="b", tools=ADD, finish={"answer": "답"}, shared=("지시", add_table_text(TABLE, ""))
    )
    assert got.status == "done" and agent.asked[0][0]["content"] == "지시"
    assert agent.asked[0][1]["content"].startswith(add_table_text(TABLE, ""))
    for before, after in zip(agent.asked, agent.asked[1:], strict=False):
        assert after[: len(before)] == before and len(after) == len(before) + 2


@pytest.fixture
def memory(monkeypatch):
    kept = {}

    class _Redis:
        def get(self, key):
            return kept.get(key)

        def set(self, key, value, ex=None):
            kept[key] = value.encode()

        def delete(self, *keys):
            for key in keys:
                kept.pop(key, None)

    monkeypatch.setattr(saved, "_redis", _Redis)
    return kept


async def test_same_question_is_answered_from_memory(memory):
    agent = _Agent(['{"a": 1}', '{"a": 2}', '{"a": 3}'])
    ask = agent._ask_once
    assert await ask("지시", "질문", max_tokens=10) == await ask("지시", "질문", max_tokens=10) == '{"a": 1}'
    assert await ask("지시", "다른 질문", max_tokens=10) == '{"a": 2}'
    assert await ask("지시", "질문", max_tokens=10, earlier=[("앞", "답")]) == '{"a": 3}'
    assert len(agent.asked) == 3 and not any("질문" in key for key in memory)


@pytest.mark.parametrize("bad", ["??", "", '{"질문 1": {"why": "x", "answer": 1}, "질문 2": {"wh'])
async def test_unreadable_or_cut_answer_is_not_kept(memory, bad):
    agent = _Agent([bad, '{"a": 1}'])
    assert await agent._ask_once("지시", "질문", max_tokens=10) == bad
    assert await agent._ask_once("지시", "질문", max_tokens=10) == '{"a": 1}'


async def test_failed_investigation_is_not_replayed(memory):
    async def look(replies):
        agent = _Agent(replies)
        return await agent.investigate(goal="g", briefing="b", tools=ADD, finish={"answer": "답"}, max_steps=1)

    assert (await look([_use(1), _use(2)])).status == "out_of_steps" and not memory
    assert (await look([DONE])).status == "done" and memory


async def test_empty_answer_is_never_sent_back_empty():
    agent = _Agent(["", DONE])
    await agent.investigate(goal="g", briefing="b", tools=ADD, finish={"answer": "답"})
    assert all(m["content"] for m in agent.asked[1])


async def test_no_store_still_asks():
    agent = _Agent(['{"a": 1}', '{"a": 2}'])
    assert await agent._ask_once("지시", "질문", max_tokens=10) == '{"a": 1}'
    assert await agent._ask_once("지시", "질문", max_tokens=10) == '{"a": 2}'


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
    once = ReadOnce()
    once.arrange_question(add_table_text("\n".join(["표", *small]), "질문"))
    assert "작은 열" not in once.arrange_question(add_table_text("\n".join(["표", *big]), "질문"))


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


async def test_the_old_way_of_asking_never_shows_the_mark(monkeypatch):
    monkeypatch.setattr(saved, "load_answer", lambda key: None)
    me = _Reader()
    me.reads_table_first = False
    await me._ask_model("규칙", add_table_text(TABLE, f"지시{SAME_SO_FAR}1) 가"), 50)
    assert SAME_SO_FAR.strip() not in me.asked[0][-1]["content"] and "1) 가" in me.asked[0][-1]["content"]
