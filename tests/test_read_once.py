"""AI 가 한 번 읽은 것을 두 번 읽지 않는지 — 표 설명, 조사하며 주고받은 말, 이미 들은 답."""

from __future__ import annotations

import json

import pytest

import tools.saved_ai_answers as saved
from agents.base import _conversation
from agents.data_diagnosis.read_once import ReadOnce, with_table
from agents.tool_use_loop import ToolUsingAgent
from tools.tool_definition import Tool

TABLE = "\n".join(["크기: 10행 x 6열", *(f"- c{i}: number | input" for i in range(6)), "사람이 알려 준 것: 없음"])


def _start(text):
    return text.partition("\n(")[0]


def test_every_question_starts_with_the_same_table():
    read = ReadOnce()
    a, b = read.arrange(with_table(TABLE, "질문 하나")), read.arrange(with_table(TABLE, "질문 둘"))
    assert _start(a) == _start(b) == f"[자료]\n{TABLE}"
    assert a.endswith("\n(가) 질문 하나") and b.endswith("\n(나) 질문 둘")  # 질문은 표 바로 뒤에서 갈라진다


def test_what_is_learned_later_is_only_added():
    read = ReadOnce()
    first = read.arrange(with_table(TABLE, "q"))
    learned = f"{TABLE}\n열의 뜻:\n- c1 = 나이"
    second = read.arrange(with_table(learned, "q"))
    assert _start(second).startswith(_start(first)) and _start(second).endswith("열의 뜻:\n- c1 = 나이")
    assert _start(read.arrange(with_table(learned, "q"))) == _start(second)
    third = read.arrange(with_table(learned.replace("- c2: number | input", "- c2: number | target"), "q"))
    assert _start(third).startswith(_start(second)) and "- c2: number | target" in third
    back = read.arrange(with_table(learned, "q"))  # 되돌아가면 되돌아간 것을 다시 알린다
    assert _start(back).endswith("- c2: number | input")


def test_table_is_written_anew_when_something_is_gone_or_it_grew_too_long():
    read = ReadOnce()
    read.arrange(with_table(TABLE, "q"))
    other = "크기: 3행 x 1열\n- z: text"
    assert _start(read.arrange(with_table(other, "q"))) == f"[자료]\n{other}"
    for i in range(30):
        told = f"{TABLE}\n사람의 말 {i}"
        sent = _start(read.arrange(with_table(told, "q")))
        assert f"사람의 말 {i}" in sent and len(sent) < 3 * len(told)


def test_question_without_a_table_is_left_alone():
    assert ReadOnce().arrange("어느 표를 볼까요?") == "어느 표를 볼까요?"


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
        goal="g", briefing="b", tools=ADD, finish={"answer": "답"}, shared=("지시", with_table(TABLE, ""))
    )
    assert got.status == "done" and agent.asked[0][0]["content"] == "지시"
    assert agent.asked[0][1]["content"].startswith(with_table(TABLE, ""))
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
