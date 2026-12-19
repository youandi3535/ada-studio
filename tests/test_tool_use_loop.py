"""agents.tool_use_loop — 생각 → 도구 → 관찰 → 판단을 스스로 반복하는 틀."""

from __future__ import annotations

import json

import pytest

from agents.tool_use_loop import ToolUsingAgent
from tools.tool_definition import Tool


class _Agent(ToolUsingAgent):
    max_steps = 5

    def __init__(self, replies):
        super().__init__()
        self.replies, self.prompts = list(replies), []

    async def __call__(self, state):
        return state

    async def _call_llm(self, **kw):
        self.prompts.append(kw["user_prompt"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


def _use(tool, **args):
    return {"thought": "확인", "actions": [{"tool": tool, "args": args}]}


def _boom():
    raise ValueError("깨짐")


TOOLS = [Tool("add", "더하기", lambda a, b: a + b, {"a": "수", "b": "수"}), Tool("boom", "오류", _boom)]


async def _run(replies, **kw):
    agent = _Agent(replies)
    return agent, await agent.investigate(goal="g", briefing="b", tools=TOOLS, finish={"answer": "답"}, **kw)


async def test_sees_tool_result_then_decides_to_finish():
    agent, got = await _run([_use("add", a=1, b=41), {"thought": "됐다", "finish": {"answer": 42, "extra": 1}}])
    assert got.status == "done" and got.result == {"answer": 42}
    assert "[add] 42" in agent.prompts[1]


async def test_errors_come_back_so_it_can_correct_itself():
    agent, got = await _run(
        [_use("nope"), _use("boom"), _use("add", a=1, b=1), _use("add", a=1, b=1), {"finish": {"answer": 2}}]
    )
    assert got.status == "done"
    assert "없는 도구" in agent.prompts[1] and "깨짐" in agent.prompts[2] and "이미 확인" in agent.prompts[4]


async def test_wrong_answer_is_sent_back():
    agent, got = await _run(
        [{"finish": {"answer": 1}}, {"finish": {"answer": 2}}],
        check=lambda a: [] if a["answer"] == 2 else ["2 여야 합니다"],
    )
    assert got.result == {"answer": 2} and "2 여야 합니다" in agent.prompts[1]


async def test_stops_after_last_step():
    agent, got = await _run([_use("add", a=i, b=0) for i in range(5)])
    assert got.status == "out_of_steps" and got.calls == 5 and "마지막 차례" in agent.prompts[-1]


@pytest.mark.parametrize("replies,status", [([RuntimeError("no key")], "offline"), (["??", "??", "??"], "failed")])
async def test_unusable_llm_never_raises(replies, status):
    _, got = await _run(replies)
    assert got.status == status and got.result == {}
