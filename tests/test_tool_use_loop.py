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
        self.prompts.append("\n".join([*(part for turn in kw.get("earlier", ()) for part in turn), kw["user_prompt"]]))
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


async def test_news_from_the_person_is_heard_while_investigating():
    said = iter(["시작 전에 적은 글", "", "조사하는 동안 적은 글"])
    steps = [_use("add", a=1, b=1), _use("add", a=1, b=2), {"finish": {"answer": 3}}]
    agent, _ = await _run(steps, news=lambda: next(said))
    assert "시작 전에 적은 글" in agent.prompts[0] and "조사하는 동안 적은 글" not in agent.prompts[1]
    assert agent.prompts[2].count("[새 소식]") == 2 and "조사하는 동안 적은 글" in agent.prompts[2]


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
    agent, got = await _run([_use("add", a=i, b=0) for i in range(9)])
    assert got.status == "out_of_steps" and got.calls == 6
    assert "마지막 차례" in agent.prompts[4] and "도구는 더 쓸 수 없습니다" in agent.prompts[5]


async def test_conclusion_is_heard_even_after_the_last_step_used_a_tool():
    _, got = await _run([*(_use("add", a=i, b=0) for i in range(5)), {"finish": {"answer": 4}}])
    assert got.status == "done" and got.result == {"answer": 4}


async def test_hurry_ends_the_investigation_early_but_never_without_looking():
    agent, got = await _run([_use("add", a=1, b=1), {"finish": {"answer": 2}}], hurry=lambda: True)
    assert got.status == "done" and "마지막 차례" not in agent.prompts[0] and "마지막 차례" in agent.prompts[1]
    agent, _ = await _run([{"finish": {"answer": 1}}, _use("add", a=1, b=1), {"finish": {"answer": 2}}],
                          hurry=lambda: True, check=lambda a: [] if a["answer"] == 2 else ["먼저 보세요"])  # fmt: skip
    assert "마지막 차례" not in agent.prompts[1] and "마지막 차례" in agent.prompts[2]


@pytest.mark.parametrize("replies,status", [([RuntimeError("no key")], "offline"), (["??", "??", "??"], "failed")])
async def test_unusable_llm_never_raises(replies, status):
    _, got = await _run(replies)
    assert got.status == status and got.result == {}


async def test_wrong_argument_names_are_not_dropped_in_silence():
    agent, got = await _run([_use("add", a=1, names=["b"]), {"finish": {"answer": 1}}])
    assert "없는 입력: names" in agent.prompts[1] and "a, b" in agent.prompts[1]
    assert got.trace[0]["actions"][0]["error"]


async def test_two_tools_written_in_one_object_both_run():
    two = '{"tool": "add", "args": {"a": 1, "b": 2}, "tool": "add", "args": {"a": 5, "b": 6}}'
    text = f'{{"thought": "t", "actions": [{two}]}}'
    agent, got = await _run([text, {"finish": {"answer": 1}}])
    assert "[add] 3" in agent.prompts[1] and "[add] 11" in agent.prompts[1]
    assert len(got.trace[0]["actions"]) == 2


async def test_tools_over_the_limit_are_reported():
    many = {"thought": "t", "actions": [{"tool": "add", "args": {"a": i, "b": 0}} for i in range(6)]}
    agent, _ = await _run([many, {"finish": {"answer": 1}}])
    assert "뒤의 2개는 실행하지 않았습니다" in agent.prompts[1]


async def test_out_of_time_from_the_start_looks_first_and_asks_only_once():
    """시작할 때 이미 시간이 다 됐으면 정해 둔 것을 먼저 보고, 결론만 한 번 듣는다. 넉넉하면 스스로 고르게 한다."""
    first = [{"tool": "add", "args": {"a": 20, "b": 22}}]
    agent, got = await _run([{"finish": {"answer": 42}}], hurry=lambda: True, first_look=first)
    assert got.status == "done" and got.calls == 1 and "[add] 42" in agent.prompts[0]
    agent, _ = await _run([{"finish": {"answer": 1}}], first_look=first)
    assert "[add] 42" not in agent.prompts[0]
