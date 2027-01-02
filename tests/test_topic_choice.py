"""1단계 끝의 주제 선정 — AI 가 셋을 권하고 사람이 정한다. 정한 주제는 끝까지 이어진다."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ada.core.intent_tags import strip_intent_tags
from ada.core.stage_records import add_stage_record, drop_stage_records, records_before
from ada.core.state import PipelineState
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from agents.data_diagnosis.topic_choice import MAX_TITLE, clean_title, read_picked_topic
from tests.test_data_diagnosis_agent import (  # noqa: F401
    FINISH,
    LOOK,
    _agent,
    _first_choice,
    _frame,
    _no_redis,
    _open,
    _reply,
    _state,
    put,
)

SPEND = {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}
THREE = [
    {"title": "떠날 고객 미리 알아내기", "target": "churn", "why": "해지를 막을 수 있습니다"},
    {"title": "고객이 쓸 금액 예측", "target": "spend", "why": "매출을 내다봅니다"},
    {"title": "이용료를 정하는 요인", "target": "fee", "why": "요금제를 고칠 수 있습니다"},
]


def _table(put, df=None):  # noqa: F811
    return _state(put((_frame().drop(columns="close_code") if df is None else df).to_csv(index=False).encode()))


async def _finished(monkeypatch, put, **kw):  # noqa: F811
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH, LOOK, SPEND], pick_topic=False, **{"topics": THREE, **kw})
    return agent, prompts, await agent(_table(put))


async def test_stage_one_always_waits_for_a_topic(monkeypatch, put):  # noqa: F811
    agent, _, out = await _finished(monkeypatch, put)
    d = saved_diagnosis(out)
    assert out.current_gate == "G1" and d["waiting_topic"] and d["verdict"]["level"] in ("pass", "caution")
    assert [(t["title"], t["target"]) for t in d["topics"]] == [(t["title"], t["target"]) for t in THREE]
    assert out.data_profile is None and "passed" not in d
    again = saved_diagnosis(await agent(_reply(out, {})))  # 고르지 않고 누르면 그대로 기다린다
    assert again["waiting_topic"] and again["topics"] == d["topics"]
    assert sum("주제를 세 가지" in t for t in agent.understanding) == 1


async def test_the_first_topic_is_about_the_settled_column(monkeypatch, put):  # noqa: F811
    """다른 열의 주제만 권해도, 맞힐 값으로 정한 열의 주제가 맨 앞에 온다."""
    for topics, first in ((THREE[1:], "computed"), ([THREE[2], THREE[0], THREE[1]], "ai")):
        _, _, out = await _finished(monkeypatch, put, topics=topics)
        shown = saved_diagnosis(out)["topics"]
        assert [t["target"] for t in shown] == (
            ["churn", "spend", "fee"] if first == "computed" else ["churn", "fee", "spend"]
        )
        assert shown[0]["by"] == first and len(shown) == 3


async def test_picked_topic_goes_on_without_looking_again(monkeypatch, put):  # noqa: F811
    agent, prompts, out = await _finished(monkeypatch, put)
    out = await agent(_reply(out, {}, topic={"pick": 1}))
    assert out.current_gate is None and out.next_agent == "gate_direction" and len(prompts) == 2
    assert out.user_intent == "떠날 고객 미리 알아내기" and out.target_column == "churn"
    (stage, record), *_ = records_before(out, 2)
    assert stage == 1 and record["topic"]["title"] == out.user_intent
    assert len(record["description"]["columns"]) == 5 and record["process"] and record["decisions"]
    # 다음 단계를 이어 갈 때마다 실행기가 지우는 목적을 1단계가 다시 채운다
    later = await agent(
        PipelineState(**json.loads(json.dumps(out.model_dump(), default=str))).with_update(user_intent=None)
    )
    assert later.user_intent == out.user_intent and len(prompts) == 2


async def test_topic_about_another_column_is_checked_then_goes_on(monkeypatch, put):  # noqa: F811
    agent, prompts, out = await _finished(monkeypatch, put)
    out = await agent(_reply(out, {}, topic={"pick": 2}))
    d = saved_diagnosis(out)
    if out.current_gate == "G1":  # 새 열로 조사하다 물을 것이 생기면 먼저 묻고, 주제는 다시 묻지 않는다
        assert not d.get("waiting_topic") and d["topic"]["title"] == "고객이 쓸 금액 예측"
        answers = {q["id"]: _first_choice(q) for q in d["questions"] if q["id"] in _open(out)}
        out = await agent(_reply(out, answers))
    assert out.current_gate is None, saved_diagnosis(out)["verdict"]
    assert (out.target_column, out.user_intent, out.task) == ("spend", "고객이 쓸 금액 예측", "regression")
    assert len(prompts) == 4 and "이미 'spend'" in prompts[2]


async def test_own_topic_is_matched_to_a_column(monkeypatch, put):  # noqa: F811
    agent, prompts, out = await _finished(monkeypatch, put, read={"target": "churn", "why": "해지를 묻는다"})
    out = await agent(_reply(out, {}, topic={"text": "  주제: 누가 떠날까?\n전화 010-1234-5678 "}))
    assert out.current_gate is None and out.user_intent.startswith("누가 떠날까?") and len(prompts) == 2
    assert "010-1234" not in json.dumps(out.model_dump(), default=str, ensure_ascii=False)
    assert saved_diagnosis(out)["topic"]["by"] == "person"


async def test_topic_the_data_cannot_answer_is_explained_but_can_be_kept(monkeypatch, put):  # noqa: F811
    agent, _, out = await _finished(monkeypatch, put)
    out = await agent(_reply(out, {}, topic={"text": "내일 날씨 예측"}))
    d = saved_diagnosis(out)
    assert out.current_gate == "G1" and d["waiting_topic"] and len(d["topics"]) == 3
    why = "그 답이 든 열이 없습니다"
    assert d["topic_problem"] == {"title": "내일 날씨 예측", "why": why, "can_keep": True, "own": True, "choose": False}
    out = await agent(_reply(out, {}, topic={"text": "내일 날씨 예측", "keep": True}))
    assert out.current_gate is None and out.user_intent == "내일 날씨 예측" and out.target_column == "churn"


async def test_named_column_that_the_ai_reads_otherwise_is_offered_as_a_choice(monkeypatch, put):  # noqa: F811
    """주제에 적은 열(spend)과 AI 가 읽은 열(churn)이 다르면 두 열을 보기로 내고, 고르면 그 열로 정한다.

    글을 다시 적게 하면 같은 글이 다시 와서 같은 물음이 끝없이 이어졌다.
    """
    agent, _, out = await _finished(monkeypatch, put, read={"target": "churn", "why": "해지를 묻는다"})
    asked = _reply(out, {}, topic={"text": "spend 값을 미리 알아내기"})
    d = saved_diagnosis(await agent(asked))
    assert d["waiting_topic"] and "‘spend’" in d["topic_problem"]["why"] and d["plan"]["target"] == "churn"
    assert [t["target"] for t in d["topics"]][:2] == ["spend", "churn"]
    assert d["topics"][0]["title"] == "spend 값을 미리 알아내기"
    assert d["topic_problem"]["choose"] is True and d["topic_problem"]["can_keep"] is False
    # 주제 없이 다시 와도(질문에만 답함) 지난 보기 칸 두 개가 같은 제목으로 남지 않는다
    again = saved_diagnosis(await agent(_reply(await agent(asked), {})))
    titles = [t["title"] for t in again.get("topics") or []]
    assert len(titles) == len(set(titles)) and all(t["by"] != "person" for t in again.get("topics") or [])
    # '그래도 진행'이 와도 두 열 어느 쪽도 아닌 지금 열(churn)로 넘어가지 않고 다시 고르게 한다
    kept = await agent(_reply(await agent(asked), {}, topic={"text": "spend 값을 미리 알아내기", "keep": True}))
    assert kept.current_gate == "G1" and saved_diagnosis(kept)["waiting_topic"] and kept.target_column != "churn"
    out = await agent(_reply(await agent(asked), {}, topic={"pick": 1}))
    d = saved_diagnosis(out)
    if out.current_gate == "G1" and not d.get("waiting_topic"):  # 새 열로 조사하다 물을 것이 생기면 먼저 답한다
        answers = {q["id"]: _first_choice(q) for q in d["questions"] if q["id"] in _open(out)}
        out = await agent(_reply(out, answers))
    assert out.current_gate is None and out.target_column == "spend"
    assert out.user_intent == "spend 값을 미리 알아내기"


async def test_topic_needs_a_column_that_can_be_analysed(monkeypatch, put):  # noqa: F811
    """답이 될 열이 자격 미달이면 이유를 말하고 다시 고르게 한다."""
    import agents.data_diagnosis.data_diagnosis_agent as stage

    agent, _, out = await _finished(monkeypatch, put, read={"target": "fee", "why": "요금"})
    assert "fee" in {t["target"] for t in saved_diagnosis(out)["topics"]}  # 권할 때는 가볍게만 본다

    async def cannot(self, run, target):
        return False

    monkeypatch.setattr(stage.DataDiagnosisAgent, "_can_use", cannot)
    d = saved_diagnosis(await agent(_reply(out, {}, topic={"text": "요금 맞히기"})))
    assert d["waiting_topic"] and "‘fee’" in d["topic_problem"]["why"] and d["plan"]["target"] == "churn"
    assert d["topic_problem"]["can_keep"] is True and d["topic_problem"]["own"] is True
    assert len(d["topics"]) == 3 and "fee" not in {t["target"] for t in d["topics"]}  # 안 되는 주제는 더 권하지 않는다
    d = saved_diagnosis(await agent(_reply(out, {}, topic={"pick": 3})))
    assert d["waiting_topic"] and d["topic_problem"]["own"] is False


def _no_wall(d):
    """벽시계는 실제로 흐른 시간이라 돌릴 때마다 다르다 — 같은 판정인지 볼 때는 뺀다."""
    return {**d, "clock": {k: v for k, v in (d.get("clock") or {}).items() if k != "wall"}}


async def test_picking_a_topic_does_not_judge_the_same_thing_twice(monkeypatch, put):  # noqa: F811
    """주제만 골랐으면 판정을 다시 하지 않고, 다른 열의 주제여도 표를 다시 읽지 않는다."""
    import agents.data_diagnosis.data_diagnosis_agent as stage

    agent, _, waiting = await _finished(monkeypatch, put)
    real, opened, judged = stage.diagnose_table, [], []
    load = stage.load_raw_table
    monkeypatch.setattr(stage, "diagnose_table", lambda *a, **k: judged.append(k["target"]) or real(*a, **k))
    monkeypatch.setattr(stage, "load_raw_table", lambda *a: opened.append(1) or load(*a))
    out = await agent(_reply(waiting, {}, topic={"pick": 1}))
    assert out.current_gate is None and not judged and len(opened) == 1
    # 다시 판정한 것과 같은 결과가 넘어간다
    monkeypatch.setattr(stage, "_has_same_answers", lambda *a: False)
    slow = await agent(_reply(waiting, {}, topic={"pick": 1}))
    assert judged and _no_wall(saved_diagnosis(slow)) == _no_wall(saved_diagnosis(out))
    assert slow.data_profile == out.data_profile and records_before(slow, 2) == records_before(out, 2)
    opened.clear()
    # 다른 열의 주제를 고르면 그 열을 두고 나중에 아는 열을 다시 확인받는다 — 한 차례에 표를 한 번씩만 읽는다
    rounds = []
    one = stage.DataDiagnosisAgent.__call__
    monkeypatch.setattr(stage.DataDiagnosisAgent, "__call__", lambda self, s: rounds.append(1) or one(self, s))
    await agent(_reply(waiting, {}, topic={"pick": 2}))
    assert len(opened) == len(rounds) <= 2


async def test_title_and_column_never_part(monkeypatch, put):  # noqa: F811
    """답을 바꾸면서 앞 열의 주제를 고르면, 새 열로 다시 본 뒤 주제를 다시 묻는다."""
    agent, _, out = await _finished(monkeypatch, put)
    out = await agent(_reply(out, {"target": "spend"}, topic={"pick": 1}))
    for _ in range(3):
        d = saved_diagnosis(out)
        if d.get("waiting_topic"):
            break
        assert out.current_gate == "G1" and (d.get("topic") or {}).get("target") in (None, "spend")
        out = await agent(_reply(out, {q["id"]: _first_choice(q) for q in d["questions"] if q["id"] in _open(out)}))
    assert d["waiting_topic"] and d["plan"]["target"] == "spend" and out.user_intent is None
    # 앞 조사도 남고, 어느 열을 보던 조사인지 안다
    assert {s.get("target") for s in d["agent"]["steps"] if s["actions"]} == {"churn", "spend"}


async def test_picked_topic_survives_a_question_that_comes_first(monkeypatch, put):  # noqa: F811
    """고른 주제 때문에 다시 보다가 먼저 답할 것이 생겨도, 답한 뒤에 주제를 또 고르게 하지 않는다."""
    import agents.data_diagnosis.data_diagnosis_agent as stage

    agent, _, out = await _finished(monkeypatch, put)
    real, turns = stage.DataDiagnosisAgent._settle_and_investigate, []

    async def asks_first(self, run, earlier):
        turns.append(1)
        return False if len(turns) == 1 else await real(self, run, earlier)

    monkeypatch.setattr(stage.DataDiagnosisAgent, "_settle_and_investigate", asks_first)
    out = await agent(_reply(out, {}, topic={"pick": 2}))
    assert saved_diagnosis(out)["before_ai"] and saved_diagnosis(out)["topic"]["title"] == "고객이 쓸 금액 예측"
    for _ in range(3):
        d = saved_diagnosis(out)
        out = await agent(_reply(out, {q["id"]: _first_choice(q) for q in d["questions"] if q["id"] in _open(out)}))
        assert not saved_diagnosis(out).get("waiting_topic")
        if out.current_gate is None:
            break
    assert (out.user_intent, out.target_column) == ("고객이 쓸 금액 예측", "spend")


@pytest.mark.parametrize("topic", [{"pick": 1}, {"text": "누가 떠날까"}])
async def test_topic_is_asked_again_when_a_note_moves_the_column(monkeypatch, put, topic):  # noqa: F811
    """주제를 고르는 사이에 도착한 글 때문에 맞힐 열이 바뀌었다."""
    import orchestrator.runner as runner
    from tests.test_data_diagnosis_run import _MemoryRedis
    from tools.person_notes import save_notes

    redis = _MemoryRedis()
    monkeypatch.setattr(runner, "get_redis", lambda: redis)
    agent, _, out = await _finished(
        monkeypatch, put, target=["churn", "spend"], read={"target": "churn", "why": "해지를 묻는다"}
    )
    save_notes(redis, out.job_id, "", "고객이 얼마나 쓸지 알고 싶어요")
    d = saved_diagnosis(await agent(_reply(out, {}, topic=topic)))
    assert d["plan"]["target"] == "spend" and "passed" not in d
    if d.get("waiting_topic"):
        assert "‘spend’" in d["topic_problem"]["why"] and d["topic_problem"]["can_keep"] is ("text" in topic)
    assert (d.get("topic") or {}).get("target") in (None, "spend")


async def test_three_topics_are_always_offered(monkeypatch, put):  # noqa: F811
    bad = [THREE[0], {"title": "떠날 고객, 미리 알아내기!", "target": "churn"}, {"title": "없는 열", "target": "price"},
           "글", {"title": "", "target": "churn"}]  # fmt: skip
    _, _, out = await _finished(monkeypatch, put, topics=bad)
    topics = saved_diagnosis(out)["topics"]
    assert len(topics) == 3 and len({t["title"] for t in topics}) == 3
    assert [t["by"] for t in topics] == ["ai", "computed", "computed"]
    assert all(t["target"] == "churn" and len(t["title"]) <= MAX_TITLE for t in topics)


async def test_only_the_chosen_column_is_offered_when_a_person_chose_it(monkeypatch, put):  # noqa: F811
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], topics=THREE, pick_topic=False)
    d = saved_diagnosis(await agent(_table(put).with_update(target_column="churn")))
    assert {t["target"] for t in d["topics"]} == {"churn"} and len(d["topics"]) == 3


async def test_question_comes_before_the_topic_and_refusal_has_none(monkeypatch, put):  # noqa: F811
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], pick_topic=False)
    out = await agent(_table(put, _frame()))
    d = saved_diagnosis(out)
    assert _open(out) == ["leak:close_code"] and not d.get("waiting_topic") and not d.get("topics")
    out = await agent(_reply(out, {"leak:close_code": "later"}))
    assert saved_diagnosis(out)["waiting_topic"]
    out = await agent(_table(put, _frame(40)))
    d = saved_diagnosis(out)
    assert d["verdict"]["level"] == "reject" and not d.get("waiting_topic") and d["description"]["ready"] == "unfit"


async def test_changing_the_target_makes_new_topics(monkeypatch, put):  # noqa: F811
    agent, _, out = await _finished(monkeypatch, put, topics=None)
    before = saved_diagnosis(out)["topics"]
    out = await agent(_reply(out, {"target": "spend"}))
    for _ in range(2):
        if _open(out):
            d = saved_diagnosis(out)
            out = await agent(_reply(out, {q["id"]: _first_choice(q) for q in d["questions"] if q["id"] in _open(out)}))
    d = saved_diagnosis(out)
    assert d["waiting_topic"] and {t["target"] for t in d["topics"]} == {"spend"} and d["topics"] != before


async def test_stage_two_keeps_the_topic_as_the_title(monkeypatch, put):  # noqa: F811
    """2단계는 주제를 다시 묻지 않고, 방향을 고르거나 직접 적어도 보고서의 제목은 주제다."""
    from agents.gates.analysis_proposer import AnalysisProposerAgent

    agent, _, out = await _finished(monkeypatch, put)
    out = await agent(_reply(out, {}, topic={"pick": 1}))
    asked = []

    async def directions(self, state, topic):
        asked.append(topic)
        return [{"id": 1, "title": "요금제별로 견주기"}]

    async def never(self, state):
        raise AssertionError("주제를 다시 만든다")

    monkeypatch.setattr(AnalysisProposerAgent, "propose_directions_with_topic", directions)
    monkeypatch.setattr(AnalysisProposerAgent, "propose_topics", never)
    gate = AnalysisProposerAgent()
    two = await gate(out)
    assert two.current_gate == "G2" and asked == [out.user_intent]
    assert two.gate_responses["G2"]["proposals"] and two.gate_responses["G2"]["topic"] == out.user_intent
    for choice in ({"adopted_rank": 1}, {"adopted_rank": 0, "custom_intent": "나이대별로 나눠 보기"}):
        picked = {**two.gate_responses, "G2": {**two.gate_responses["G2"], "user_choice": choice}}
        done = await gate(two.with_update(gate_responses=picked))
        assert "분석 방향" in done.user_intent
        assert strip_intent_tags(done.user_intent, max_len=44, empty_text="") == "떠날 고객 미리 알아내기"


def test_titles_fit_the_cover():
    assert clean_title("분석 주제: 고객 예측.") == "고객 예측" and clean_title(None) == clean_title("!!!!!!") == ""
    long = clean_title("아주 " * 30)
    assert len(long) <= MAX_TITLE and not long.endswith(" ")
    assert read_picked_topic({"topic": {"pick": 9}}, {"topics": THREE}) is None
    assert read_picked_topic({"topic": {"pick": True}}, {"topics": THREE}) is None
    assert read_picked_topic({"answers": {}}, {}) is None and read_picked_topic(None, {}) is None


def test_records_pile_up_and_going_back_drops_the_later_ones():
    state = PipelineState(
        job_id="j", file_id="f", category="tabular_ml", category_extras={"tabular": {"diagnosis": {}}}
    )
    for stage in (1, 2, 3):
        state = add_stage_record(state, stage, {"n": stage})
    state = PipelineState(**json.loads(json.dumps(state.model_dump(), default=str)))
    assert [s for s, _ in records_before(state, 4)] == [1, 2, 3] and [s for s, _ in records_before(state, 3)] == [1, 2]
    state = add_stage_record(state, 2, {"n": "새로"})
    assert [(s, r["n"]) for s, r in records_before(state, 9)] == [(1, 1), (2, "새로")]
    assert "diagnosis" in state.category_extras["tabular"]
    assert records_before(drop_stage_records(state, 1), 9) == [] and drop_stage_records(state, 3) is state


def test_stage_two_cannot_aim_at_another_column():
    from agents.gates.analysis_proposer import _keep_to_topic

    state = PipelineState(job_id="j", file_id="f", category="tabular_ml", target_column="churn")
    options = [{"id": 1, "target_column": "fee"}, {"id": 2}]
    assert [o["target_column"] for o in _keep_to_topic(state, options)] == ["churn", "churn"]


async def test_frames_without_any_missing_value_work_too(monkeypatch, put):  # noqa: F811
    df = pd.DataFrame({"a": np.arange(300) % 7, "b": np.arange(300) % 11, "spend": (np.arange(300) * 7) % 113})
    look = {**LOOK, "actions": [{"tool": "look_at_columns", "args": {"names": ["a"]}}]}
    agent, _ = _agent(monkeypatch, [look, SPEND], target="spend", pick_topic=False)
    d = saved_diagnosis(await agent(_table(put, df)))
    assert [s["id"] for s in d["scenes"]][:5] == ["open", "size", "missing", "odd", "meaning"]
    assert d["scenes"][-1]["id"] == "verdict"
