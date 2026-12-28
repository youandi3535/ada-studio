"""분석하는 동안 사람이 적어 준 글 — 언제 도착해도 빠뜨리지 않고, 관련된 것만 다시 보는지."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from tests.test_data_diagnosis_agent import FINISH, LOOK, MEANINGS, _agent, _frame, _reply, _state, put  # noqa: F401
from tests.test_data_diagnosis_run import _MemoryRedis
from tools.person_notes import MAX_NOTE, PersonNotes, clean_note, load_notes, read_notes, save_notes

SPEND = {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}


@pytest.fixture(autouse=True)
def redis(monkeypatch):
    import orchestrator.runner as runner

    r = _MemoryRedis()
    monkeypatch.setattr(runner, "get_redis", lambda: r)
    return r


@pytest.fixture
def table(put):  # noqa: F811
    return _state(put(_frame().drop(columns="close_code").to_csv(index=False).encode()))


def _arrives_when(monkeypatch, redis, task_is, about="", goal=""):
    """AI 에게 묻는 글이 task_is 를 만족하는 순간 사람의 글이 도착한다."""
    real = DataDiagnosisAgent._call_llm
    came = []

    async def call(self, **kw):
        if not came and task_is(kw):
            came.append(save_notes(redis, self_job(), about, goal))
        return await real(self, **kw)

    monkeypatch.setattr(DataDiagnosisAgent, "_call_llm", call)
    return came


def self_job():
    from tests.test_data_diagnosis_agent import JOB

    return JOB


def test_notes_are_cleaned_before_they_are_kept(redis):
    said = save_notes(redis, "j", "고객 자료\n전화 010-1234-5678 \ud800로 연락", "가" * 900)
    kept = redis.get("ada:person_notes:j")
    assert "010-1234" not in kept and "\\n" not in kept and len(said.goal) == MAX_NOTE
    assert load_notes("j") == said and said.version > 1_700_000_000_000
    assert clean_note(None) == "" and read_notes("이상한 값") == PersonNotes()
    assert read_notes({"about": 3, "goal": "x", "version": "어제"}) == PersonNotes(goal="x")


def test_no_redis_means_no_notes(monkeypatch):
    import orchestrator.runner as runner

    def off():
        raise ConnectionError

    monkeypatch.setattr(runner, "get_redis", off)
    assert load_notes("j") == PersonNotes()


async def test_note_written_before_the_first_question_is_used_from_the_start(monkeypatch, table, redis):
    save_notes(redis, table.job_id, "헬스장 회원 자료예요", "누가 그만둘지 알고 싶어요")
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(table)
    d = saved_diagnosis(out)
    assert out.current_gate is None and "헬스장 회원" in agent.understanding[0]
    assert "누가 그만둘지" in prompts[0] and d["notes"]["about"] == "헬스장 회원 자료예요"
    assert not any("새로 알려" in t for t in agent.understanding)  # 처음부터 알았으니 다시 고칠 것이 없다
    assert "누가 그만둘지" in out.user_question


@pytest.mark.parametrize("moment", ["understanding", "settling", "investigating", "topic"])
async def test_note_is_used_whenever_it_arrives(monkeypatch, table, redis, moment):
    from agents.data_diagnosis.column_meanings import COLUMNS_TASK
    from agents.data_diagnosis.own_decisions import TARGET_TASK

    when = {
        "understanding": lambda kw: COLUMNS_TASK in kw["user_prompt"],
        "settling": lambda kw: TARGET_TASK in kw["user_prompt"],
        "investigating": lambda kw: "[목표]" in kw["user_prompt"],
        "topic": lambda kw: "쓸 수 있는 열: ['churn'" in kw["user_prompt"] and "주제를 세 가지" in kw["user_prompt"],
    }[moment]
    revised = {"columns": {"fee": {"meaning": "한 달 이용료"}}}
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH, LOOK, FINISH], revised=revised, pick_topic=False)
    came = _arrives_when(monkeypatch, redis, when, about="fee 는 한 달 이용료예요")
    out = await agent(table)
    d = saved_diagnosis(out)
    assert came and d["waiting_topic"]
    if moment == "topic":  # 끝난 뒤에 왔다 — 화면이 늦은 글인 줄 알고 다시 부른다
        assert d["notes"]["version"] < came[0].version
        out = await agent(_reply(out, {}))
        d = saved_diagnosis(out)
    assert d["notes"]["version"] == came[0].version
    fee = next(c for c in d["description"]["columns"] if c["name"] == "fee")
    assert (fee["meaning"], fee["state"]) == ("한 달 이용료", "sure")
    if moment == "investigating":
        assert "[새 소식]" in prompts[1] and "한 달 이용료" in prompts[1]
    assert len(prompts) == 2  # 맞힐 열이 그대로면 다시 조사하지 않는다


async def test_note_that_changes_the_target_is_investigated_again(monkeypatch, table, redis):
    agent, prompts = _agent(
        monkeypatch,
        [LOOK, FINISH, LOOK, SPEND],
        target=["churn", "churn", "spend"],
        pick_topic=False,
        picks={"'churn'": "나중에"},
    )
    _arrives_when(monkeypatch, redis, lambda kw: "[목표]" in kw["user_prompt"], goal="얼마나 쓸지 알고 싶어요")
    d = saved_diagnosis(await agent(table))
    assert d["plan"]["target"] == "spend" and d["looked_for"] == "spend" and len(prompts) == 4
    assert "이미 'spend'" in prompts[2] and d["verdict"]["level"] != "hold"
    # 앞서 맞힐 열로 보았던 churn 은 새 맞힐 열과 함께 정해지는 값인지 짚어 묻고, AI 가 두 번 '나중'이라 하면 뺀다
    assert "churn" in d["plan"]["exclude"] and next(q for q in d["questions"] if q["id"] == "leak:churn")["by"] == "ai"


async def test_note_never_replaces_the_target_a_person_chose(monkeypatch, table, redis):
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], target="spend", pick_topic=False)
    _arrives_when(monkeypatch, redis, lambda kw: "[목표]" in kw["user_prompt"], goal="얼마나 쓸지 알고 싶어요")
    d = saved_diagnosis(await agent(table.with_update(target_column="churn")))
    assert d["plan"]["target"] == "churn" and len(prompts) == 2


async def test_nothing_to_say_changes_nothing(monkeypatch, table, redis):
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], pick_topic=False)
    _arrives_when(monkeypatch, redis, lambda kw: "[목표]" in kw["user_prompt"])
    d = saved_diagnosis(await agent(table))
    assert d["waiting_topic"] and d["notes"]["version"] > 0 and len(prompts) == 2
    assert not any("새로 알려 주었습니다" in t for t in agent.understanding)


async def test_later_stages_do_not_start_stage_one_again(monkeypatch, table, redis):
    """통과한 뒤에 적은 글은 2단계를 이어 갈 때 1단계를 다시 돌리지 않는다. 1단계로 돌아와 누를 때만 반영한다."""
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], revised={"columns": {"fee": {"meaning": "회비"}}})
    out = await agent(table)
    save_notes(redis, table.job_id, "fee 는 회비", "")
    asked = len(agent.understanding)
    again = await agent(out)
    assert len(agent.understanding) == asked and again.user_intent == out.user_intent
    back = await agent(_reply(out, {}))
    fee = next(c for c in saved_diagnosis(back)["description"]["columns"] if c["name"] == "fee")
    assert fee["meaning"] == "회비" and len(prompts) == 2


async def test_lost_connection_while_reading_a_note_waits_and_reads_it_again(monkeypatch, table, redis):
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], pick_topic=False)
    out = await agent(table)
    said = save_notes(redis, table.job_id, "fee 는 회비", "")
    offline, _ = _agent(monkeypatch, pick_topic=False)
    out = await offline(_reply(out, {}))
    d = saved_diagnosis(out)
    assert d["verdict"]["level"] == "hold" and d["notes"]["version"] < said.version
    agent, _ = _agent(monkeypatch, [], revised={"columns": {"fee": {"meaning": "회비"}}}, pick_topic=False)
    d = saved_diagnosis(await agent(_reply(out, {})))
    assert d["waiting_topic"] and d["understood"]["columns"]["fee"]["meaning"] == "회비"


async def test_note_can_point_to_another_table_of_the_file(monkeypatch, redis):
    """AI 가 고른 표라면, 적어 준 글을 보고 다른 표로 옮겨 처음부터 본다."""
    import agents.data_diagnosis.data_diagnosis_agent as stage

    df = _frame().drop(columns="close_code")
    other = df.rename(columns={"tenure": "visits"})

    def load(state, sheet=None):
        tables = [{"name": n, "rows": 900, "cols": 5, "columns": list(t.columns)} for n, t in (("A", df), ("B", other))]
        info = {"sheet": sheet or "A", "sheets": ["A", "B"], "tables": tables,
                "table_question": {"must": True, "why": "표가 둘입니다"}}  # fmt: skip
        return (other if sheet == "B" else df), info

    monkeypatch.setattr(stage, "load_raw_table", load)
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH, {**LOOK, "actions": [
        {"tool": "look_at_columns", "args": {"names": ["visits"]}}]}, FINISH],
        picks={"어느 표": ["A", "A", "B"]}, pick_topic=False)  # fmt: skip
    _arrives_when(monkeypatch, redis, lambda kw: "[목표]" in kw["user_prompt"], about="방문 횟수가 든 표예요")
    d = saved_diagnosis(await agent(_state("x")))
    assert d["sheet"] == "B" and "visits" in {c["name"] for c in d["description"]["columns"]}
    assert d["waiting_topic"] and "tenure" not in json.dumps(d["scenes"], ensure_ascii=False)


async def test_notes_that_keep_changing_the_table_end_with_one_table(monkeypatch, redis):
    """글을 고칠 때마다 다른 표를 가리켜도 작업이 실패하지 않는다. 앞 표에 준 답은 새 표에 쓰지 않는다."""
    import agents.data_diagnosis.data_diagnosis_agent as stage

    df = _frame().drop(columns="close_code")
    places = {"A": "store_visits", "B": "online_visits", "C": "phone_visits"}
    frames = {n: df.rename(columns={"tenure": c}) for n, c in places.items()}

    def load(state, sheet=None):
        tables = [{"name": n, "rows": 900, "cols": 5, "columns": list(t.columns)} for n, t in frames.items()]
        return frames[sheet or "A"], {"sheet": sheet or "A", "sheets": list("ABC"), "tables": tables,
                                      "table_question": {"must": True, "why": "표가 셋입니다"}}  # fmt: skip

    monkeypatch.setattr(stage, "load_raw_table", load)
    looks = [{**LOOK, "actions": [{"tool": "look_at_columns", "args": {"names": ["churn"]}}]}, FINISH]
    agent, _ = _agent(monkeypatch, looks * 4, picks={"어느 표": list("AABBCCAABB")}, pick_topic=False,
                      meanings={**MEANINGS, "store_visits": "매장 방문 횟수", "online_visits": "온라인 방문 횟수",
                                "phone_visits": "전화 방문 횟수"})  # fmt: skip
    real, count = DataDiagnosisAgent._call_llm, []

    async def call(self, **kw):  # 물을 때마다 새 글이 와 있다
        count.append(1)
        save_notes(redis, self_job(), f"{len(count)}번째로 고친 글", "")
        return await real(self, **kw)

    monkeypatch.setattr(DataDiagnosisAgent, "_call_llm", call)
    out = await agent(_state("x"))
    assert out.error is None and saved_diagnosis(out)["sheet"] == "C"


async def test_api_saves_the_notes_and_says_so_when_it_cannot(redis, monkeypatch):
    from api.routes.pipeline import tell_about_data
    from api.schemas.pipeline import PersonNotesRequest

    job, job_id = SimpleNamespace(user_question=None), str(uuid.uuid4())

    class Database:
        found = job

        async def scalar(self, _):
            return self.found

        async def flush(self):
            pass

    sent = PersonNotesRequest(about="배 승객 명단", goal="누가 살았는지")
    answer = await tell_about_data(job_id, sent, Database())
    assert load_notes(job_id).version == answer["version"] and load_notes(job_id).about == "배 승객 명단"
    assert "누가 살았는지" in job.user_question
    await tell_about_data(job_id, PersonNotesRequest(), Database())  # 둘 다 '없음'
    assert load_notes(job_id).text == "" and "누가 살았는지" in job.user_question

    def down(*_, **__):
        raise ConnectionError

    monkeypatch.setattr(redis, "set", down, raising=False)
    with pytest.raises(HTTPException) as lost:
        await tell_about_data(job_id, sent, Database())
    assert lost.value.status_code == 503
    Database.found = None
    with pytest.raises(HTTPException) as missing:
        await tell_about_data(job_id, sent, Database())
    assert missing.value.status_code == 404
