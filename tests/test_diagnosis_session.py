"""서비스에서 1단계를 이어 가기 — 요청마다 새로 시작해도 같은 결과, 같은 행동은 한 번만."""

from __future__ import annotations

import json

import pytest

from ada.core.state import PipelineState
from ada.core.substep_records import FolderStore, SubstepRecords
from agents.data_diagnosis import data_diagnosis_agent, diagnosis_session, next_stage_handover
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from pipelines.tabular_ml.diagnosis.substep_list import STEPS
from tests.diagnosis_fakes import FakeAI, go, make_runner, table, yes
from tools.person_notes import PersonNotes


class Service:
    """실행기처럼 요청마다 에이전트와 상태를 새로 만든다. 남는 것은 저장소와 저장한 상태뿐이다."""

    def __init__(self, root, df, monkeypatch, ai=None):
        self.store, self.ai, self.notes, self.shown, self.opened = (
            FolderStore(root),
            ai or FakeAI(),
            PersonNotes(),
            [],
            0,
        )
        self.body = df.to_csv(index=False).encode()
        self.state = PipelineState(job_id="job1", file_id="f1", category="tabular_ml").to_dict()
        monkeypatch.setattr(diagnosis_session, "get_store", lambda: self.store)
        monkeypatch.setattr(diagnosis_session, "read_uploaded_file", self.read_file)
        monkeypatch.setattr(diagnosis_session, "load_notes", lambda job: self.notes)
        monkeypatch.setattr(data_diagnosis_agent, "show_progress", lambda job, view: self.shown.append(view))
        monkeypatch.setattr(next_stage_handover, "announce_next_screen", lambda state: None)

    def read_file(self, file_id):
        self.opened += 1
        return self.body, "t.csv"

    async def run(self, choice=None, **changes):
        state = PipelineState(**json.loads(json.dumps({**self.state, **changes})))
        if choice is not None:
            state = state.with_update(gate_responses={**state.gate_responses, "G1": {"user_choice": choice}})
        agent = DataDiagnosisAgent()
        agent._ask_model = self.ai
        after = await agent(state)
        assert not after.error, after.error
        self.state = json.loads(json.dumps(after.to_dict(), allow_nan=False))
        return after

    @property
    def report(self):
        return saved_diagnosis(PipelineState(**self.state))

    @property
    def view(self):
        return self.report["view"]

    @property
    def records(self):
        return SubstepRecords(self.store, "job1")

    def answer(self, special=None):
        """지금 화면의 질문에 모두 답한 행동."""
        asks = self.view["asks"]
        return {
            "do": "answer",
            "step": next(s["id"] for s in self.view["steps"] if s["status"] == "ask"),
            "round": self.report["round"],
            "answers": {a["id"]: (special or {}).get(a["id"]) or yes(a) for a in asks},
            "seen": {a["id"]: a["mark"] for a in asks},
        }

    async def finish(self, special=None):
        for _ in range(80):
            if not self.state.get("current_gate"):
                return
            await self.run(self.answer(special))
        raise AssertionError("질문이 끝나지 않는다")


@pytest.fixture
async def service(tmp_path, monkeypatch):
    s = Service(tmp_path / "service", table(), monkeypatch)
    await s.run()
    return s


async def test_new_start_for_every_answer_gives_the_same_records(service, tmp_path):
    await service.finish()
    alone = make_runner(table(), tmp_path / "alone", ai := FakeAI())
    await go(alone)
    mine, other = service.records.done, alone.records.done
    assert [e["step"] for e in mine] == [s["id"] for s in STEPS]
    for a, b in zip(mine, other, strict=True):
        for key in ("delta", "checks", "asked"):
            assert a["body"][key] == b["body"][key], (a["step"], key)
    assert service.ai.calls == ai.calls, "새로 시작할 때마다 AI 에게 다시 물으면 안 된다"


async def test_same_answer_delivered_twice_is_used_once(service):
    first, before = service.answer(), dict(service.state)
    await service.run(first)
    done, calls, asked = len(service.records.done), len(service.ai.calls), [a["id"] for a in service.view["asks"]]
    service.state = before  # 결과를 적기 전에 프로그램이 죽어, 같은 답이 다시 배달됐다
    await service.run(first)
    assert (len(service.records.done), len(service.ai.calls)) == (done, calls)
    assert [a["id"] for a in service.view["asks"]] == asked and not service.view["notice"]


async def test_answer_to_a_changed_question_is_shown_again_not_used(service):
    said = service.answer()
    said["seen"] = {k: "다른 지문" for k in said["seen"]}
    done = len(service.records.done)
    await service.run(said)
    assert service.view["notice"] == diagnosis_session.CHANGED
    assert len(service.records.done) == done
    assert all(a.get("earlier") for a in service.view["asks"]), "하신 답은 채워 두고 다시 묻는다"


async def test_stage_two_gets_the_result_and_later_stages_do_not_open_the_table_again(service):
    await service.finish()
    state = PipelineState(**service.state)
    assert state.target_column and state.user_intent == service.report["topic"]["title"]
    assert service.view["finished"] and state.data_profile and "user_choice" not in state.gate_responses["G1"]
    opened, calls = service.opened, len(service.ai.calls)
    await service.run(user_intent=None)
    assert (service.opened, len(service.ai.calls)) == (opened, calls)
    assert service.state["user_intent"] == state.user_intent and not service.state["current_gate"]


async def test_going_back_after_passing_asks_again_and_drops_what_was_handed_over(service):
    await service.finish()
    await service.run({"do": "redo", "step": "target"})
    assert service.state["current_gate"] == "G1" and "passed" not in service.report
    assert service.view["asks"][0]["earlier"]
    await service.finish()
    assert service.report["passed"]


async def test_target_changed_in_stage_two_is_looked_at_from_the_target_step(service):
    await service.finish()
    other = next(c for c in service.report["target_options"] if c != service.report["plan"]["target"])
    await service.run(target_column=service.report["plan"]["rename"].get(other, other))
    await service.finish()
    assert service.report["plan"]["target"] == other


async def test_job_that_passed_before_the_steps_existed_is_not_run_again(service):
    await service.finish()
    old = service.state["category_extras"]["tabular"]["diagnosis"]
    del old["records"]
    service.store = FolderStore(service.store.root / "empty")
    opened = service.opened
    await service.run()
    assert service.opened == opened and not service.state["current_gate"]


async def test_note_written_while_analysing_is_read_even_after_its_step(service):
    while service.records.done[-1]["step"] != "meaning":
        await service.run(service.answer())
    service.notes = PersonNotes(about="동네 병원의 진료 접수 기록", version=1)
    await service.run(service.answer())
    waiting = service.records.waiting
    assert STEPS[waiting["at"]]["id"] == "meaning", "글을 쓰는 단계로 돌아가 다시 본다"
    assert waiting["told"]["about"] == service.notes.about


async def test_written_answer_is_read_and_confirmed_before_it_is_used(service):
    def find_choices():
        return [a for a in service.view["asks"] if a["options"] and a["kind"] not in ("meaning", "topic", "codes")]

    while not find_choices():
        await service.run(service.answer())
    ask = find_choices()[0]
    service.ai.said["other"] = {"pick": 1}
    done = len(service.records.done)
    await service.run(service.answer({ask["id"]: {"how": "text", "text": "첫 번째 것으로 해 주세요"}}))
    assert service.view["notice"] == diagnosis_session.READ_AS and len(service.records.done) == done
    again = next(a for a in service.view["asks"] if a["id"] == ask["id"])
    assert again["earlier"]["value"] == ask["options"][0]["value"]


async def test_wrong_action_says_why_and_keeps_the_question(service):
    asked = [a["id"] for a in service.view["asks"]]
    await service.run({"do": "redo", "step": "topic"})
    assert "아직 하지 않은" in service.view["notice"]
    assert [a["id"] for a in service.view["asks"]] == asked


async def test_screen_is_sent_only_when_the_step_or_the_work_changes(service):
    await service.finish()
    seen = [(tuple((s["id"], s["status"]) for s in v["steps"]), (v["busy"] or {}).get("say")) for v in service.shown]
    assert seen and all(a != b for a, b in zip(seen, seen[1:], strict=False))


def test_unknown_action_is_ignored():
    assert diagnosis_session.read_action({"do": "delete"}) is None
    assert diagnosis_session.read_action("answer") is None
    assert diagnosis_session.read_action({"do": "continue"}) == {"do": "continue"}


async def test_missing_file_is_an_error():
    out = await DataDiagnosisAgent()(PipelineState(job_id="j", file_id="", category="pending"))
    assert out.error == "file_id 누락"
