"""서비스에서 1단계를 이어 가기 — 요청마다 새로 시작해도 같은 결과, 같은 행동은 한 번만."""

from __future__ import annotations

import json

import pytest

from ada.core.state import PipelineState
from ada.core.substep_records import FolderStore, SubstepRecords
from agents.data_diagnosis import data_diagnosis_agent, diagnosis_session, next_stage_handover
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from agents.data_diagnosis.substep_review import list_unchecked, mark_step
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
            if self.view["review"]["waiting"]:
                for step in list_unchecked(self.records):
                    mark_step(self.records, step, "ok")
                await self.run({"do": "pass"})
            else:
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
    seen = [
        ([(s["id"], s["status"]) for s in v["steps"]], (v["busy"] or {}).get("say"), v["review"]["waiting"])
        for v in service.shown
    ]
    assert seen and all(a != b for a, b in zip(seen, seen[1:], strict=False))


def test_unknown_action_is_ignored():
    assert diagnosis_session.read_action({"do": "delete"}) is None
    assert diagnosis_session.read_action("answer") is None
    assert diagnosis_session.read_action({"do": "continue"}) == {"do": "continue"}


async def test_missing_file_is_an_error():
    out = await DataDiagnosisAgent()(PipelineState(job_id="j", file_id="", category="pending"))
    assert out.error == "file_id 누락"


class _CutPowerError(BaseException):
    """기록을 쓰는 사이에 프로그램이 죽었다. 에이전트의 오류 처리에 잡히지 않아야 진짜와 같다."""


class _CutStore(FolderStore):
    """left 번 쓴 뒤 다음 쓰기에서 죽는다."""

    left = -1

    def upload_bytes(self, data, key, content_type=""):
        if self.left == 0:
            raise _CutPowerError
        self.left -= 1
        super().upload_bytes(data, key, content_type)


@pytest.mark.parametrize("writes", [0, 1, 2, 3, 5])
async def test_a_program_cut_between_writes_goes_on_without_losing_or_repeating(service, tmp_path, writes):
    """답을 적용하다 어느 쓰기에서 죽어도, 다시 배달된 같은 답으로 이어 가 똑같은 결과에 닿는다."""
    said, before, root = service.answer(), dict(service.state), service.store.root
    service.store = _CutStore(root)
    service.store.left = writes
    try:
        await service.run(said)
    except _CutPowerError:
        service.state = before  # 상태는 저장되지 않았다
    service.store = FolderStore(root)
    await service.run(said)
    assert not service.view["notice"]
    alone = make_runner(table(), tmp_path / "alone", FakeAI())
    await alone.run_until_blocked()
    alone.accept_answers(said["step"], {a["id"]: yes(a) for a in alone.asks})
    await alone.run_until_blocked()
    mine, other = service.records.done, alone.records.done
    assert [(e["step"], e["body"]["delta"]) for e in mine] == [(e["step"], e["body"]["delta"]) for e in other]
    assert [a["id"] for a in service.view["asks"]] == [a["id"] for a in alone.asks]


@pytest.mark.parametrize("writes", [0, 1, 2])
@pytest.mark.parametrize("do", ["apply", "undo", "fix"])
async def test_a_fix_cut_between_writes_is_never_left_half_done(service, do, writes):
    """고쳤다고 적히기만 하고 다시 진단하지 않은 채 남으면, 틀린 결과가 고친 것으로 2단계에 간다."""
    while not service.view["review"]["waiting"]:
        await service.run(service.answer())
    service.ai.said["note"] = {"fixes": [{"kind": 2, "column": "age", "value": "가입한 지 며칠"}]}
    for step in list_unchecked(service.records):
        mark_step(service.records, step, "ok")
    mark_step(service.records, "meaning", "fix", "age 는 가입한 지 며칠입니다")
    await service.run({"do": "review", "at": 1})
    if do == "undo":
        await service.run({"do": "apply", "at": 2})
    action = {"do": do, "at": 3, "about": "meaning:age", "column": "age", "text": "가입한 지 며칠"}
    before, root = dict(service.state), service.store.root
    service.store = _CutStore(root)
    service.store.left = writes
    try:
        await service.run(action)
    except _CutPowerError:
        service.state = before
    service.store = FolderStore(root)
    await service.run(action)
    await service.finish()
    fixed = [f["title"] for f in service.report["review"]["fixed"]]
    assert (service.report["plan"]["meanings"]["age"] == "가입한 지 며칠") == bool(fixed) == (do != "undo")


@pytest.mark.parametrize(
    "action",
    [
        {"do": "redo", "step": "meaning"},
        {"do": "fix", "column": "age", "text": "고객 나이"},
        {"do": "fix", "column": "", "text": "동네 가게의 주문 기록"},
    ],
)
async def test_every_action_delivered_twice_is_used_once(service, action):
    while service.records.done[-1]["step"] != "meaning":
        await service.run(service.answer())

    def read_result():
        waiting = {k: v for k, v in service.records.waiting.items() if k != "clock"}  # 걸린 시간은 늘 다르다
        return [e["digest"] for e in service.records.done], waiting, len(service.ai.calls)

    before = dict(service.state)
    await service.run({**action, "at": 1})
    once = read_result()
    service.state = before
    await service.run({**action, "at": 1})
    assert read_result() == once and not service.view["notice"]


async def test_a_column_can_be_corrected_while_its_step_is_waiting(service):
    while not any(s["id"] == "meaning" and s["status"] == "ask" for s in service.view["steps"]):
        await service.run(service.answer())
    await service.run({"do": "fix", "column": "age", "text": "고객 나이"})
    assert not service.view["notice"]
    await service.finish()
    assert service.report["plan"]["meanings"]["age"] == "고객 나이"


async def test_an_answer_given_on_another_day_keeps_the_day_it_started(service, monkeypatch):
    started, calls = service.records.kept["today"], len(service.ai.calls)

    class Later(diagnosis_session.date):
        @classmethod
        def today(cls):
            return cls(2099, 1, 1)

    monkeypatch.setattr(diagnosis_session, "date", Later)
    service.ai.calls.clear()
    await service.run(service.answer())
    assert service.records.kept["today"] == started and not service.view["notice"]
    assert calls and "first" not in service.ai.calls, "날이 바뀌었다고 처음부터 다시 묻지 않는다"


async def test_screen_knows_which_note_was_used(service):
    assert service.report["notes"] == {"version": 0}
    service.notes = PersonNotes(about="동네 병원의 진료 접수 기록", version=7)
    await service.run(service.answer())
    assert service.report["notes"] == {"version": 7}
