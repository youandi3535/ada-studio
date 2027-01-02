"""해야 할 확인을 하나도 말없이 건너뛰지 않는다 — 답이 없으면 멈춰 다시 묻고, 개수가 많다고 버리지 않는다."""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import Masker
from agents.data_diagnosis import time_plan
from agents.data_diagnosis.column_meanings import ONLY_BRIEFLY, find_column_meanings
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.investigation_prompt import RANGE_RULES
from agents.data_diagnosis.meaning_checks import _to_be_asked
from agents.data_diagnosis.substep_runner import build_screen_view
from agents.data_diagnosis.substep_work import (
    WrongAnswerError,
    _convert_names_to_numbers,
    _keep_listed_items,
    by_its_name,
)
from agents.data_diagnosis.time_plan import ONE_ANSWER, seconds_to_wait
from agents.data_diagnosis.topic_choice import SUGGEST_TASK
from agents.tool_use_loop import ToolUsingAgent, UnreadableAnswerError
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.similar_labels import find_similar_labels
from tests.diagnosis_fakes import LISTED, MARKS, FakeAI, Reader, clinic, go, make_runner, read_record, table
from tools.person_notes import PersonNotes
from tools.table_reader import read_table

ALL_MISSED = "이 확인 없이 계속하기로 했습니다"


class Thorough:
    """물은 것에는 빠짐없이 답하는 AI. FakeAI 가 빈 답을 하는 물음을 채운다."""

    def __init__(self, *a, **said):
        full = {
            "happened": {"happened": ["amount"]}, "nature": {"is": "records", "why": "한 건씩 적음"},
            "goal": {"goal": "결과 예측"}, "never": {"pairs": []}, "filled": {"found": None}, "answers": {"is": "yes"},
        }  # fmt: skip
        super().__init__(*a, **{**full, **said})

    async def __call__(self, rules, question, max_tokens):
        if rules == RANGE_RULES:
            return dict.fromkeys(re.findall(r"^- (.+?): ", question, re.M), [None, None])
        if "미리 적을 수 있는 값인지 가립니다" in question:
            return {"row": "주문", "columns": {}}
        if lines := re.findall(r"^줄(\d+)\)", question, re.M):
            return {f"줄{n}": "daily" for n in lines}
        said = await super().__call__(rules, question, max_tokens)
        empty = {
            "late_each": "전",
            "late_check": {"when": "주문 때", "is": "before"},
            "marks": {"use": "all"},
            "codes": {},
        }
        if said == {} and self.calls[-1] in empty and self.calls[-1] not in self.said:
            lines = LISTED.findall(question.split("[자료 끝]")[-1])
            return {re.sub(r"^\d+\) ", "", x).split(" ")[0].rstrip(":"): empty[self.calls[-1]] for x in lines}
        return said


class ThoroughAI(Thorough, FakeAI):
    pass


class ThoroughReader(Thorough, Reader):
    pass


def breaks_on(base, *kinds):
    """정한 물음에서만 끊기는 AI. down 을 끄면 다시 답한다."""

    class Broken(base):
        down = True

        async def __call__(self, rules, question, max_tokens):
            task = question.split("[자료 끝]")[-1]
            if self.down and any(MARKS[k] in task for k in kinds):
                self.calls.append("down")
                raise ConnectionError("끊김")
            return await super().__call__(rules, question, max_tokens)

    return Broken


async def without_it(w, special=None):
    """멈출 때마다 한 번 더 해 보고, 그래도 안 되면 확인 없이 잇는다."""
    for _ in range(60):
        await go(w, special)
        if not w.no_answer:
            return
        if not w.may_go_without:
            w.try_again()
            await go(w, special)
        w.try_again(go_without=True)
    raise AssertionError("끝나지 않는다")


# ---------------------------------------------------------------------------
# 답을 받지 못했을 때
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kind, at", [("first", "file"), ("columns", "meaning"), ("target", "target"), ("late", "late")]
)
async def test_the_walk_stops_where_the_ai_did_not_answer_and_goes_on_later(tmp_path, kind, at):
    ai = breaks_on(ThoroughReader if kind == "columns" else ThoroughAI, kind)(
        "치료결과" if kind == "columns" else "result"
    )
    w = make_runner(clinic() if kind == "columns" else table(), tmp_path, ai)
    await go(w)
    assert w.no_answer and not w.finished and w.now.spec["id"] == at
    assert at not in [e["step"] for e in w.records.done]  # 마치지 못한 단계를 마친 것으로 저장하지 않는다
    assert build_screen_view(w)["no_answer"] and "다시 시도" in build_screen_view(w)["stopped"] and not w.asks
    before = [c for c in ai.calls if c != "down"]
    ai.down = False
    w.try_again()
    await go(w)
    assert w.finished, w.stopped
    assert ai.calls.count("first") <= max(1, before.count("first"))  # 이미 받은 답은 다시 묻지 않는다
    assert not any("missed:" in k for k in w.open_final_work().state.get("unknowns") or {})


async def test_going_on_without_an_answer_needs_a_second_try_and_is_never_a_pass(tmp_path):
    w = make_runner(table(), tmp_path, breaks_on(FakeAI, "late")())
    with pytest.raises(WrongAnswerError):
        w.try_again()  # 멈춘 적이 없다
    await go(w)
    with pytest.raises(WrongAnswerError):
        w.try_again(go_without=True)  # 한 번은 다시 해 본 뒤에만 고를 수 있다
    await without_it(w)
    assert w.finished, w.stopped
    state = w.open_final_work().state
    assert any(ALL_MISSED in c["text"] for c in read_record(w, "late")["checks"])
    assert state["verdict"]["level"] != "pass" and "missed:late" in state["unknowns"]
    assert any("AI 의 답을 받지 못한 확인" in r for r in state["verdict"]["reasons"])


async def test_columns_without_any_answer_are_not_called_written_before_the_result(tmp_path):
    w = make_runner(table(), tmp_path, breaks_on(FakeAI, "late", "late_each", "late_check")())
    await without_it(w)
    assert w.finished, w.stopped
    state = w.open_final_work().state
    assert {"amount", "age", "closed_fee"} <= set(state["look_into"])
    assert set(state["look_when"].values()) <= {"unknown", "after"}


async def test_columns_the_ai_could_not_read_are_not_called_confirmed(tmp_path):
    w = make_runner(clinic(), tmp_path, breaks_on(Reader, "columns")("치료결과"))
    await without_it(w)
    assert any(c["name"] == "AI 가 읽지 못한 열" for c in read_record(w, "meaning")["checks"])
    assert all(k["state"] == "unknown" for k in w.open_final_work().get_known_meanings()["columns"].values())


async def test_an_ai_that_never_answers_ends_with_everything_marked_unseen(tmp_path):
    class Dead(FakeAI):
        async def __call__(self, *a):
            raise ConnectionError("끊김")

    w = make_runner(table(), tmp_path, Dead())
    await without_it(w, {"target": {"how": "no", "value": "result"}})
    assert w.finished, w.stopped
    assert w.open_final_work().state["verdict"]["level"] != "pass"
    assert {"missed:file", "missed:meaning", "missed:late"} <= set(w.open_final_work().state["unknowns"])


async def test_giving_up_one_check_does_not_give_up_the_next_one(tmp_path):
    w = make_runner(table(), tmp_path, breaks_on(ThoroughAI, "late", "late_each")())
    await go(w)
    w.try_again()
    await go(w)
    w.try_again(go_without=True)
    await go(w)
    assert w.no_answer and not w.may_go_without  # 다음 확인에서 다시 멈춘다


async def test_topics_made_by_calculation_are_not_passed_off_when_the_ai_is_cut_off(tmp_path):
    class NoTopics(ThoroughAI):
        down = True

        async def __call__(self, rules, question, max_tokens):
            if self.down and SUGGEST_TASK in question:
                raise ConnectionError("끊김")
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(table(), tmp_path, NoTopics())
    await go(w)
    assert w.no_answer and w.now.spec["id"] == "topic"
    await without_it(w)
    assert w.finished and w.open_final_work().state["topic"]["title"]  # 확인 없이 가도 고를 주제는 있다


def test_meanings_read_for_other_data_are_asked_when_they_could_not_be_read_again():
    asked = _to_be_asked(
        {"zq": {"meaning": "염증 지수", "basis": "guess"}, "나이": {"meaning": "나이", "basis": "guess"}}
    )
    assert asked["zq"]["ask"] and not asked["나이"].get("ask")
    assert asked["zq"]["why"] not in ("", ONLY_BRIEFLY)  # 까닭이 있어야 다시 의심해 읽고 접지 않는다


async def test_reading_cut_off_halfway_still_checks_what_the_data_is(tmp_path):
    """사람도 무슨 자료인지 몰랐던 표를 읽다 끊겼다. 이어 읽어도 무슨 자료인지 다시 확인한다."""
    table, info = read_table(clinic()[["zq", "비용"]].to_csv(index=False).encode(), "csv")
    report = diagnose_table(table, info, target="비용")
    before = {"about": {"what": "짐작한 자료"}, "columns": {}, "notes": ""}
    calls = []

    async def ask(rules, question, tokens):
        calls.append("about" if "무슨 자료인지 파악" in question else "columns")
        if calls == ["columns", "about"]:
            raise ConnectionError("끊김")
        return (
            {"what": "검사 기록"}
            if calls[-1] == "about"
            else {str(i): {"meaning": "염증", "from": "guess"} for i in (1, 2)}
        )

    cut = await find_column_meanings(ask, report, Masker({}), PersonNotes, before)
    assert cut["error"] and cut["unread"]
    done = await find_column_meanings(ask, report, Masker({}), PersonNotes, cut)
    assert not done.get("error") and "unread" not in done and calls[-1] == "about"
    assert done["about"]["what"] == "검사 기록"


async def test_an_empty_answer_about_ranges_is_asked_again_and_said(tmp_path):
    class Silent(ThoroughAI):
        ranges = 0

        async def __call__(self, rules, question, max_tokens):
            if rules == RANGE_RULES:
                self.ranges += 1
                return {}
            return await super().__call__(rules, question, max_tokens)

    wide = {f"잰값{i}": np.random.default_rng(i).normal(50, 9, 600).round(3) for i in range(3)}
    w = make_runner(table().assign(**wide), tmp_path, Silent())
    await go(w)
    assert w.agent._ask_model.ranges == 2
    assert any("있을 수 있는 범위" in c["text"] for c in read_record(w, "odd")["checks"])


def test_answers_are_matched_by_number_or_exact_name():
    names = ["색", "색상코드"]
    assert by_its_name({"열1": "label", "색상코드": "meaning"}, names) == {"색": "label", "색상코드": "meaning"}
    assert by_its_name({"색상코드": "label"}, ["색"], ["색", "색상코드"]) == {}
    assert by_its_name({"줄2) 색상코드": "x", "7": "y"}, names) == {"색상코드": "x"}


# ---------------------------------------------------------------------------
# 답에서 빠뜨렸을 때
# ---------------------------------------------------------------------------
async def test_only_the_names_left_out_are_asked_again(tmp_path):
    class Forgetful(ThoroughAI):
        listed = []

        async def __call__(self, rules, question, max_tokens):
            task = question.split("[자료 끝]")[-1]
            if MARKS["late_each"] in task:
                self.listed.append([re.sub(r"^\d+\) ", "", x).split(" ")[0] for x in LISTED.findall(task)])
                return {self.listed[-1][0]: "전"}  # 늘 첫 열만 답한다
            return await super().__call__(rules, question, max_tokens)

    ai = Forgetful()
    w = make_runner(table(), tmp_path, ai)
    await go(w)
    first, second, *rest = ai.listed
    assert second == first[1:]
    assert sorted(x for r in rest for x in r) == sorted(second[1:])  # 마지막에는 하나씩 묻는다
    assert not any(c["name"] == "AI 가 확인하지 못한 것" for c in read_record(w, "late")["checks"])


async def test_names_never_answered_are_said_to_be_unseen(tmp_path):
    w = make_runner(table(), tmp_path, ThoroughAI(late_each={}))
    await go(w)
    missed = [c for c in read_record(w, "late")["checks"] if c["name"] == "AI 가 확인하지 못한 것"]
    assert len(missed) == 1 and "amount" in missed[0]["text"] and missed[0]["state"] == "unseen"
    assert w.open_final_work().state["verdict"]["level"] != "pass"


async def test_an_answer_without_its_main_field_is_asked_again(tmp_path):
    class Shy(ThoroughAI):
        async def __call__(self, rules, question, max_tokens):
            said = await super().__call__(rules, question, max_tokens)
            return said if self.calls[-1] != "late" or "꼭 적습니다" in question else {"없음": True}

    w = make_runner(table(), tmp_path, Shy())
    await go(w)
    assert "missed:late" not in (w.open_final_work().state.get("unknowns") or {})
    assert "closed_fee" in w.open_final_work().state["look_into"]


async def test_a_cut_off_answer_is_asked_again_with_more_room():
    agent, room = DataDiagnosisAgent(), []

    async def cut(rules, asked, *, max_tokens, earlier=None):
        room.append(max_tokens)
        return '{"1": {"meaning": "나' if len(room) < 2 else '{"1": 3}'

    agent._ask_once = cut
    assert await agent._ask_model("규칙", "질문", 300) == {"1": 3}
    assert room == [300, 600]

    async def never(rules, asked, *, max_tokens, earlier=None):
        return "{"

    agent._ask_once = never
    with pytest.raises(UnreadableAnswerError):
        await agent._ask_model("규칙", "질문", 300)


@pytest.mark.parametrize("by", ["number", "name"])
async def test_a_second_answer_goes_to_the_right_column(tmp_path, by):
    """셋째 열만 빠져 그것만 다시 물었다. 번호로 답하든 이름으로 답하든 그 열의 답이 된다."""

    class ByNumber(ThoroughAI):
        rounds = 0

        async def __call__(self, rules, question, max_tokens):
            task = question.split("[자료 끝]")[-1]
            if MARKS["late_each"] not in task:
                return await super().__call__(rules, question, max_tokens)
            self.rounds += 1
            lines = [re.sub(r"^\d+\) ", "", x).split(" ")[0] for x in LISTED.findall(task)]
            if self.rounds == 1:
                return dict.fromkeys([c for c in lines if c != "closed_fee"], "전")
            assert lines == ["closed_fee"] and "\n1) closed_fee" in task
            return {"1" if by == "number" else "closed_fee": "뒤"}

    ai = ByNumber()
    w = make_runner(table(), tmp_path, ai)
    await go(w)
    assert w.finished and ai.rounds == 2
    assert "missed:late" not in (w.open_final_work().state.get("unknowns") or {})
    assert w.open_final_work().state["look_when"]["closed_fee"] == "after"


async def test_a_list_too_long_to_read_is_asked_in_halves(tmp_path):
    """여러 열을 물은 답이 두 번 다 잘렸다. 단계를 멈추지 않고 나눠 물어 모든 열의 답을 듣는다."""
    sizes = []

    class CutWhenLong(ThoroughAI):
        async def __call__(self, rules, question, max_tokens):
            task = question.split("[자료 끝]")[-1]
            if MARKS["late_each"] in task:
                sizes.append(len(LISTED.findall(task)))
                if sizes[-1] == max(sizes):
                    raise UnreadableAnswerError("잘림")
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(table(), tmp_path, CutWhenLong())
    await go(w)
    assert w.finished and sizes[0] > 2
    assert sizes[1:] == [sizes[0] // 2, sizes[0] - sizes[0] // 2]
    assert "missed:late" not in (w.open_final_work().state.get("unknowns") or {})


def test_a_list_asked_again_is_numbered_from_one():
    names = ["나이", "색", "색상", "비용"]
    task = "할 일\n1) 나이 (a)\n2) 색 (b)\n3) 색상 (c)\n4) 비용 (d)\n답"
    assert _keep_listed_items(task, names, ["색상", "비용"]) == "할 일\n1) 색상 (c)\n2) 비용 (d)\n답"
    assert (
        _convert_names_to_numbers({"3": "뒤"}, ["색상"]) == {}
    )  # 처음 목록의 번호로 답했다. 어느 열인지 모르니 믿지 않는다
    assert _convert_names_to_numbers({"2": "뒤"}, ["색상", "비용"]) == {"2": "뒤"}


# ---------------------------------------------------------------------------
# 느릴 때
# ---------------------------------------------------------------------------
async def test_a_slow_computer_is_asked_exactly_the_same(tmp_path, monkeypatch):
    asked, clock = {}, time.monotonic
    for speed, seconds in (("fast", 0), ("slow", 900)):
        late, mine = [0], asked.setdefault(speed, [])

        class Slow(Reader):
            async def __call__(self, rules, question, max_tokens, *, late=late, mine=mine, seconds=seconds):
                late[0] += seconds
                mine.append(question)
                return await super().__call__(rules, question, max_tokens)

        monkeypatch.setattr(time_plan.time, "monotonic", lambda late=late: clock() + late[0])
        w = make_runner(clinic(), tmp_path / speed, Slow("치료결과"))
        await go(w)
        assert w.finished, w.stopped
    assert asked["fast"] == asked["slow"] and len(asked["fast"]) > 10


async def test_a_long_answer_is_waited_for_longer(monkeypatch):
    agent, waits = DataDiagnosisAgent(), []

    async def once(self, system, prompt, **kw):
        waits.append(self._answer_limit_sec())
        return "{}"

    monkeypatch.setattr(ToolUsingAgent, "_ask_once", once)
    await agent._ask_model("규칙", "질문", 100)
    await agent._ask_model("규칙", "질문", 1850)
    assert waits[0] == ONE_ANSWER and waits[1] == seconds_to_wait(1850) > 300


# ---------------------------------------------------------------------------
# 개수가 많을 때
# ---------------------------------------------------------------------------
async def test_the_reason_of_every_blank_group_is_asked(tmp_path):
    rng = np.random.default_rng(3)
    many = {
        f"잰값{i}": np.where(rng.random(600) < 0.1 + i / 60, np.nan, rng.normal(50, 9, 600).round(1)) for i in range(20)
    }
    w = make_runner(table().assign(**many), tmp_path)
    await go(w, until="odd")
    why = (
        read_record(w, "blank")["delta"]["blank_why"]
        if "delta" in read_record(w, "blank")
        else w.now.state["blank_why"]
    )
    assert all(why[c]["why"] == "아직 끝나지 않아서" for c in many)


async def test_values_of_every_coded_column_are_asked(tmp_path):
    rng = np.random.default_rng(5)
    names = ["모양", "색깔", "재질", "크기", "무늬", "포장", "상표", "원산지"]
    coded = {c: rng.choice(["Q", "W", "E"], 600) for c in names}
    ai = ThoroughReader("치료결과", codes={str(i): {"Q": "가", "W": "나", "E": "다"} for i in range(1, 10)})
    ai.MEANS = {**Reader.MEANS, **{c: {"meaning": f"물건의 {c}", "type": "category", "from": "name"} for c in names}}
    w = make_runner(clinic(**coded), tmp_path, ai)
    seen = [q for _, q in await go(w) if q.startswith("codes:")]
    assert w.finished, w.stopped
    known = w.open_final_work().get_known_meanings()["columns"]
    assert all(known[c]["codes"] == {"Q": "가", "W": "나", "E": "다"} for c in names)
    assert all(known[c]["codes_by"] == "person" for c in names)
    assert len(seen) < len(names)  # 열마다 하나씩 묻지는 않는다


def test_no_similar_name_is_left_out():
    s = pd.Series(
        [x for i in range(12) for x in (*[f"{chr(0xAC00 + 588 * i)}가게"] * 9, f"{chr(0xAC00 + 588 * i)}가게점")]
    )
    assert len(find_similar_labels(s, limit=None)) == 12


async def test_unreadable_second_round_is_split_not_called_unknown():
    """빠뜨린 열을 다시 물은 답을 읽지 못하면 '모르는 열'로 적지 않고 나눠 묻는다. 끝내 못 읽으면 오류다."""
    pool = pd.DataFrame({"물온도": np.arange(50) / 3, "방수": [1, 2] * 25, "층수": [3, 4, 5, 6, 7] * 10})
    table, info = read_table(pool.to_csv(index=False).encode(), "csv")
    asked = []

    async def ask(rules, question, max_tokens):
        if "[열]" not in question:
            return {"what": "물놀이장 기록"}
        asked.append(question.split("[열]")[-1])
        if len(asked) == 1:
            return {"1": {"col": "물온도", "meaning": "물 온도", "type": "amount", "from": "name"}}
        raise UnreadableAnswerError("잘림")

    notes = PersonNotes("물놀이장 기록", "", 1)
    out = await find_column_meanings(ask, diagnose_table(table, info), Masker({}), lambda: notes)
    assert "UnreadableAnswerError" in out["error"]
    assert "방수" in asked[1] and "층수" in asked[1]
    assert "방수" in asked[2] and "층수" not in asked[2]  # 반으로 나눠 물었다
    assert set(out["columns"]) == {"물온도"}
