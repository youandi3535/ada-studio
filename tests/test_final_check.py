"""최종 확인 — 단계마다 사람이 확인하고, 고칠 것만 모아 고치고, 모두 확인해야 주제로 간다."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from ada.core.substep_records import FolderStore, SubstepRecords
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.final_check import (
    KINDS,
    apply_plan,
    describe_for_next_stage,
    pass_review,
    read_notes,
    retire_fixes,
    undo_fix,
)
from agents.data_diagnosis.substep_review import (
    CHECKED_STEPS,
    WrongCheckError,
    describe_review,
    judge_steps,
    list_unchecked,
    mark_step,
)
from agents.data_diagnosis.substep_runner import build_screen_view
from agents.data_diagnosis.substep_tasks import build_next_stage_input
from agents.data_diagnosis.substep_work import WrongAnswerError
from tests.diagnosis_fakes import FakeAI, clinic, go, make_runner, read_record, table, yes


def number_of(kind):
    """AI 가 번호로 답하는 고칠 것의 종류."""
    return [name for name, _ in KINDS].index(kind) + 1


async def reach_review(df, root, **said):
    """주제 앞까지 간다. 확인은 하나도 하지 않았다."""
    w = make_runner(df, root, FakeAI(**said), waits=True)
    await w.run_until_blocked()
    while w.asks:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert w.waits_for_review
    return w


def mark_rest_fine(w):
    for step in list_unchecked(w.records):
        mark_step(w.records, step, "ok")


async def fix_by_note(w, step, note="고쳐 주세요"):
    """한 단계에만 고칠 것을 적고, 읽은 대로 고친다."""
    mark_rest_fine(w)
    mark_step(w.records, step, "fix", note)
    await read_notes(w)
    await apply_plan(w)
    await w.run_until_blocked()


def find_checks(w, step):
    return {c["name"]: c for c in read_record(w, step)["checks"]}


async def test_topic_waits_until_every_step_is_checked(tmp_path):
    w = await reach_review(table(), tmp_path)
    assert len(CHECKED_STEPS) == 14 and describe_review(w.records)["checked"] == 0
    with pytest.raises(WrongAnswerError, match="14개"):
        await pass_review(w)
    for step in CHECKED_STEPS[:-1]:
        mark_step(w.records, step, "ok")
    now = describe_review(w.records)
    assert (now["checked"], now["total"], now["left"]) == (13, 14, ["names"])
    with pytest.raises(WrongAnswerError, match="1개"):
        await pass_review(w)
    mark_step(w.records, "names", "ok")
    await w.run_until_blocked()
    assert w.waits_for_review and not w.asks  # 모두 확인해도 사람이 넘어가기를 눌러야 간다
    await pass_review(w)
    await w.run_until_blocked()
    assert [a["id"] for a in w.asks] == ["topic"]


async def test_finished_step_can_be_checked_while_later_steps_run(tmp_path):
    w = make_runner(table(), tmp_path, waits=True)
    await w.run_until_blocked()
    assert w.asks and w.records.done
    mark_step(w.records, "file", "ok")
    with pytest.raises(WrongCheckError, match="끝나지 않은"):
        mark_step(w.records, "target", "ok")
    with pytest.raises(WrongCheckError):
        mark_step(w.records, "topic", "ok")
    await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert judge_steps(w.records)["file"] == "ok"


async def test_choosing_to_fix_without_words_is_not_checked_yet(tmp_path):
    w = await reach_review(table(), tmp_path)
    mark_rest_fine(w)
    mark_step(w.records, "odd", "fix", "   ")
    assert list_unchecked(w.records) == ["odd"]
    with pytest.raises(WrongCheckError, match="1,000자"):
        mark_step(w.records, "odd", "fix", "가" * 1001)


async def test_check_can_change_even_while_choosing_the_topic(tmp_path):
    w = await reach_review(table(), tmp_path)
    await go(w, until="topic")
    assert w.asks
    mark_step(w.records, "row", "fix", "한 줄은 고객 한 명입니다")
    assert w.waits_for_review and not w.asks  # 고를 주제가 사라지고 확인으로 돌아온다
    with pytest.raises(WrongAnswerError):
        w.accept_answers("topic", {"topic": {"how": "unknown"}})
    asked = len(w.agent._ask_model.calls)
    mark_step(w.records, "row", "ok")
    assert w.waits_for_review  # 되돌려도 넘어가기를 다시 눌러야 한다. 그래야 멈춘 진단이 다시 나아간다
    assert next(x for x in build_screen_view(w)["steps"] if x["id"] == "topic")["status"] == "todo"
    await pass_review(w)
    await w.run_until_blocked()
    assert [a["id"] for a in w.asks] == ["topic"] and len(w.agent._ask_model.calls) == asked


async def test_check_of_an_old_result_is_refused(tmp_path):
    w = await reach_review(table(), tmp_path)
    mark_step(w.records, "row", "ok", seen=describe_review(w.records)["seen"]["row"])
    with pytest.raises(WrongCheckError, match="바뀌었습니다"):
        mark_step(w.records, "odd", "ok", seen="옛 지문")


async def test_reading_shows_before_and_after_and_changes_nothing(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("row"), "value": "고객 한 명"}]})
    mark_rest_fine(w)
    mark_step(w.records, "row", "fix", "주문이 아니라 고객 한 명입니다")
    before = w.records.make_fingerprint()
    await read_notes(w)
    fix, note = describe_review(w.records)["plan"]
    assert (fix["before"], fix["after"], fix["step"]) == ("주문 한 건", "고객 한 명", "row")
    assert note["value"] == "주문이 아니라 고객 한 명입니다"
    assert w.records.make_fingerprint() == before


async def test_only_changed_steps_are_checked_again_and_nothing_is_asked_twice(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("row"), "value": "고객 한 명"}]})
    await fix_by_note(w, "row")
    assert w.waits_for_review and not w.asks  # 뒤 단계의 똑같은 질문은 앞의 답을 그대로 쓴다
    assert "고객 한 명" in read_record(w, "row")["result"]
    assert find_checks(w, "row")["사람이 고친 것: 무엇을 하나씩 적은 표인지"]["who"] == "사람"
    left = list_unchecked(w.records)
    assert "row" in left and not {"file", "read", "join", "form", "pii", "names"} & set(left)


async def test_step_is_checked_again_when_its_fix_lands_on_another_step(tmp_path):
    """1번에 적은 말이 6번의 것을 고쳤다. 1번의 결과는 그대로지만, 적은 대로 되었는지 다시 본다."""
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("row"), "value": "고객 한 명"}]})
    await fix_by_note(w, "file")
    assert judge_steps(w.records)["file"] == "changed"
    mark_step(w.records, "file", "ok")
    assert judge_steps(w.records)["file"] == "ok"


@pytest.mark.parametrize(
    ("said", "step", "shown"),
    [
        ({"kind": number_of("about"), "value": "학원 수강 기록"}, "meaning", "학원 수강 기록"),
        ({"kind": number_of("meaning"), "column": "age", "value": "가입한 지 며칠"}, "meaning", "가입한 지 며칠"),
        ({"kind": number_of("code"), "column": "result", "cell": "보류", "value": "다시 심사"}, "meaning", "다시 심사"),
        (
            {"kind": number_of("goal"), "value": "취소가 얼마나 나는지 알고 싶다"},
            "purpose",
            "취소가 얼마나 나는지 알고 싶다",
        ),
        ({"kind": number_of("target"), "column": "amount"}, "target", "amount"),
        ({"kind": number_of("hide"), "column": "age", "value": "hide"}, "pii", "값을 가림"),
        ({"kind": number_of("time"), "column": "age", "value": "after"}, "late", "결과를 보고 적은 열"),
        (
            {"kind": number_of("blank"), "column": "closed_fee", "value": "아직 끝나지 않은 주문"},
            "blank",
            "아직 끝나지 않은 주문",
        ),
        ({"kind": number_of("name"), "column": "age", "value": "days joined"}, "names", "days_joined"),
    ],
)
async def test_every_kind_of_fix_really_lands(tmp_path, said, step, shown):
    w = await reach_review(table(), tmp_path, note={"fixes": [said]})
    await fix_by_note(w, step)
    while w.asks:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert not w.stopped
    done = [c for c in read_record(w, step)["checks"] if c["name"].startswith("사람이 고친 것")]
    assert len(done) == 1 and done[0]["text"].endswith(shown)


async def test_told_early_column_is_no_longer_pointed_at(tmp_path):
    w = await reach_review(
        table(), tmp_path, note={"fixes": [{"kind": number_of("time"), "column": "closed_fee", "value": "before"}]}
    )
    assert "closed_fee" in w.open_final_work().state["look_into"]
    await fix_by_note(w, "late")
    state = w.open_final_work().state
    assert "closed_fee" not in state["look_into"] and "closed_fee" not in read_record(w, "late")["result"]


@pytest.mark.parametrize(
    ("column", "value", "freed"), [("담당자", "김민{}", True), ("휴대폰", "010-1234-{:04d}", False)]
)
async def test_hidden_column_can_be_shown_unless_it_holds_numbers_or_mail(tmp_path, column, value, freed):
    letters = "가나다라마바사아자차카타파하" * 50
    values = [value.format(i if "04d" in value else letters[i]) for i in range(600)]
    w = await reach_review(
        clinic(**{column: values}),
        tmp_path,
        target="치료결과",
        note={"fixes": [{"kind": number_of("hide"), "column": column, "value": "show"}]},
    )
    assert column in w.open_final_work().get_report()["pii"]
    await fix_by_note(w, "pii")
    assert (column not in w.open_final_work().get_report()["pii"]) == freed


@pytest.mark.parametrize(
    ("said", "why"),
    [
        ({"kind": number_of("meaning"), "column": "없는열", "value": "x"}, "찾지 못했습니다"),
        ({"kind": number_of("code"), "column": "result", "cell": "환불", "value": "x"}, "적힌 줄이 없습니다"),
        ({"kind": number_of("target"), "column": "order_no"}, "쓸 수 없는 열"),
        ({"kind": number_of("name"), "column": "age", "value": "amount"}, "다른 열이 쓰고"),
        ({"kind": number_of("row"), "value": "주문 한 건"}, "이미 그렇게"),
        ({"kind": number_of("time"), "column": "age", "value": "글쎄"}, "읽지 못했습니다"),
    ],
)
async def test_fix_that_cannot_be_made_says_why_and_is_not_applied(tmp_path, said, why):
    w = await reach_review(table(), tmp_path, note={"fixes": [said]})
    mark_rest_fine(w)
    mark_step(w.records, "names", "fix", "이렇게 바꿔 주세요")
    await read_notes(w)
    assert why in describe_review(w.records)["plan"][0]["why_not"]
    before = w.records.make_fingerprint()
    await apply_plan(w)
    assert w.records.make_fingerprint() == before
    assert [f["kind"] for f in describe_review(w.records)["fixes"]] == ["note"]  # 적은 말은 남는다


async def test_request_for_later_stages_is_passed_on_without_redoing(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("other"), "value": "평균으로"}]})
    before = w.records.make_fingerprint()
    await fix_by_note(w, "blank", "빈칸은 평균으로 채워 주세요")
    assert w.records.make_fingerprint() == before and not list_unchecked(w.records)
    await go(w)
    given = build_next_stage_input(w.open_final_work())
    assert given["review"]["notes"] == [{"step": "blank", "text": "빈칸은 평균으로 채워 주세요"}]
    assert "사람이 적은 말: 빈칸은 평균으로 채워 주세요" in given["plan"]["later"]
    assert len(given["review"]["checked"]) == 14


async def test_words_changed_after_reading_are_read_again(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("row"), "value": "고객 한 명"}]})
    mark_rest_fine(w)
    mark_step(w.records, "row", "fix", "고객 한 명")
    await read_notes(w)
    mark_step(w.records, "row", "fix", "아니, 상담 한 건")
    with pytest.raises(WrongAnswerError, match="바뀌었습니다"):
        await apply_plan(w)
    assert describe_review(w.records)["plan"] == [] and describe_review(w.records)["fixes"] == []


async def test_undo_brings_back_the_first_answer(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("target"), "column": "amount"}]})
    await fix_by_note(w, "target")
    while w.asks:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert w.open_final_work().state["target"] == "amount"
    w.agent._ask_model.said["note"] = {"fixes": [{"kind": number_of("target"), "column": "age"}]}
    await fix_by_note(w, "target", "다시 바꿔 주세요")  # 거듭 고쳐도 돌아갈 곳은 사람이 처음 한 답이다
    while w.asks:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    await undo_fix(w, {"about": "target:"})
    await w.run_until_blocked()
    while w.asks:
        assert "target" not in {a["id"] for a in w.asks}, "이미 한 답을 다시 묻지 않는다"
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert w.open_final_work().state["target"] == "result"
    with pytest.raises(WrongAnswerError, match="거둘 수"):
        await undo_fix(w, {"about": "target:"})


async def test_undo_brings_back_an_answer_of_the_step_still_asking(tmp_path):
    w = make_runner(table(), tmp_path, FakeAI(), waits=True)
    await w.run_until_blocked()
    while "about_data" not in {a["id"] for a in w.asks}:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    told = {"how": "no", "value": None, "text": "주문 기록"}
    await w.accept_and_run(w.now.spec["id"], {a["id"]: told if a["id"] == "about_data" else yes(a) for a in w.asks})
    assert w.asks and "about_data" in w.draft["answers"], "같은 단계의 다음 질문이 떠 있어야 한다"
    w.correct_by_person("", "환불 기록")
    await w.run_until_blocked()
    await undo_fix(w, {"about": "about:"})
    assert w.draft["earlier"]["about_data"]["value"] == "주문 기록"


async def test_earlier_fix_survives_going_back_to_a_step_before_it(tmp_path):
    """앞 단계를 다시 해도 뒤 단계에서 고친 것이 사라지지 않는다."""
    w = await reach_review(
        table(), tmp_path, note={"fixes": [{"kind": number_of("name"), "column": "age", "value": "days"}]}
    )
    await fix_by_note(w, "names")
    w.correct_by_person("age", "가입한 지 며칠")
    await w.run_until_blocked()
    while w.asks:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    w.agent._ask_model.said["note"] = {"fixes": [{"kind": number_of("row"), "value": "고객 한 명"}]}
    await fix_by_note(w, "row")
    while w.asks:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    work = w.open_final_work()
    assert work.state["rename"]["age"] == "days"
    assert work.get_known_meanings()["columns"]["age"]["meaning"] == "가입한 지 며칠"
    assert work.state["row"] == "고객 한 명"


async def test_checks_and_fixes_remain_after_restart(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("row"), "value": "고객 한 명"}]})
    mark_rest_fine(w)
    mark_step(w.records, "row", "fix", "고객 한 명")
    await read_notes(w)
    again = make_runner(table(), tmp_path, FakeAI(), waits=True)
    assert again.waits_for_review and len(describe_review(again.records)["plan"]) == 2
    await apply_plan(again)
    await again.run_until_blocked()
    assert "고객 한 명" in read_record(again, "row")["result"]


async def test_screen_side_needs_only_the_records(tmp_path):
    w = await reach_review(table(), tmp_path)
    records = SubstepRecords(FolderStore(tmp_path), "job1")
    mark_step(records, "file", "ok")
    assert describe_review(records)["checked"] == 1 == build_screen_view(w)["review"]["checked"]


async def test_same_question_to_ai_is_answered_from_memory_in_the_same_order():
    agent, said = DataDiagnosisAgent(), iter(['{"a": 1}', '{"a": 2}', '{"a": 3}'])

    async def ask_once(*_, **__):
        return next(said)

    agent._ask_once = ask_once
    assert [await agent._ask_model("규칙", "질문", 50) for _ in range(2)] == [{"a": 1}, {"a": 2}]  # 일부러 두 번 묻는다
    agent.past_answers.load_answers({"ai_before": agent.past_answers.said})
    assert [await agent._ask_model("규칙", "질문", 50) for _ in range(3)] == [{"a": 1}, {"a": 2}, {"a": 3}]


async def test_a_misread_fix_can_be_left_out_and_the_note_still_goes_on(tmp_path):
    fixes = [
        {"kind": number_of("meaning"), "column": "age", "value": "가입한 지 며칠"},
        {"kind": number_of("row"), "value": "고객 한 명"},
    ]
    w = await reach_review(table(), tmp_path, note={"fixes": fixes})
    mark_rest_fine(w)
    mark_step(w.records, "meaning", "fix", "age 는 가입한 지 며칠인지예요")
    await read_notes(w)
    await apply_plan(w, {"skip": ["row:"]})
    await w.run_until_blocked()
    now = describe_review(w.records)
    assert [f["about"] for f in now["fixes"]] == ["meaning:age", "note:meaning"]
    assert w.records.done[5]["body"]["out"] and "고객 한 명" not in str(read_record(w, "row"))


async def test_a_note_read_as_nothing_known_is_only_told(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": 99, "column": "age"}, {"kind": "열의 뜻"}]})
    mark_rest_fine(w)
    mark_step(w.records, "meaning", "fix", "잘 봤습니다")
    await read_notes(w)
    assert [f["kind"] for f in describe_review(w.records)["plan"]] == ["note"]


async def test_a_later_answer_replaces_an_older_fix(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("target"), "column": "amount"}]})
    await fix_by_note(w, "target")
    assert w.open_final_work().state["target"] == "amount"
    retire_fixes(w, ("target",))
    w.go_back("target", {"target": {"how": "no", "value": "result"}}, ask_all=False)
    await w.run_until_blocked()
    while w.asks:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert w.open_final_work().state["target"] == "result"
    assert not any(name.startswith("사람이 고친 것") for name in find_checks(w, "target"))


async def test_two_fixes_of_the_target_leave_only_the_last(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": [{"kind": number_of("target"), "column": "amount"}]})
    await fix_by_note(w, "target", "맞힐 것은 amount")
    while w.asks:
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    w.agent._ask_model.said["note"] = {"fixes": [{"kind": number_of("target"), "column": "age"}]}
    await fix_by_note(w, "target", "아니요, age 입니다")
    assert [f["after"] for f in describe_review(w.records)["fixes"] if f["kind"] == "target"] == ["age"]
    assert w.records.done[10]["step"] == "target" and w.open_final_work().state["target"] == "age"


async def test_check_changed_while_the_topic_is_being_settled_stops_the_end(tmp_path):
    w = await reach_review(table(), tmp_path)
    mark_rest_fine(w)
    await pass_review(w)
    await w.run_until_blocked()
    answers, real = {a["id"]: yes(a) for a in w.asks}, w.tasks["topic"]

    async def change_mind(step):
        await real(step)
        mark_step(w.records, "pii", "fix", "order_no 를 가려 주세요")

    w.tasks = {**w.tasks, "topic": change_mind}
    await w.accept_and_run("topic", answers)
    assert not w.finished and w.waits_for_review and len(w.records.done) == 14
    w.tasks = {**w.tasks, "topic": real}
    mark_step(w.records, "pii", "ok")
    await pass_review(w)
    await w.run_until_blocked()
    assert w.finished  # 이미 고른 주제는 다시 묻지 않는다


async def test_a_told_note_can_be_written_again_or_taken_back(tmp_path):
    w = await reach_review(table(), tmp_path, note={"fixes": []})
    await fix_by_note(w, "odd", "나이를 더 봐 주세요")
    assert judge_steps(w.records)["odd"] == "told"
    mark_step(w.records, "odd", "fix", "나이를 더 봐 주세요")
    assert judge_steps(w.records)["odd"] == "fix"  # 같은 글이라도 다시 누르면 고쳐 적을 수 있다
    await read_notes(w)
    await apply_plan(w)
    await undo_fix(w, {"about": "note:odd"})
    assert judge_steps(w.records)["odd"] == "none"
    assert not describe_for_next_stage(w.records)["notes"]


async def test_checks_sent_at_once_are_all_kept(tmp_path):
    w = await reach_review(table(), tmp_path)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda step: mark_step(w.records, step, "ok"), CHECKED_STEPS))
    assert describe_review(w.records)["checked"] == 14
