"""1단계를 세부 단계 하나씩 처리하는 진행기 — 묻고, 적용하고, 저장하고, 이어 가고, 고친다."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ada.core.stage_records import StageChainError
from ada.core.substep_records import FolderStore, SubstepRecords
from ada.security.pii_masking import hide_personal_headers
from agents.data_diagnosis.ai_report import trusted_report
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.file_checks import _keep_names_in_table
from agents.data_diagnosis.plain_question_text import fix_particles, say_easily
from agents.data_diagnosis.substep_runner import SubstepRunner, build_screen_view
from agents.data_diagnosis.substep_tasks import (
    TASKS,
    _group_notes_by_column,
    _list_calculated_columns,
    build_next_stage_input,
    make_next_stage_table,
)
from agents.data_diagnosis.substep_work import (
    WrongAnswerError,
    _convert_names_to_numbers,
    _replace_numbers_with_names,
    merge_records,
    needs_attention,
    remove_time_phrase,
)
from agents.data_diagnosis.value_and_blank_checks import clean_code_meaning
from pipelines.tabular_ml.diagnosis import diagnosis_steps, substep_charts
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.column_measurements import find_blank_links, find_common_values, profile_columns
from pipelines.tabular_ml.diagnosis.data_description import build_stage_record
from pipelines.tabular_ml.diagnosis.substep_charts import make_column_card
from pipelines.tabular_ml.diagnosis.substep_list import INDEX, STEPS, find_substep_of_question
from tests.diagnosis_fakes import (
    BUYERS,
    LISTED,
    MARKS,
    FakeAI,
    Reader,
    book,
    bought,
    bundled,
    clinic,
    excel,
    go,
    make_runner,
    many,
    on_one_sheet,
    read_record,
    table,
    yes,
)


# ---------------------------------------------------------------------------
# 순서와 저장
# ---------------------------------------------------------------------------
async def test_every_step_runs_in_order_and_receives_all_records(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w)
    assert w.finished and not w.stopped
    assert [e["step"] for e in w.records.done] == [s["id"] for s in STEPS]
    for i, e in enumerate(w.records.done):
        assert e["based_on"] == [x["digest"] for x in w.records.done[:i]]
        assert e["body"]["received"] == [s["id"] for s in STEPS[:i]]
        assert e["body"]["checks"] and e["body"]["result"] and e["body"]["out"]


async def test_waiting_question_survives_restart_without_asking_ai_again(tmp_path):
    df = table()
    first = make_runner(df, tmp_path)
    await go(first, until="target")
    again = make_runner(df, tmp_path, ai := FakeAI())
    await again.run_until_blocked()
    assert again.now.spec["id"] == "target" and [a["id"] for a in again.asks] == [a["id"] for a in first.asks]
    assert ai.calls == []
    await go(again)
    straight = make_runner(df, tmp_path / "other")
    await go(straight)
    assert merge_records(again.records.done) == merge_records(straight.records.done)


async def test_waiting_question_of_another_file_is_not_used(tmp_path):
    await go(make_runner(table(), tmp_path), until="file")
    other = make_runner(table(seed=5), tmp_path)
    assert other.draft["answers"] == {} and other.draft["memo"] == {}


async def test_broken_record_is_refused(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w, until="meaning")
    path = next(Path(tmp_path).glob("steps/job1/02-read/*.json"))
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["body"]["result"] = "다른 말"
    path.write_text(json.dumps(saved))
    with pytest.raises(StageChainError):
        SubstepRecords(FolderStore(tmp_path), "job1")


def test_record_folder_cannot_be_escaped(tmp_path):
    with pytest.raises(ValueError):
        SubstepRecords(FolderStore(tmp_path), "../x")
    with pytest.raises(ValueError):
        FolderStore(tmp_path).upload_bytes(b"", "../../x")


# ---------------------------------------------------------------------------
# 답
# ---------------------------------------------------------------------------
async def test_not_final_rows_are_left_out_in_diagnosis_and_in_the_table(tmp_path):
    df = table()
    w = make_runner(df, tmp_path)
    await go(w)
    report = build_next_stage_input(w.open_final_work())
    out = apply_plan(*w.open_final_work().get_table(), report["plan"])
    expected = int((df["result"] != "대기").sum())
    assert len(out) == expected
    assert report["target"]["missing"] == len(df) - expected
    assert "대기" not in set(out[report["plan"]["rename"]["result"]])
    assert "closed_fee" in report["plan"]["look_into"]


@pytest.mark.parametrize("blank", [False, True])
async def test_number_coded_result_can_leave_out_a_value(tmp_path, blank):
    df = table()
    df["result"] = df["result"].map({"성공": 1, "실패": 0, "보류": 2, "대기": 5})
    if blank:
        df["result"] = df["result"].astype(float)
        df.loc[:9, "result"] = np.nan
    w = make_runner(df, tmp_path)
    await go(w, {"final:result": {"how": "no", "value": ["5"]}})
    assert w.finished, w.stopped
    out = apply_plan(*w.open_final_work().get_table(), build_next_stage_input(w.open_final_work())["plan"])
    assert set(out.iloc[:, -1].astype(float) if "result" not in out else out["result"].astype(float)) == {0.0, 1.0, 2.0}


async def test_kept_values_are_kept_when_person_disagrees(tmp_path):
    df = table()
    w = make_runner(df, tmp_path)
    await go(w, {"final:result": {"how": "no", "value": ["__none__"]}})
    assert len(
        apply_plan(*w.open_final_work().get_table(), build_next_stage_input(w.open_final_work())["plan"])
    ) == len(df)


async def test_late_blocking_question_of_an_earlier_step_is_asked_now(tmp_path):
    """맞힐 값에 '모름'이 있으면 그 질문은 맞힐 값을 정한 뒤에야 생긴다 — 지나간 단계라고 버리지 않는다."""
    df = table()
    df.loc[df["result"] == "대기", "result"] = "모름"
    w = make_runner(df, tmp_path)
    seen = await go(w, {"final:result": {"how": "no", "value": ["__none__"]}})
    assert ("target", "code:result=모름") in seen
    assert w.finished
    assert not [q for q in w.open_final_work().get_report()["questions"] if q["blocking"] and q["answer"] is None]


async def test_unknown_never_does_the_opposite_of_what_is_shown(tmp_path):
    """'모름'이면 나중 값으로 의심한 열은 빠지고, 중요한 것을 모름으로 두면 판정이 '주의' 이상이다."""
    w = make_runner(table(), tmp_path)
    await go(w, {"target": {"how": "unknown"}})
    report = build_next_stage_input(w.open_final_work())
    assert "closed_fee" in report["plan"]["look_into"]
    assert report["verdict"]["level"] == "caution"
    assert any("무엇을 맞힐지" in r for r in report["verdict"]["reasons"])


async def test_target_unknown_without_guess_stops(tmp_path):
    w = make_runner(table(), tmp_path, FakeAI(target="없는 열"))
    await go(w)
    assert "맞힐 값" in w.stopped and w.now.spec["id"] == "target"


@pytest.mark.parametrize("shape, word", [("grouped", "묶어 센"), ("fixed", "정해 둔 값")])
async def test_table_that_is_not_a_record_ends_in_the_first_step(tmp_path, shape, word):
    ai = FakeAI(first={"goal": "", "row": "항목", "shape": shape})
    w = make_runner(table(), tmp_path, ai)
    await go(w)
    assert word in w.stopped and w.now.spec["id"] == "file" and w.records.done == []
    assert set(ai.calls) <= {"first", "happened"}
    assert failed(w) == ["표의 모양"]


def failed(w):
    return [r["name"] for r in w.now.charts["gate"]["rows"] if r["ok"] is False]


def numbers(rows, cols):
    return pd.DataFrame(np.arange(rows * cols).reshape(rows, cols), columns=[f"c{i}" for i in range(cols)])


@pytest.mark.parametrize(
    "body, name",
    [
        (numbers(20, 5), "줄"),
        (numbers(500_001, 2), "줄"),
        (numbers(300, 101), "열"),
        (numbers(45_000, 95), "칸 (줄 × 열)"),
        (b"\x00\x01\x02", "파일 형식"),
        (b"", "파일 형식"),
    ],
)
async def test_table_out_of_range_ends_in_the_first_step_without_asking_anyone(tmp_path, body, name):
    w = make_runner(body, tmp_path, ai := FakeAI())
    seen = await go(w)
    assert w.stopped and w.now.spec["id"] == "file" and w.records.done == []
    assert seen == [] and ai.calls == []
    assert name in failed(w)


async def test_file_that_is_too_heavy_is_not_even_opened(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.table_size.MAX_FILE_BYTES", 1000)
    w = make_runner(table(), tmp_path, ai := FakeAI())
    await go(w)
    assert failed(w) == ["파일 크기"] and "받을 수 있는 크기" in w.stopped
    assert ai.calls == [] and w._tables == {}


async def test_table_without_a_possible_result_ends_in_the_first_step(tmp_path):
    df = pd.DataFrame({"order_no": [f"K{i:05d}" for i in range(300)], "shop": "서울", "kind": "가"})
    w = make_runner(df, tmp_path)
    await go(w)
    assert w.stopped and w.now.spec["id"] == "file"


CODES = pd.DataFrame({"code_no": [f"C{i:05d}" for i in range(900)], "kind": "가", "use": "Y"})


async def test_picking_a_sheet_that_cannot_be_used_ends_in_the_first_step(tmp_path):
    w = excel(book(codes=CODES, data=table(200)), tmp_path)
    await go(w, {"sheet": {"how": "no", "value": "codes"}})
    assert w.now.spec["id"] == "file" and "분석할 수 없습니다" in w.stopped and failed(w)
    await w.redo_from("file")
    await go(w, {"sheet": {"how": "no", "value": "data"}}, until="meaning")
    assert not w.stopped and w.records.done[0]["step"] == "file"


async def test_picking_a_sheet_that_is_too_wide_ends_with_the_reason_and_can_be_changed(tmp_path):
    w = excel(book(wide=numbers(300, 120), data=table(300)), tmp_path)
    await go(w, {"sheet": {"how": "no", "value": "wide"}})
    assert w.now.spec["id"] == "file" and "120개" in w.stopped and failed(w) == ["열"]
    first = build_screen_view(w)["steps"][0]
    assert first["status"] == "stop" and first["fixable"]
    await w.redo_from("file")
    await go(w, {"sheet": {"how": "no", "value": "data"}}, until="meaning")
    assert not w.stopped


async def test_another_sheet_is_offered_and_looked_at_from_the_start(tmp_path):
    """가장 큰 표로는 안 되고 다른 표로는 된다 — 앞 표에 한 답을 새 표에 쓰지 않는다."""
    codes = pd.DataFrame({"code_no": [f"C{i:05d}" for i in range(9000)], "kind": "가", "use": "Y"})
    w = excel(book(codes=codes, data=table(200)), tmp_path)
    seen = await go(w, {"sheet": {"how": "no", "value": "data"}}, until="meaning")
    assert not w.stopped, w.stopped
    assert [q for step, q in seen if step == "file"] == ["sheet"]
    assert any("표" in a["title"] and a["answer"]["value"] == "data" for a in w.records.done[0]["body"]["asked"])
    assert len(w.now.get_table()[0]) == 200


@pytest.mark.parametrize("extra", [{}, {"kind": "가"}])
async def test_result_alone_is_not_enough_to_learn(tmp_path, extra):
    df = table()[["order_no", "result"]].assign(**extra)
    w = make_runner(df, tmp_path, ai := FakeAI())
    await go(w)
    assert w.now.spec["id"] == "file" and failed(w) == ["배우는 데 쓸 열"] and len(set(ai.calls)) <= 3


@pytest.mark.parametrize("answer, ends", [("hide", True), ("keep", False)])
async def test_hidden_columns_are_asked_before_giving_up(tmp_path, answer, ends):
    df = table()[["result"]]
    df["담당자"] = ["김서준", "이하은", "박도윤", "최지우"] * 150
    w = make_runner(df, tmp_path)
    seen = await go(
        w, {"hidden_needed": {"how": "no" if answer == "keep" else "yes", "value": answer}}, until="meaning"
    )
    assert ("file", "hidden_needed") in seen
    assert bool(w.stopped and w.now.spec["id"] == "file") == ends


async def test_personal_values_are_hidden_from_the_very_first_question_to_the_ai(tmp_path):
    asked = []

    class Listening(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            asked.append(question)
            return await super().__call__(rules, question, max_tokens)

    df = table().assign(고객명=["김서준", "이하은", "박도윤", "최지우"] * 150)
    await go(make_runner(df, tmp_path, Listening()), until="meaning")
    assert asked and not any(name in q for q in asked for name in ("김서준", "이하은", "박도윤", "최지우"))


PEOPLE = ["김서준", "이하은", "박도윤", "최지우", "정예준", "강서연", "조민준", "윤지호", "장수빈", "임하준"]


@pytest.mark.parametrize("shape", ["record", "flipped"])
@pytest.mark.parametrize("header", ["names", "phones"])
async def test_personal_words_in_the_header_never_leave(tmp_path, shape, header):
    rng = np.random.default_rng(0)
    phones = [f"010-1234-{i:04d}" for i in range(10)]
    df = pd.DataFrame(rng.integers(1, 6, (60, 10)), columns=PEOPLE if header == "names" else phones)
    df.insert(0, "문항", [f"q{i}" for i in range(60)])
    if header == "phones":
        df = pd.concat([pd.DataFrame([["이름", *PEOPLE]], columns=df.columns), df], ignore_index=True)
    asked = []

    class Listening(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            asked.append(question)
            said = await super().__call__(rules, question, max_tokens)
            return {**said, "shape": shape} if self.calls[-1] == "first" else said

    w = make_runner(df, tmp_path, Listening())
    await go(w)
    kept = "".join(p.read_text(encoding="utf-8") for p in Path(tmp_path).rglob("*.json"))
    shown = json.dumps(build_screen_view(w), ensure_ascii=False, default=str)
    for word in (*PEOPLE, *phones):
        assert not any(word in q for q in asked) and word not in kept and word not in shown


def test_ordinary_headers_are_left_alone():
    for names in (
        ["주문일", "이용자", "고객명", "나이", "지역", "성별", "금액"],
        ["이용료", "주문량", "배송비", "구매일", "방문수", "정산액"],
        ["남성용", "여성용", "강원도", "제주도", "경기도"],
        ["Order Date", "Unit Price", "Ship Mode", "Customer Name", "Sales Amount"],
        ["id", "sepal length", "sepal width", "species"],
    ):
        assert hide_personal_headers(names) == names


def test_hidden_header_follows_the_person_not_the_position():
    """여러 파일을 이을 때 다른 사람의 열이 섞이지 않고, 잇는 열은 그대로 남는다."""
    one = hide_personal_headers(["문항", "구분", *PEOPLE], b"k")
    two = hide_personal_headers(["문항", "구분", *PEOPLE[::-1]], b"k")
    assert one[:2] == two[:2] == ["문항", "구분"]
    assert one[2:] == two[2:][::-1] and len(set(one)) == len(one)
    assert not set(PEOPLE) & set(one)
    assert one[2:] != hide_personal_headers(["문항", "구분", *PEOPLE], b"other")[2:]


async def test_turned_table_that_cannot_be_used_does_not_go_back_to_the_first_shape(tmp_path):
    turned = pd.DataFrame([["가"] * 80] * 56, columns=[f"s{i}" for i in range(80)])
    turned.insert(0, "item", [f"m{i}" for i in range(56)])

    class Turned(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            said = await super().__call__(rules, question, max_tokens)
            return {**said, "shape": "flipped"} if self.calls[-1] == "first" else said

    w = excel(book(turned=turned, data=table(150)), tmp_path, Turned())
    await go(w, {"sheet": {"how": "no", "value": "turned"}})
    assert w.stopped and w.now.spec["id"] == "file" and failed(w)


@pytest.mark.parametrize("body, fmt", [("json", "json"), ("utf-16", "csv")])
async def test_reason_and_gate_agree_for_formats_that_are_measured_after_reading(tmp_path, body, fmt):
    df = numbers(300, 101)
    data = df.to_json(orient="records").encode() if body == "json" else df.to_csv(index=False).encode("utf-16")
    w = make_runner(data, tmp_path)
    w.fmt = fmt
    await go(w)
    assert failed(w) == ["열"] and "101개" in w.stopped


@pytest.mark.parametrize("items, samples", [(49, 61), (60, 81), (99, 200)])
async def test_flipped_table_is_turned_when_the_person_says_so(tmp_path, items, samples):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        rng.normal(rng.integers(1, 90, items)[:, None], 1, (items, samples)).round(2),
        columns=[f"s{i}" for i in range(samples)],
    )
    df.insert(0, "item", [f"m{i}" for i in range(items)])

    class Turned(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            said = await super().__call__(rules, question, max_tokens)
            return {**said, "shape": "flipped"} if self.calls[-1] == "first" and "s3" in question else said

    w = make_runner(df, tmp_path, Turned())
    if samples > 100:  # 뒤집기 전에는 열이 넘친다. 저절로 알아본 뒤집은 표가 없으면 여기서 끝난다
        await go(w, until="meaning")
        assert w.now.spec["id"] in ("file", "meaning")
        return
    await go(w, until="meaning")
    assert not w.stopped, w.stopped
    assert w.now.get_table()[0].shape[0] == samples
    assert not w.now.state.get("doubted")  # 뒤바뀐 표라고 답했다. '실제 기록'이라고 답한 것이 아니다


async def test_good_table_passes_every_line_of_the_gate(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w, until="meaning")
    gate = next(c for c in w.records.done[0]["body"]["charts"] if c["type"] == "gate")
    assert [r["ok"] for r in gate["rows"]] == [True] * len(gate["rows"])


async def test_common_value_marked_as_not_real_becomes_blank(tmp_path):
    df = table(1200)
    df.loc[df.index % 40 == 0, "amount"] = 31.4
    w = make_runner(df, tmp_path)
    seen = await go(
        w, {"common": {"how": "no", "value": ["amount"]}, "code:amount=31.4": {"how": "no", "value": "missing"}}
    )
    assert ("odd", "common") in seen or ("blank", "code:amount=31.4") in seen
    report = build_next_stage_input(w.open_final_work())
    assert [float(v) for v in report["plan"]["missing_codes"]["amount"]] == [31.4]


async def test_value_already_asked_is_not_asked_again(tmp_path):
    df = table(1200)
    df.loc[100:260, "amount"] = 31.4
    w = make_runner(df, tmp_path)
    seen = await go(w, until="odd")
    assert ("blank", "code:amount=31.4") in seen
    assert "amount" not in [o["value"] for a in w.asks if a["id"] == "common" for o in a["options"]]


async def test_common_values_are_always_shown_even_without_a_rule(tmp_path):
    w = make_runner(table(1200, amount=lambda d: d["amount"].where(d.index % 40 != 0, 31.4)), tmp_path)
    await go(w, until="odd")
    ask = next(a for a in w.asks if a["id"] == "common")
    assert "amount" in [o["value"] for o in ask["options"]]


async def test_wrong_or_old_answers_are_refused(tmp_path):
    w = make_runner(table(), tmp_path, FakeAI(first={}))
    await w.run_until_blocked()
    good = {a["id"]: yes(a) for a in w.asks}
    for step, answers in (
        ("target", good),
        ("file", {}),
        ("file", {"row_shape": {"how": "no", "value": "없는 보기"}}),
        ("file", {"row_shape": {"how": "아무거나"}}),
    ):
        with pytest.raises(WrongAnswerError):
            await w.accept_and_run(step, answers)
    await w.accept_and_run("file", good)
    with pytest.raises(WrongAnswerError):
        await w.accept_and_run("file", good)


async def test_no_to_a_meaning_forgets_the_guess(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w, {"meaning:amount": {"how": "no"}, "meaning:age": {"how": "text", "text": "손님 나이"}})
    known = w.open_final_work().get_known_meanings()["columns"]
    assert known["amount"]["meaning"] == "" and known["age"]["meaning"] == "손님 나이"


# ---------------------------------------------------------------------------
# 고치기
# ---------------------------------------------------------------------------
async def test_going_back_keeps_old_files_and_shows_earlier_answers(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w)
    before = {p for p in Path(tmp_path).rglob("*.json")}
    await w.redo_from("target")
    assert w.now.spec["id"] == "target" and len(w.records.done) == INDEX["target"]
    assert next(a for a in w.asks if a["id"] == "target")["earlier"]["how"] == "yes"
    assert before <= set(Path(tmp_path).rglob("*.json"))
    await go(w, {"final:result": {"how": "no", "value": ["__none__"]}})
    assert (
        w.finished
        and len(apply_plan(*w.open_final_work().get_table(), build_next_stage_input(w.open_final_work())["plan"]))
        == 600
    )


async def test_screen_and_records_never_hold_personal_values(tmp_path):
    df = table()
    df["phone"] = [f"010-1234-{i:04d}" for i in range(len(df))]
    w = make_runner(df, tmp_path)
    await go(w)
    everything = "".join(p.read_text(encoding="utf-8") for p in Path(tmp_path).rglob("*.json")) + json.dumps(
        build_screen_view(w), ensure_ascii=False, default=str
    )
    assert "010-1234-" not in everything


async def test_handed_over_record_fits_the_next_stage(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w)
    report = build_next_stage_input(w.open_final_work())
    record = build_stage_record(report)
    assert record["topic"]["title"] and record["description"]["rows"] == 600
    assert len(report["walk"]) == len(STEPS)


# ---------------------------------------------------------------------------
# 질문의 자리와 사실
# ---------------------------------------------------------------------------
def test_every_question_has_a_step():
    for head, old in diagnosis_steps._QUESTION_STEP.items():
        assert find_substep_of_question({"id": head, "step_id": old}) in INDEX
        assert INDEX[find_substep_of_question({"id": head, "step_id": old, "by_target": True})] >= INDEX["target"]


def test_facts_are_the_same_for_every_table():
    df = pd.DataFrame(
        {"a": [1, None, 3, None], "b": ["x", "y", "x", "y"], "c": [None, 1, None, 1], "d": [5, None, 6, None]}
    )
    links = find_blank_links(df, list("abcd"))
    assert ["b", "y"] in links["a"]["when"] and links["a"]["same"] == ["d"]
    assert ["b", "x"] in links["c"]["when"]
    facts = profile_columns(df, {})
    assert facts[0]["blank"] == 2 and facts[1]["zeros"] is None
    assert find_common_values(facts) == []


# ---------------------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------------------
DRAWN = {"gate", "tiles", "split", "bars", "stacks", "pairs", "map", "cards", "learn", "record", "shapes"}


async def test_steps_with_numbers_are_drawn_and_the_page_knows_every_chart(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w)
    page = (Path(__file__).parents[1] / "frontend" / "diagnosis_screen.js").read_text(encoding="utf-8")
    by_step = {s["id"]: [c["type"] for c in s["charts"]] for s in build_screen_view(w)["steps"]}
    # 셀 것이 없는 단계만 그래프가 없다: 표 읽기(앞 줄), 합치기(합칠 것이 없음), 새 이름, 주제
    assert {k for k, v in by_step.items() if not v} == {"read", "join", "names", "topic"}
    for kinds in by_step.values():
        assert set(kinds) <= DRAWN
        assert all(f"  {k}: c =>" in page for k in kinds)


async def test_question_about_a_column_shows_that_column(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w, until="meaning")
    for a in w.asks:
        if a["id"].startswith("meaning:"):
            assert a["chart"]["cards"][0]["name"] == a["id"].partition(":")[2]


async def test_hidden_column_is_never_drawn(tmp_path):
    df = table()
    df["phone"] = [f"010-1234-{i:04d}" for i in range(len(df))]
    w = make_runner(df, tmp_path)
    await go(w)
    assert w.open_final_work().make_column_card("phone") is None and w.open_final_work().make_column_card("amount")


def test_column_card_counts_every_row():
    n = pd.Series([1.5, 2.5, None, 100.0] + [float(i) / 7 for i in range(60)], name="x")
    card = make_column_card(n, "x", str)
    assert card["kind"] == "hist" and sum(card["n"]) == n.notna().sum() and card["blank"] == 1
    assert card["far"][-1] and card["far_rows"] == 1
    few = make_column_card(pd.Series([3, 1, 1, 2, 3, 3]), "k", str, mark="1")
    assert [(t["name"], t["n"], t["mark"]) for t in few["top"]] == [("1", 2, True), ("2", 1, False), ("3", 3, False)]
    words = make_column_card(pd.Series(list("aaabbcdefgh")), "w", str)
    assert sum(t["n"] for t in words["top"]) + words["rest"] == 11
    assert make_column_card(pd.Series([None, None]), "e", str)["kind"] == "none"


def test_missing_charts_match_the_table():
    df = pd.DataFrame({"a": [1, None, 3, None], "b": list("xyxy")})
    facts = profile_columns(df, {})
    assert substep_charts.make_missing_bars_chart(facts)["rows"] == [{"name": "a", "v": [2, 0, 0]}]
    assert [p["n"] for p in substep_charts.make_filled_cells_chart(facts)["parts"]] == [6, 2]
    assert substep_charts.make_missing_map_chart(df)["cells"] == [[0.0], [1.0], [0.0], [1.0]]
    share = substep_charts.make_blank_share_chart(df, "a", "b", str)
    assert share["rows"] == [{"name": "y", "v": [2, 0]}, {"name": "x", "v": [0, 2]}]
    assert substep_charts.make_missing_map_chart(df[["b"]]) is None


# ---------------------------------------------------------------------------
# 쉬운 말
# ---------------------------------------------------------------------------
def test_easy_words_never_change_what_is_chosen():
    q = {
        "id": "code:floor=-1",
        "title": "옛 제목",
        "options": [{"value": v, "label": v} for v in ("missing", "real", "unknown")],
    }
    easy = say_easily(q)
    assert [o["value"] for o in easy["options"]] == ["missing", "real", "unknown"]
    assert "floor" in easy["title"] and "-1" in easy["title"] and q["title"] == "옛 제목"
    filled = say_easily({**q, "options": [*q["options"], {"value": "keep", "label": "k"}]})
    assert filled["title"] != easy["title"] and filled["options"][0]["label"].startswith("아니요")
    other = {"id": "처음 보는 질문", "title": "t", "options": []}
    assert say_easily(other) == other


@pytest.mark.parametrize(
    ("both", "one"),
    [
        ("'지급액' 은(는)", "'지급액'은"), ("'횟수' 이(가)", "'횟수'가"), ("날짜(신청일) 을(를)", "날짜(신청일)을"),
        ("값 31 은(는)", "값 31은"), ("서울 (으)로", "서울로"), ("'Days' 은(는)", "'Days' 은(는)"),
    ],
)  # fmt: skip
def test_natural_particles(both, one):
    assert fix_particles(both) == one


async def test_nothing_but_column_names_changes_in_this_stage(tmp_path):
    """1단계는 진단만 한다. 줄도 값도 빈칸도 올린 그대로 넘기고 열 이름만 바꾼다."""
    df = pd.concat([table(), table().head(30)], ignore_index=True)  # 똑같은 줄, 빈칸, 결과가 아닌 값이 모두 있다
    df["age"] = df["age"].astype(object)
    df.loc[3:40, "age"] = "None"
    w = make_runner(df, tmp_path)
    seen = await go(w)
    raw, _ = w.open_final_work().get_table()
    out = make_next_stage_table(w.open_final_work())
    assert len(out) == len(df) and out.shape == raw.shape
    assert out.isna().sum().tolist() == raw.isna().sum().tolist()
    pd.testing.assert_frame_equal(out.set_axis(raw.columns, axis=1), raw)
    assert not [q for step, q in seen if step == "late" or q.startswith(("leak:", "blank:")) or q == "future_cols"]


async def test_a_telling_column_is_passed_on_as_open_not_as_confirmed(tmp_path):
    w = make_runner(table(), tmp_path)
    await go(w)
    report = build_next_stage_input(w.open_final_work())
    assert report["plan"]["look_into"]["closed_fee"] and "closed_fee" not in report["plan"]["exclude"]
    assert report["verdict"]["level"] == "caution"
    assert all(q["answer"] is None for q in report["questions"] if q["id"].startswith("leak:"))


async def test_a_table_reached_through_another_file_is_joined_after_it(tmp_path):
    off = pd.DataFrame({"grade": ["A", "B"], "discount": [10, 5]})
    w = many(bundled(a_off=off, orders=bought(), people=BUYERS), tmp_path)
    await go(w, {"sheet": {"how": "no", "value": "orders.csv"}}, until="pii")
    df, _ = w.now.get_table()
    assert len(df) == 600 and set(df["discount"].astype(int)) == {10, 5}
    assert (df["discount"].astype(int) == df["grade"].map({"A": 10, "B": 5})).all()


@pytest.mark.parametrize("said, flagged", [("before", False), ("after", True), (None, False), ("silent", True)])
async def test_fixed_attributes_from_an_undated_file_are_not_called_telling(tmp_path, said, flagged):
    """기계의 기종처럼 먼저 정해지는 값은, 파일에 날짜가 없다는 것만으로 '결과를 알려 주는 열'이라 하지 않는다."""
    check = {"grade": {"is": said, "when": "처음 들일 때"}} if said in ("before", "after") else {}
    ai = FakeAI(late={} if said == "silent" else {"later": []}, late_check=check)  # silent: 한 번도 답을 받지 못함
    w = many(bundled(orders=bought(), people=BUYERS), tmp_path, ai)
    await go(w, {"sheet": {"how": "no", "value": "orders.csv"}, "combine:people.csv": {"how": "no", "value": "join"}})
    state = w.open_final_work().state
    assert "grade" in w.open_final_work().get_table()[0].columns
    assert ("grade" in state["look_into"]) == flagged
    assert ("grade" in (state.get("undated") or [])) == (not flagged)
    if not flagged:  # 말없이 넘기지는 않는다
        assert "날짜가 없어 언제 적었는지는 확인하지 못함" in str(build_screen_view(w))


def test_a_value_of_an_earlier_period_is_recognised():
    from pipelines.tabular_ml.diagnosis.date_and_number_patterns import is_earlier

    assert all(map(is_earlier, ["지난주평균소음_db", "prev_score", "전월 매출", "last_month_amt", "지난 30일 방문"]))
    assert not any(map(is_earlier, ["last_call_result", "전주지점", "전일제", "지난일수", "last_name"]))
    assert not is_earlier("소유권 이전 일자") and not is_earlier("공사진행률_pct")


async def test_files_can_be_linked_without_merging(tmp_path):
    w = many(bundled(orders=bought(), people=BUYERS), tmp_path)
    said = {"sheet": {"how": "no", "value": "orders.csv"}, "combine:people.csv": {"how": "no", "value": "link"}}
    await go(w, said, until="pii")
    assert w.now.state["links"]["people.csv"]["key"] == "buyer"
    assert "grade" not in w.now.get_table()[0].columns and len(w.now.get_table()[0]) == 600


async def test_not_knowing_follows_the_guess_only_when_the_match_is_clear(tmp_path):
    """'모름(AI판단으로 진행)' — 짝이 거의 다 맞으면 합치되 추정으로 적고, 그렇지 않으면 연결만 한다."""
    said = {"sheet": {"how": "no", "value": "orders.csv"}, "combine:people.csv": {"how": "unknown"}}
    w = many(bundled(orders=bought(), people=BUYERS), tmp_path / "a")
    await go(w, said, until="pii")
    assert "grade" in w.now.get_table()[0].columns and len(w.now.get_table()[0]) == 600
    assert "combine:people.csv" in w.now.state["unknowns"]
    told = [c for e in w.records.done if e["step"] == "join" for c in e["body"]["checks"] if c["name"] == "people.csv"]
    assert told and told[0]["state"] != "ok"
    w = many(bundled(orders=bought(), people=BUYERS.head(len(BUYERS) // 2)), tmp_path / "b")
    await go(w, said, until="pii")
    assert "grade" not in w.now.get_table()[0].columns and "people.csv" in w.now.state["links"]


@pytest.mark.parametrize("pick, rows", [("stack", 1000), ("a.csv", 600)])
async def test_same_shaped_files_are_stacked_only_after_asking(tmp_path, pick, rows):
    w = many(bundled(a=table(600), b=table(400, seed=3)), tmp_path)
    seen = await go(w, {"stacked": {"how": "no", "value": pick}}, until="pii")
    assert ("join", "stacked") in seen and len(w.now.get_table()[0]) == rows


@pytest.mark.parametrize("answer, rows", [({"how": "no", "value": "rewritten"}, 600), ({"how": "unknown"}, 600),
                                          ({"how": "no", "value": "stack"}, 660)])  # fmt: skip
async def test_a_file_of_corrected_rows_is_asked_about_and_never_recommended(tmp_path, answer, rows):
    a = table(600)
    col = next(c for c in a.columns if a[c].nunique() > 20 and pd.api.types.is_numeric_dtype(a[c]))
    fixed = a.sample(60, random_state=1)
    w = many(bundled(a=a, b=fixed.assign(**{col: fixed[col] + 1000})), tmp_path)
    seen = await go(w, {"stacked": answer}, until="pii")
    assert ("join", "stacked") in seen and len(w.now.get_table()[0]) == rows
    text = str(build_screen_view(w))
    assert "이미 있는 'order_no'" in text and "파일끼리 똑같은 줄은 없습니다" not in text
    assert w.now.state["relations"]["rewritten:b.csv"]["warn"]
    assert ("join", "combine:b.csv") not in seen  # 한 번 답한 것을 다시 묻지 않는다
    if rows == 600:  # 버린 것이 아니라, 바꿔 넣을 줄로 다음 단계에 넘긴다
        assert w.now.state["links"]["b.csv"]["kind"] == "rewritten"


@pytest.mark.parametrize("how, rows", [("거의 모두 다시", 1200), ("새 번호도 있음", 700), ("다시 찾아옴", 660)])
async def test_not_knowing_never_drops_new_records(tmp_path, how, rows):
    """다달이 다시 적은 명부이거나 새 줄이 섞였으면, '모름' 이라고 한 번 눌러 그 줄들이 사라지면 안 된다."""
    a = table(600)
    col = next(c for c in a.columns if a[c].nunique() > 20 and pd.api.types.is_numeric_dtype(a[c]))
    b = a.assign(**{col: a[col] + 1000})
    if how == "새 번호도 있음":
        new = a.tail(40).assign(order_no=[f"Z{i}" for i in range(40)])
        b = pd.concat([b.sample(60, random_state=1), new])
    if how == "다시 찾아옴":
        same = {f"kind{k}": [f"{k}{i * k % 7}" for i in range(600)] for k in (1, 2, 3)}
        a, b = a.assign(**same, visit=pd.date_range("2025-01-01", periods=600).astype(str)), b.assign(**same)
        b = b.sample(60, random_state=1).assign(visit=pd.date_range("2027-03-01", periods=60).astype(str))
    w = many(bundled(a=a, b=b), tmp_path)
    await go(w, {"stacked": {"how": "unknown"}}, until="pii")
    assert len(w.now.get_table()[0]) == rows and "이미 있는 'order_no'" in str(build_screen_view(w))
    if how == "새 번호도 있음":  # 고친 줄이라고 고르면 새 줄도 빠진다는 것을 고르기 전에 말한다
        assert "나머지 40줄은 새 번호" in str(build_screen_view(w))


async def test_a_present_grade_that_splits_the_result_stays_flagged(tmp_path):
    """지금의 등급처럼 결과 뒤에 바뀐 값은, AI 가 먼저 적혔다고 해도 살펴볼 열에 남긴다."""
    base = bought()
    good = base.groupby("buyer")["result"].apply(lambda x: (x == "성공").mean()).sort_values()
    people = pd.DataFrame(
        {"buyer": good.index, "now_grade": np.where(np.arange(len(good)) < len(good) // 2, "하", "상")}
    )
    base["result"] = np.where(base["buyer"].map(people.set_index("buyer")["now_grade"]) == "상", "성공", "실패")
    base.loc[base.index % 12 == 0, "result"] = "실패"
    ai = FakeAI(late={"later": []}, late_check={"now_grade": {"is": "before", "when": "가입할 때"}})
    w = many(bundled(orders=base, people=people), tmp_path, ai)
    await go(w, {"sheet": {"how": "no", "value": "orders.csv"}, "combine:people.csv": {"how": "no", "value": "join"}})
    assert "now_grade" in w.open_final_work().state["look_into"]


async def test_an_average_of_the_answer_is_remembered_after_it_is_renamed(tmp_path):
    base = bought().assign(days=np.random.default_rng(5).gamma(4, 5, 600).round(1))
    people = base.groupby("buyer", as_index=False)["days"].mean().round(2)
    ai = FakeAI(late={"later": []}, late_check={"people_days": {"is": "before", "when": "가입할 때"}})
    w = many(bundled(orders=base, people=people), tmp_path, ai)
    said = {"sheet": {"how": "no", "value": "orders.csv"}, "combine:people.csv": {"how": "no", "value": "join"}}
    await go(w, {**said, "target": {"how": "no", "value": "days"}})
    state = w.open_final_work().state
    assert state["look_when"]["people_days"] == "after" and "번호마다" in state["look_into"]["people_days"]
    assert "days" not in state["look_into"]


async def test_a_renamed_column_is_named_when_asking_to_stack(tmp_path):
    a, b = table(600), table(400, seed=3)
    col = next(c for c in a.columns if a[c].nunique() > 20)
    w = many(bundled(a=a, b=b.rename(columns={col: "새이름"})), tmp_path)
    seen = await go(w, {"stacked": {"how": "unknown"}}, until="pii")
    assert ("join", "stacked") in seen and len(w.now.get_table()[0]) == 1000
    text = str(build_screen_view(w))
    assert "새이름" in text and "이름만 다른" in text
