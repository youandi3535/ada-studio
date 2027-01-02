"""깨끗한 표에 문제를 하나씩 심고, 1단계가 그 문제를 묻거나 알리는지 본다."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import Masker, find_pii_columns, pii_kind, without_people
from agents.data_diagnosis import meaning_checks, value_and_blank_checks
from agents.data_diagnosis.column_meanings import (
    ONLY_BRIEFLY,
    _read_item,
    explain_misfit,
    make_unknown_meaning,
    match_answers_by_column,
)
from agents.data_diagnosis.data_diagnosis_agent import flatten_numbered_answers
from agents.data_diagnosis.meaning_checks import _keep_doubtful_columns
from agents.data_diagnosis.substep_tasks import build_next_stage_input
from agents.data_diagnosis.topic_choice import suggest_topics
from agents.data_diagnosis.value_and_blank_checks import _explain_blank
from pipelines.tabular_ml.diagnosis import column_checks, date_value_checks, value_shape_checks
from pipelines.tabular_ml.diagnosis.calculation_cache import cache_by_content
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns
from pipelines.tabular_ml.diagnosis.column_measurements import (
    find_blank_links,
    find_blanks_from_join,
    find_crowded_places,
    find_point_scales,
    is_count,
    is_step_scale,
)
from pipelines.tabular_ml.diagnosis.leak_checks import find_cut_rule
from pipelines.tabular_ml.diagnosis.plain_names import find_one_letter_apart, is_shortened_from
from pipelines.tabular_ml.diagnosis.row_checks import find_nameless_rows, find_worked_out
from pipelines.tabular_ml.diagnosis.similar_labels import find_similar_labels
from pipelines.tabular_ml.diagnosis.target_value_pile import find_pile_splitters, find_value_pile
from pipelines.tabular_ml.diagnosis.value_checks import Counted, count_values, find_unit_mix, find_zero_as_missing
from tests.diagnosis_fakes import MARKS, FakeAI, N, NamedAI, asked, go, make_runner, repairs, said
from tools.person_notes import PersonNotes
from tools.table_reader import read_table


# --- 숫자·날짜의 모양 -------------------------------------------------------------
def test_hours_past_a_day_are_all_counted():
    s = pd.Series(["06:00:00"] * 400 + ["1900-01-02 00:00:00"] * 300 + ["1900-01-01 06:00:00"] * 150)
    assert "450" in date_value_checks.explain_long_hours(s)
    assert not date_value_checks.explain_long_hours(pd.Series(["06:00:00", "07:30:00"] * 50))


def test_date_serial_numbers_among_dates_are_found():
    days = pd.date_range("2025-01-01", periods=100).strftime("%Y-%m-%d").tolist()
    hit, why = column_checks.find_dates_with_others(pd.Series(days + ["45923"] * 8))
    assert hit and "2025-09-23" in why
    assert not column_checks.find_dates_with_others(pd.Series(days))[0]


def test_a_stuck_gauge_is_found_but_a_common_value_is_not():
    r = np.random.default_rng(0)
    v = pd.Series(r.normal(20, 3, 800).round(2))
    assert value_shape_checks.find_stuck_run(v) is None
    v[300:360] = 21.37
    at = value_shape_checks.find_stuck_run(v)
    assert at["value"] == 21.37 and at["rows"] >= 60 and at["times"] == 1
    v[500:550] = 18.02
    assert value_shape_checks.find_stuck_run(v)["times"] == 2


async def test_one_product_with_one_price_is_not_a_stuck_gauge(tmp_path):
    kinds = np.repeat(["가", "나", "다", "라"], [300, 100, 100, 100])
    price = pd.Series(np.random.default_rng(0).normal(90, 9, N).round(2)).where(pd.Series(kinds) != "가", 55.5)
    _, w = await asked(repairs(상품=kinds, 단가=price), tmp_path)
    assert not any("만 이어집니다" in text for _, _, text in said(w))


def test_a_unit_jump_is_found_in_a_skewed_column():
    v = pd.Series(np.random.default_rng(1).lognormal(3, 0.6, 900))
    assert not value_shape_checks.find_unit_shift(v)[0]
    v[500:] *= 10
    assert value_shape_checks.find_unit_shift(v)[0]


def test_swapped_cells_are_told_only_when_the_two_columns_differ():
    r = np.random.default_rng(0)
    tall, heavy = r.normal(168, 7, 500), r.normal(64, 9, 500)
    df = pd.DataFrame({"키": tall, "몸무게": heavy})
    df.loc[:19, ["키", "몸무게"]] = np.c_[heavy[:20], tall[:20]]
    assert set(value_shape_checks.find_swapped_pairs(df, ["키", "몸무게"])) == {"키", "몸무게"}
    rain = r.exponential(4, 500) * (r.random(500) < 0.6)  # 온 비와 예보한 비는 원래 비슷하고 가끔 크게 어긋난다
    told = pd.DataFrame({"비": rain, "예보": rain * r.lognormal(0, 1, 500)})
    assert value_shape_checks.find_swapped_pairs(told, ["비", "예보"]) == {}


# --- 줄 -----------------------------------------------------------------------
def test_a_total_row_without_a_name_is_found():
    df = repairs().drop(columns="고장여부")
    assert find_nameless_rows(df) == []
    df.loc[N] = [None, df["사용시간"].mean(), None, df["수리비"].mean()]
    assert find_nameless_rows(df) == [N]


@pytest.mark.parametrize("row", ["단위,(시간),(종),(여부),(원)", "(번호),(시간),(종),(여부),(원)"])
def test_a_unit_row_under_the_names_is_not_a_record(row):
    lines = repairs().to_csv(index=False).splitlines()
    df, info = read_table("\n".join([lines[0], row, *lines[1:]]).encode(), "csv")
    assert len(df) == N and df["사용시간"].dtype.kind == "f" and "(시간)" in info["unit_row"]


@pytest.mark.parametrize(
    "first",
    [
        '강남,"(1,200)","(350)",900',
        '강남,"(1,200)","(350)","(40)"',
        "강남,(5),(12),(7)",
        "강남,(2024),(1999),(2001)",
        '강남,"(₩1,200)","(₩300)","(₩20)"',
        "강남,(3.5%),(2.1%),(4%)",
        "강남,△1200,△300,△20",
        "강남,(없음),(없음),(없음)",
        "강남,[미측정],[미측정],[미측정]",
        "강남,(신규),(보류),(신규)",
        "강남,-,-,-",
        "강남,미측정,오류,결측",
    ],
)
def test_the_first_record_is_never_lost(first):
    more = [f"지점{i},{i * 7},{i * 3},{i * 11}" for i in range(1, 60)]
    df, info = read_table("\n".join(["지점,손익,환입,매출", first, *more]).encode(), "csv")
    assert list(df.columns) == ["지점", "손익", "환입", "매출"]
    assert len(df) == 60 and df["지점"].iloc[0] == "강남" and "unit_row" not in info


async def test_two_full_lines_of_words_are_asked_which_one_names_the_columns(tmp_path):
    more = [f"지점{i},{i * 7},{i * 3},{i * 11}" for i in range(1, 200)]
    text = "\n".join(["지점,손익,환입,매출", "강남,가게,대기중,보류", *more]).encode()
    w = make_runner(text, tmp_path, NamedAI())
    await w.run_until_blocked()
    asked_now = {a["id"]: a for a in w.asks}
    assert "header_two" in asked_now and "강남" in asked_now["header_two"]["why"]
    await w.accept_and_run(w.now.spec["id"], {"header_two": {"how": "no", "value": "wrong"}})
    assert "다시 올려" in w.stopped


def test_column_numbers_under_the_names_are_not_a_record():
    more = [f"지점{i},{i * 7},{i * 3},{i * 11}" for i in range(1, 60)]
    df, _ = read_table("\n".join(["지점,손익,환입,매출", "(1),(2),(3),(4)", *more]).encode(), "csv")
    assert list(df.columns) == ["지점", "손익", "환입", "매출"] and len(df) == 59


def test_answers_that_look_like_units_stay_records():
    r = np.random.default_rng(0)
    df = pd.DataFrame(
        {"포장": r.choice(["개", "회"], 80), "방식": r.choice(["명", "건"], 80), "값": r.normal(5, 1, 80)}
    )
    out, info = read_table(df.to_csv(index=False).encode(), "csv")
    assert len(out) == 80 and "unit_row" not in info


def test_a_record_that_only_lost_its_name_is_not_called_a_total():
    df = repairs().drop(columns="고장여부")
    df.loc[N] = [None, 71.5, None, 8999]
    assert find_nameless_rows(df) == []


async def test_a_turned_table_is_asked_in_the_first_step(tmp_path):
    r = np.random.default_rng(0)
    level = 10 ** r.uniform(-1, 4, 60)
    lines = pd.DataFrame({f"시료_{i:02d}": (level * r.normal(1, 0.1, 60)).round(2) for i in range(1, 25)})
    lines.insert(0, "시험항목", [f"항목{chr(0xAC00 + i * 40)}" for i in range(60)])
    lines.insert(1, "단위", r.choice(["%", "cP", "pH"], 60))
    w = make_runner(lines, tmp_path, NamedAI())
    await w.run_until_blocked()
    for _ in range(3):
        if w.stopped or "row_shape" in {a["id"] for a in w.asks}:
            break
        await w.accept_and_run(w.now.spec["id"], {a["id"]: {"how": "unknown"} for a in w.asks})
    assert w.now.spec["id"] == "file"
    ask = next(a for a in w.asks if a["id"] == "row_shape")
    # 계산만 그렇게 보고 AI 는 기록이라고 했다 — 묻되 어느 쪽도 권하지 않는다
    assert ask["suggest"] is None and "flipped" in {o["value"] for o in ask["options"]}


# --- 이름 ----------------------------------------------------------------------
def test_similar_names_are_paired():
    s = pd.Series(["서울"] * 90 + ["서울시"] * 40 + ["서울특별시"] * 30 + ["부산"] * 70)
    assert {(x["a"], x["b"]) for x in find_similar_labels(s)} == {("서울", "서울시"), ("서울", "서울특별시")}
    typo = find_similar_labels(pd.Series(["트랙터"] * 200 + ["트렉터"] * 2 + ["이앙기"] * 150))
    assert [(x["a"], x["b"]) for x in typo] == [("트랙터", "트렉터")]


@pytest.mark.parametrize(
    "kinds",
    [
        ["남자", "여자"],
        ["1호기", "2호기"],
        ["man", "manager"],
        ["상", "중", "하"],
        ["A형", "B형", "AB형"],
        ["내과", "외과"],
        ["모델 X", "모델 Y"],
    ],
)
def test_different_names_are_not_paired(kinds):
    assert find_similar_labels(pd.Series([k for i, k in enumerate(kinds) for _ in range(3 + 97 * (i == 0))])) == []


async def test_similar_names_are_asked_and_handed_over(tmp_path):
    df = repairs()
    df.loc[df.index % 40 == 0, "기종"] = "트랙터(대)"
    seen, w = await asked(df, tmp_path, special={"same_labels": {"how": "no", "value": ["0"]}})
    assert "트랙터(대)" in str(seen["same_labels"]["options"])
    assert build_next_stage_input(w.open_final_work())["plan"]["same_labels"] == [
        {"column": "기종", "names": ["트랙터", "트랙터(대)"]}
    ]


async def test_similar_names_are_never_guessed_to_be_the_same(tmp_path):
    df = repairs(동의=np.where(np.arange(N) % 3 == 0, "동의안함", "동의"))
    seen, w = await asked(df, tmp_path)
    assert seen["same_labels"]["suggest"] is None and seen["same_labels"]["guess"] == ""
    assert build_next_stage_input(w.open_final_work())["plan"]["same_labels"] == []


async def test_names_too_many_to_compare_are_not_called_fine(tmp_path):
    df = repairs(업체=[f"{chr(0xAC00 + i % 350 * 20)}상사" for i in range(N)])
    _, w = await asked(df, tmp_path)
    assert any("견주지 않음" in text and state == "unseen" for _, state, text in said(w))


async def test_unknown_about_similar_names_reaches_the_verdict(tmp_path):
    df = repairs()
    df.loc[df.index % 40 == 0, "기종"] = "트랙터(대)"
    _, w = await asked(df, tmp_path, special={"same_labels": {"how": "unknown"}})
    assert any(step == "verdict" and "비슷한 이름" in text for step, _, text in said(w))


# --- 쉼표 -----------------------------------------------------------------------
@pytest.mark.parametrize(("answer", "kind"), [("point", "f"), ("list", "O")])
async def test_a_comma_between_digits_is_asked(tmp_path, answer, kind):
    r = np.random.default_rng(0)
    df = repairs(농도=[f"{x:.2f}".replace(".", ",") for x in r.normal(5, 1, N)])
    seen, w = await asked(df, tmp_path, special={"decimal:농도": {"how": "no", "value": answer}})
    assert "decimal:농도" in seen
    assert ("농도" in build_next_stage_input(w.open_final_work())["plan"]["comma_decimals"]) == (kind == "f")


# --- 맞힐 값이 한 값에 몰림 -----------------------------------------------------------
def test_a_piled_result_and_the_column_that_explains_it():
    df = repairs()
    at = find_value_pile(df["수리비"])
    assert at and at["raw"] == 0
    assert [x["column"] for x in find_pile_splitters(df, "수리비", 0, ["사용시간", "기종", "고장여부"])] == ["고장여부"]
    assert find_value_pile(df["사용시간"]) is None
    r = np.random.default_rng(0)
    hours = pd.Series(np.where(r.random(N) < 0.6, 8, r.normal(8, 2, N).round(1)))
    assert find_value_pile(hours) is None  # 가운데 값에 몰린 것은 두 물음이 섞인 것이 아니다
    accidents = pd.Series(np.where(r.random(N) < 0.9, 0, r.integers(1, 7, N)))
    assert find_value_pile(accidents)["raw"] == 0


@pytest.mark.parametrize("value", ["whether", "some", "all"])
async def test_a_piled_result_is_asked_about(tmp_path, value):
    df = repairs().drop(columns="고장여부")
    seen, w = await asked(df, tmp_path, "수리비", {"pile:수리비": {"how": "no", "value": value}})
    assert "pile:수리비" in seen and w.finished
    plan = build_next_stage_input(w.open_final_work())["plan"]
    assert plan["target"] == "수리비" and plan["target_aim"]["aim"] == value
    report = build_next_stage_input(w.open_final_work())
    assert report["target"]["type"] == ("classification" if value == "whether" else "regression")
    if value != "all":  # 목적도 고른 답을 따른다
        assert "0" in w.open_final_work().state["goal"]


async def test_a_piled_result_can_give_way_to_the_column_that_decides_it(tmp_path):
    seen, w = await asked(repairs(), tmp_path, "수리비")
    assert seen["pile:수리비"]["suggest"] == "column:고장여부"
    assert build_next_stage_input(w.open_final_work())["plan"]["target"] == "고장여부"
    assert "고장여부" in w.open_final_work().state["goal"] and "수리비" not in w.open_final_work().state["goal"]


async def test_not_knowing_what_to_do_with_a_pile_is_told_in_the_verdict(tmp_path):
    _, w = await asked(repairs(), tmp_path, "수리비", {"pile:수리비": {"how": "unknown"}})
    assert build_next_stage_input(w.open_final_work())["plan"]["target"] == "수리비"
    assert any(step == "verdict" and "어떻게 볼지" in text for step, _, text in said(w))


async def test_a_value_told_to_be_blank_is_not_asked_as_a_pile(tmp_path):
    r = np.random.default_rng(0)
    df = repairs(점수=np.where(r.random(N) < 0.6, -1, r.normal(50, 9, N).round(1)))
    seen, w = await asked(df, tmp_path, "점수", {"code:점수=-1": {"how": "no", "value": "missing"}})
    assert "code:점수=-1" in seen and "pile:점수" not in seen
    assert w.finished and build_next_stage_input(w.open_final_work())["target"]["type"] == "regression"


# --- 한 번만 계산 -------------------------------------------------------------------
def test_the_same_content_is_calculated_once_and_any_change_again():
    calls = []

    @cache_by_content
    def total(s):
        calls.append(1)
        return [float(s.sum())]

    a = pd.Series([1.0, 2.0, 3.0])
    total(a).append(99.0)
    assert total(a.copy()) == [6.0] and len(calls) == 1
    assert total(pd.Series([1.0, 2.0, 4.0])) == [7.0] and len(calls) == 2
    total(a.set_axis([5, 6, 7]))
    assert len(calls) == 3


def test_mixed_content_is_never_confused():
    kinds = cache_by_content(lambda s: [type(v).__name__ for v in s])
    assert kinds(pd.Series(["1", "2"], dtype=object)) == ["str", "str"]
    assert kinds(pd.Series([1, "2"], dtype=object)) == ["int", "str"]


def test_a_blank_cell_is_not_called_a_person():
    masker = Masker({"이름": "이름"})
    assert masker.value("이름", "") == ""


def test_answers_nested_by_a_late_bracket_are_not_lost():
    nested = {"1": {"is": "sure", "2": {"is": "doubt", "3": {"is": "sure"}}}}
    assert flatten_numbered_answers(nested) == {"1": {"is": "sure"}, "2": {"is": "doubt"}, "3": {"is": "sure"}}
    assert flatten_numbered_answers({"질문 9": {"answer": 1, "질문 10": {"answer": 2}}}) == {
        "질문 9": {"answer": 1},
        "질문 10": {"answer": 2},
    }
    for fine in ({"1": {"1": "경증", "2": "중증"}}, {"1": {"is": "sure"}, "2": {"is": "doubt"}}, {"goal": "예측"}, {}):
        assert flatten_numbered_answers(fine) == fine


async def test_a_column_only_read_briefly_is_checked_again_instead_of_asked():
    class Step:
        class runner:  # noqa: N801
            agent = None

        def get_masker(self):
            return Masker({})

        async def run_once(self, key, make, empty=None):
            return {"1": 5, "2": 3}

    guess = {"meaning": "사용 시간", "unit": "", "state": "guess", "basis": "guess", "ask": True, "open": True}
    known = {
        "about": {"what": "대여 기록"},
        "columns": {
            "use_hr": {**guess, "why": ONLY_BRIEFLY},
            "mdl_nm": {**guess, "why": ONLY_BRIEFLY},
            "eng_hr": {**guess, "why": "짐작한 뜻과 실제 값의 모양이 다릅니다."},
        },
    }
    columns = [{"name": c, "kind": "number", "n_unique": 90} for c in known["columns"]]
    report = {"columns": columns, "findings": []}
    out = (await _keep_doubtful_columns(Step(), known, report))["columns"]
    assert {c: k["ask"] for c, k in out.items()} == {"use_hr": False, "mdl_nm": True, "eng_hr": True}


def test_personal_words_are_hidden_when_two_header_rows_are_shown():
    people = ["김서준", "이하은", "박도윤", "최지우", "정예준", "강서연"]
    rows = [
        ["문항", *[f"010-1234-{i:04d}" for i in range(6)]],
        ["이름", *people],
        *[[f"q{i}", *"123451"] for i in range(40)],
    ]
    _, info = read_table("\n".join(",".join(r) for r in rows).encode(), "csv")
    shown = info["header_two"]
    assert "이름" in shown and not any(p in shown for p in people) and "1234" not in shown


def test_a_value_only_some_machines_show_is_told_with_the_machines():
    r = np.random.default_rng(5)
    machine = r.integers(1, 31, 3000)
    heat = r.normal(40, 9, 3000).round(1)
    stuck = np.isin(machine, [7, 21]) & (np.arange(3000) > 1200)
    df = pd.DataFrame({"machine": [f"W{m:02d}" for m in machine], "heat": np.where(stuck, 31.4, heat)})
    found = find_crowded_places(df, "heat", 31.4, ["machine"])
    assert found["column"] == "machine" and sorted(found["at"]) == ["W07", "W21"] and found["stuck"]
    flat = np.isin(machine, [7, 21]) & (r.random(3000) < 0.6)  # 두 곳에서만 쓰는 정액 요금은 드문드문 섞인다
    assert not find_crowded_places(df.assign(heat=np.where(flat, 31.4, heat)), "heat", 31.4, ["machine"])["stuck"]
    price = df.assign(heat=machine * 100.0)  # 상품마다 정해진 값은 몰린 것이 아니다
    assert find_crowded_places(price, "heat", 700.0, ["machine"]) is None
    assert (
        find_crowded_places(df.assign(heat=np.where(r.random(3000) < 0.1, 31.4, heat)), "heat", 31.4, ["machine"])
        is None
    )


def test_postal_codes_that_lost_their_first_zero_are_told():
    r = np.random.default_rng(1)
    codes = pd.Series(np.where(r.random(500) < 0.2, r.integers(1000, 9999, 500), r.integers(10000, 63000, 500)))
    assert value_shape_checks.find_lost_zeros(codes, "우편번호")[0]
    assert not value_shape_checks.find_lost_zeros(codes, "매출액")[0]
    assert not value_shape_checks.find_lost_zeros(pd.Series(range(1, 12001)), "접수번호")[0]


async def test_a_confirmed_zero_is_not_called_missing_again(tmp_path):
    r = np.random.default_rng(2)
    paid = np.where(r.random(N) < 0.4, 0, r.integers(200, 900, N) * 1000).astype(float)
    judged = np.where(paid == 0, "탈락", "승인")
    waiting = np.arange(N) % 20 == 0
    df = repairs(지급액=np.where(waiting, np.nan, paid), 심사=np.where(waiting, "심사중", judged))
    seen, w = await asked(df, tmp_path, special={"code:지급액=0": {"how": "no", "value": "real"}})
    assert "탈락 인 줄이 거의 그대로 0" in seen["code:지급액=0"]["why"]
    assert seen["code:지급액=0"]["suggest"] == "real"  # 빈칸이 따로 있다 — 0 은 적은 값이다
    missing = [t for _, _, t in said(w) if t.startswith("숫자로 적은 결측")]
    assert missing and "지급액" not in missing[0]
    assert any(t.startswith("결측처럼 보였지만 실제 값") and "지급액=0" in t for _, _, t in said(w))


def test_a_number_that_names_a_kind_is_not_called_ordered():
    from pipelines.tabular_ml.diagnosis.target_meaning import note_target_shape

    class Report:
        findings: list = []

        def add_finding(self, _step, code, _level, text, _why="", columns=()):
            self.findings.append({"code": code, "text": text, "columns": list(columns)})

    report = Report()
    note_target_shape(report, pd.Series([1, 2, 3, 4, 5] * 60), "stop_cd", "classification")
    assert not any("순서가 있는 종류" in f["text"] for f in report.findings)


def _table(*rows, first="지점{i}"):
    lines = [*rows, *(f"{first.format(i=i)},{i * 7 + 3},{i * 3 + 1}" for i in range(60))]
    return read_table("\n".join(lines).encode(), "csv")


@pytest.mark.parametrize(
    "low", ["site,error_cnt,visit", "site,error,visit", "점포,초과건수,20세미만", "점포,오류,방문"]
)
def test_a_name_that_holds_a_status_word_is_still_a_name(low):
    df, info = _table("지점명,오류건수,방문수", low)
    assert list(df.columns) == low.split(",") and len(df) == 60 and info["header_two"]


@pytest.mark.parametrize("low", ["본점,미측정,(없음)", "본점,[오류],12", "본점,측정불가,미검출"])
def test_a_first_record_without_numbers_is_kept(low):
    df, _ = _table("지점명,무게,방문수", low)
    assert list(df.columns) == ["지점명", "무게", "방문수"] and len(df) == 61


def test_a_person_in_the_first_record_never_becomes_a_column_name():
    people = ["김서준", "이하은", "박도윤", "최지우", "정예준", "강서연", "조민준", "윤지호", "장수빈", "임하준"]
    rows = [
        "직원,직급,실적",
        "홍길동,과장,보류",
        *(f"{people[i % 10]},{['대리', '사원'][i % 2]},{i * 3}" for i in range(60)),
    ]
    df, info = read_table("\n".join(rows).encode(), "csv")
    assert "홍길동" not in " ".join(map(str, df.columns)) + str(info) and df.columns[0] == "직원"
    rows = ["직원,직급,실적", "신청인,등급,점수", *rows[2:]]
    assert read_table("\n".join(rows).encode(), "csv")[0].columns[0] == "신청인"


def test_a_meaning_read_briefly_is_still_held_against_the_values():
    def read(meaning, **fact):
        facts = {"x_nm": {"name": "x_nm", "kind": "number", "n_unique": 300, **fact}}
        return _read_item({"meaning": meaning}, ["x_nm"], facts, set(), PersonNotes("", "", 0))["x_nm"]

    many = {"stats": {"min": 1, "median": 5000, "max": 9000}}
    assert read("사람 이름", **many)["why"] not in ("", ONLY_BRIEFLY)
    assert read("이용 비율 (0~1)", **many)["why"] not in ("", ONLY_BRIEFLY)
    assert read("운반 거리", **many)["why"] == ONLY_BRIEFLY


def test_answers_side_by_side_inside_the_first_are_all_kept():
    assert flatten_numbered_answers({"1": {"is": "a", "2": {"is": "b"}, "3": {"is": "c"}}}) == {
        "1": {"is": "a"},
        "2": {"is": "b"},
        "3": {"is": "c"},
    }


async def test_a_cost_that_is_mostly_zero_is_shown_but_not_asked(tmp_path):
    seen, w = await asked(repairs(), tmp_path)
    assert "common" not in seen
    assert any(t.startswith("0 이 유난히 많은 열") and "수리비" in t for _, _, t in said(w))


async def test_a_zero_that_may_not_be_natural_is_asked(tmp_path):
    class Unsure(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            if MARKS["zero"] in question.split("[자료 끝]")[-1]:
                return {"1": {"is": "not"}}
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(repairs(), tmp_path, Unsure(target="고장여부"))
    await w.run_until_blocked()
    while w.asks and "common" not in {a["id"] for a in w.asks}:
        await w.accept_and_run(
            w.now.spec["id"], {a["id"]: {"how": "yes" if a["suggest"] is not None else "unknown"} for a in w.asks}
        )
    ask = next(a for a in w.asks if a["id"] == "common")
    assert "수리비" in {o["value"] for o in ask["options"]} and ask["suggest"] is None


def test_two_rows_of_status_words_are_asked_about():
    body = "\n".join(f"L{i},{i % 7}일,{i * 3},{i * 7 % 50}" for i in range(60))
    _, info = read_table(f"라인,일자,A공정,B공정\nline,ymd,fail,error\n{body}".encode(), "csv")
    assert info.get("header_up") or info.get("header_two")


# ---------------------------------------------------------------------------
# 봉인 표 N06~N08 에서 놓친 것 — 표가 아니라 모양으로 찾는다
# ---------------------------------------------------------------------------
def rates(pairs, name="사망률"):
    df = pd.DataFrame(pairs, columns=["나이", "성별"])
    return df.assign(**{name: (np.linspace(0.001, 0.4, len(df)) * 1.0).round(5)})


async def test_one_rate_for_every_combination_is_asked_in_the_first_step(tmp_path):
    w = make_runner(rates([(a, s) for a in range(100) for s in "MF"]), tmp_path)
    await w.run_until_blocked()
    ask = next(a for a in w.asks if a["id"] == "row_shape")
    assert w.now.spec["id"] == "file" and "사망률" in ask["why"] and "나이" in ask["why"]


def test_two_visits_per_patient_are_not_a_table_of_rates():
    rng = np.random.default_rng(0)
    df = pd.DataFrame([(f"P{i:03d}", v) for i in range(100) for v in ("전", "후")], columns=["환자", "시점"])
    assert find_worked_out(df.assign(혈압=rng.normal(120, 9, 200).round(1))) is None
    daily = pd.DataFrame([(f"2026-01-{d:02d}", t) for d in range(1, 29) for t in "ABC"], columns=["날짜", "수조"])
    assert find_worked_out(daily.assign(평균체중=rng.normal(50, 9, 84).round(1))) is None


def test_a_zero_apart_from_the_rating_scale_is_suspected():
    def zero(times):
        values = np.arange(len(times), dtype=float)
        return find_zero_as_missing(Counted(values, np.array(times)), "quality")

    assert zero([374, 32, 31, 101, 67, 54]) == "maybe"
    assert zero([374, 150, 80, 41, 17, 4]) is None  # 횟수처럼 줄어드는 값


def test_columns_cut_from_a_numeric_target_are_found():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.gamma(2, 2, 500).round(1))
    verdict = pd.Series(np.where(y > 10, "부적합", "적합"))
    assert "부적합" in find_cut_rule(verdict, y)
    when = pd.Series(pd.NaT, index=y.index).mask(y > 10, pd.Timestamp("2026-03-01"))
    assert "빈 값" in find_cut_rule(when, y)
    assert find_cut_rule(pd.Series(rng.choice(["적합", "부적합"], 500, p=[0.95, 0.05])), y) is None


def test_columns_told_apart_by_one_letter():
    assert set(find_one_letter_apart(["costC", "costS", "costH", "income"])) == {"costC", "costS", "costH"}
    assert not find_one_letter_apart(
        ["accX", "accY", "accZ", "temp_c", "temp_f", "DO_mgL", "Cl_mgL", "order_no", "order_dt"]
    )


async def test_the_letter_is_asked_after_the_subject(tmp_path):
    rng = np.random.default_rng(0)
    cost = {f"cost{x}": rng.gamma(3, 20, N).round(2) for x in "CSH"}
    df = pd.DataFrame({"trips": rng.poisson(2, N), "income": rng.integers(1, 9, N), **cost})
    seen = await go(make_runner(df, tmp_path, NamedAI("trips")), until="target")
    names = [q for _, q in seen]
    assert {"meaning:costC", "meaning:costS", "meaning:costH"} <= set(names)
    assert names.index("about_data") < names.index("meaning:costC")


@pytest.mark.parametrize(
    ("first", "names"),
    [
        (
            "Ivan Petrov",
            [f"{a} {b}" for a in ("Liam", "Noah", "Emma", "Olga") for b in ("Stone", "Reed", "Cole", "Nash")],
        ),
        ("허솔", [a + b + c for a in "김이박최" for b in "하민서지" for c in "늘준연"]),
        ("허솔 과장", [f"{a}{b}{c} 과장" for a in "김이박최" for b in "하민서지" for c in "늘준연"]),
    ],
)
def test_a_first_record_read_as_header_does_not_show_a_name(first, names):
    rows = "\n".join(f"{p},{i % 2}팀,{i * 3},{i * 7 % 50}" for i, p in enumerate(names))
    df, _ = read_table(f"성명,부서,건수,점수\n{first},영업,보류,대기\n{rows}".encode(), "csv")
    assert first not in df.columns and find_pii_columns(df)


@pytest.mark.parametrize(
    ("value", "line_up", "stuck"), [(81.26, False, True), (80.0, False, False), (81.26, True, False)]
)
def test_only_a_machine_that_stopped_is_suggested_as_wrong(value, line_up, stuck):
    df = pd.DataFrame(
        {"기계": [f"M{i % 20}" for i in range(2000)], "온도": np.random.default_rng(0).normal(80, 9, 2000).round(2)}
    )
    df.loc[df.index[df["기계"] == "M3"][-60:], "온도"] = value
    df = df.sort_values(["기계", "온도"]).reset_index(drop=True) if line_up else df
    assert find_crowded_places(df, "온도", value, ["기계"])["stuck"] is stuck


def test_answers_are_matched_by_the_echoed_name_not_by_a_shifted_number():
    batch = [["barrel_1", "barrel_2", "barrel_3"], ["screw_rpm"], ["roll_c"]]
    split = {
        "set": None,
        "1": {"col": "barrel_1", "meaning": "통 온도"},
        "2": {"col": "barrel_2", "meaning": "통 2번 온도"},
        "3": {"col": "barrel_3", "meaning": "통 3번 온도"},
        "4": {"col": "screw_rpm", "meaning": "나사 회전수"},
        "5": {"col": "roll_c", "meaning": "롤 온도"},
    }
    got = match_answers_by_column(split, batch)
    assert [got[n]["meaning"] for n in "123"] == ["통 온도", "나사 회전수", "롤 온도"] and got["set"] is None
    # 잘려서 뒤쪽 답이 없으면 밀린 답을 쓰지 않고 다시 묻게 비워 둔다
    cut = match_answers_by_column({k: split[k] for k in "123"}, batch)
    assert "2" not in cut and "3" not in cut
    plain = match_answers_by_column({"1": {"meaning": "가"}, "2 screw_rpm": "나", "3": None}, batch)
    assert plain == {"1": {"meaning": "가"}, "2": "나", "3": None}
    same = match_answers_by_column(
        {"1": {"col": "a_b", "meaning": "가"}, "2": {"col": "ab", "meaning": "나"}}, [["a_b"], ["ab"]]
    )
    assert [same[n]["meaning"] for n in "12"] == ["가", "나"]


@pytest.mark.parametrize(("doubtful", "asked"), [(1, False), (4, True)])
async def test_the_subject_is_asked_first_only_when_many_columns_are_doubtful(tmp_path, doubtful, asked):
    class Graded(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            if MARKS["doubt"] in question:
                return {str(i): 3 if i <= doubtful else 5 for i in range(1, 30)}
            return await super().__call__(rules, question, max_tokens)

    rng = np.random.default_rng(1)
    words = ("widget_len", "gizmo_len", "sprocket_len", "flange_len", "cog_len", "bolt_len", "nut_len", "washer_len")
    df = pd.DataFrame({w: rng.normal(50, 9, N).round(1) for w in words}).assign(result=rng.choice(["a", "b"], N))
    seen = [q for _, q in await go(make_runner(df, tmp_path, Graded("result")), until="target")]
    assert ("about_data" in seen) is asked
    assert sum(q.startswith("meaning:") for q in seen) >= doubtful


def test_product_names_under_two_headers_stay_as_they_are():
    names = [
        f"{a} {b}" for a in ("Golden", "Silver", "Ocean", "Forest") for b in ("Lamp", "Chair", "Table", "Shelf")
    ] * 3
    rows = "\n".join(f"{x},{i % 2}팀,{i * 3},{i * 7 % 50}" for i, x in enumerate(names))
    df, _ = read_table(f"제품,부서,건수,점수\nProduct Name,Team,Count,Score\n{rows}".encode(), "csv")
    assert "Product Name" in df.columns and not find_pii_columns(df)


def test_children_who_are_not_there_are_real_zeros():
    times = np.array([420, 150, 260, 50, 20])
    assert find_zero_as_missing(Counted(np.arange(5.0), times), "자녀수") is None
    assert find_zero_as_missing(Counted(np.arange(5.0), times), "만족도점수") == "maybe"


def test_a_verdict_written_as_zero_and_one_is_found():
    y = pd.Series(np.random.default_rng(0).gamma(2, 2, 900).round(1))
    assert find_cut_rule((y > 9).astype(int), y)
    assert find_cut_rule((y > 9).astype(int) + 1, y)
    assert find_cut_rule(pd.Series(np.random.default_rng(1).integers(0, 2, 900)), y) is None


async def test_the_answer_against_the_evidence_is_not_suggested(tmp_path):
    w = make_runner(rates([(a, s) for a in range(100) for s in "MF"]), tmp_path)
    await w.run_until_blocked()
    ask = next(a for a in w.asks if a["id"] == "row_shape")
    assert ask["suggest"] is None and not ask["guess"]


def test_a_shortened_name_does_not_move_an_answer():
    batch = [["temp"], ["temp_out"]]
    got = match_answers_by_column(
        {"1": {"col": "temperature", "meaning": "가"}, "2": {"col": "temp", "meaning": "나"}}, batch
    )
    assert [got[n]["meaning"] for n in "12"] == ["가", "나"]
    assert match_answers_by_column({"1월": {"meaning": "가"}}, [["1월"]]) == {"1": {"meaning": "가"}}


def test_a_flat_price_is_not_called_wrong():
    df = pd.DataFrame({"지점": [f"B{i % 20}" for i in range(2000)]})
    df["요금"] = np.random.default_rng(0).normal(80, 9, 2000).round(2)
    df.loc[df.index[df["지점"] == "B3"][-60:], "요금"] = 29.99
    assert not find_crowded_places(df, "요금", 29.99, ["지점"])["stuck"]


def test_an_answer_without_a_name_does_not_break_the_shifted_ones():
    said = {"1": {"m": "통1"}, "2": {"col": "b_2", "m": "통2"}, "3": {"col": "b_3", "m": "통3"}}
    said |= {"4": {"col": "rpm", "m": "회전"}, "5": {"col": "roll", "m": "롤"}}
    for first in ({"m": "통1"}, {"col": "b", "m": "통1"}, {"col": "b_1~b_3", "m": "통1"}):
        got = match_answers_by_column({**said, "1": first}, [["b_1", "b_2", "b_3"], ["rpm"], ["roll"]])
        assert got["1"]["m"].startswith("통") and [got[n]["m"] for n in "23"] == ["회전", "롤"]


FULL_NAMES = [f"{a} {b}" for a in ("Liam", "Noah", "Emma", "Olga", "Hugo") for b in ("Stone", "Reed", "Marsh", "Cole")]


FIRST_NAMES = [n.split()[0] for n in FULL_NAMES]


FUNDS = ["Alpha Growth", "Beta Income", "Gamma Value", "Delta Bond"] * 9


@pytest.mark.parametrize(
    ("up", "low", "values", "title"),
    [
        *((up, "Ivan Petrov", FULL_NAMES, up) for up in ("작업자", "작업자명", "책임자명", "반장", "신고인", "의뢰인")),
        *((up, "Ivan Petrov", FULL_NAMES, up) for up in ("operator_name", "worker_nm", "Signed by", "조장")),
        ("operator", "Mary-Jane O'Neil", FULL_NAMES, "operator"),
        ("검사자", "ivan petrov", [n.lower() for n in FULL_NAMES], "검사자"),
        ("성명", "Ivan", FIRST_NAMES, "성명"),
        ("담당자", "Ivan", ["Liam", "Olga", "Emma"] * 9, "담당자"),
        ("성명", "과장 윤가온", ["윤가온", "한서준", "조민재", "이하은", "박도윤"] * 5, "성명"),
        ("직원", "사번", [f"A{i:03}" for i in range(60)], "사번"),
        ("고객", "Segment", ["Gold", "Silver", "Basic"] * 20, "Segment"),
        ("고객", "Home City", ["New York", "Los Angeles", "San Diego"] * 20, "Home City"),
        ("직원", "Job Title", ["Team Leader", "Sales Manager", "Store Clerk"] * 20, "Job Title"),
        ("상자", "Brand Line", FUNDS, "Brand Line"),
        ("제품", "Product Name", ["Golden Lamp", "Silver Chair", "Ocean Table"] * 9, "Product Name"),
        ("투자", "Fund Name", FUNDS, "투자"),  # 이름일 수도 있는 말이면 윗줄의 제목을 쓴다. 뜻은 그대로다
    ],
)
def test_a_name_in_the_second_header_row_gives_way_to_the_title_above(up, low, values, title):
    rows = "\n".join(f"{v},{i * 3},{i * 7 % 50},{'유지' if i % 3 else '해지'}" for i, v in enumerate(values))
    df, info = read_table(f"{up},건수,점수,상태\n{low},보류,대기,중지\n{rows}".encode(), "csv")
    assert df.columns[0] == title and (title == low or low not in str(info))


def test_two_first_records_do_not_leak_a_name_either():
    got = without_people(["Ivan Petrov", "Emma Reed"], ["Liam Stone", "작업자"], [FULL_NAMES] * 2, lambda w: False)
    assert got == ["이름을 가린 열", "작업자"]
    assert without_people(["Ivan", "Olga"], ["작업자"] * 2, [FIRST_NAMES] * 2, lambda w: False) == [
        "작업자",
        "작업자 2",
    ]


def test_a_worker_column_with_latin_names_is_personal_but_an_investment_is_not():
    df = pd.DataFrame({"작업자": FULL_NAMES[:20], "투자": (FUNDS * 2)[:20]})
    assert find_pii_columns(df) == {"작업자": "이름"}


@pytest.mark.parametrize("name", ["price_usd", "fee_monthly", "요금_1월", "난방비_1월", "월요금"])
def test_a_price_with_more_words_is_still_a_price(name):
    df = pd.DataFrame({"지점": [f"B{i % 20}" for i in range(2000)]})
    df[name] = np.random.default_rng(0).normal(80, 9, 2000).round(2)
    df.loc[df.index[df["지점"] == "B3"][-60:], name] = 29.99
    assert not find_crowded_places(df, name, 29.99, ["지점"])["stuck"]
    other = df.rename(columns={name: "설비_온도"})
    assert find_crowded_places(other, "설비_온도", 29.99, ["지점"])["stuck"]


@pytest.mark.parametrize(
    "name", ["교수 평가", "연수_만족도", "우수 등급", "인원 배치 만족도", "rating_no", "만족도점수"]
)
def test_a_scale_whose_name_only_contains_a_count_word_is_still_asked(name):
    assert find_zero_as_missing(Counted(np.arange(6.0), np.array([420, 20, 60, 180, 120, 80])), name) == "maybe"


@pytest.mark.parametrize("name", ["자녀수", "자녀수(명)", "가족인원", "차량보유", "kids_n", "num_children"])
def test_a_count_can_really_be_zero(name):
    assert find_zero_as_missing(Counted(np.arange(6.0), np.array([420, 20, 60, 180, 120, 80])), name) is None


@pytest.mark.parametrize("name", ["공급자", "제조자", "판매자", "operator", "거래처"])
def test_a_company_is_not_a_person(name):
    firms = ["Global Foods", "Acme Corp", "Pacific Trading", "Nordic Steel", "Golden Harvest"]
    assert not find_pii_columns(pd.DataFrame({name: firms * 8}))


def test_a_title_taken_from_above_never_repeats_another_name():
    rows = "\n".join(f"{['Acme', 'Globex', 'Hooli'][i % 3]},{['서울', '부산'][i % 2]},{i},유지" for i in range(60))
    df, _ = read_table(f"거래처,담당,금액,상태\nBiz,거래처,원금,단계\n{rows}".encode(), "csv")
    assert df.columns.is_unique and {"거래처", "거래처 2"} <= set(df.columns)


@pytest.mark.parametrize("line", ["{},{},{},,", ",{},{},{}", "{},,{},{}"])
def test_an_empty_column_does_not_shift_the_title_above(line):
    rows = "\n".join(line.format(n, i * 3, "유지" if i % 3 else "해지") for i, n in enumerate(FULL_NAMES * 3))
    head = [line.format(*x) for x in (("작업자", "건수", "상태"), ("Ivan Petrov", "보류", "대기"))]
    df, _ = read_table("\n".join([*head, rows]).encode(), "csv")
    people = [c for c in df.columns if df[c].astype(str).str.contains("Liam").any()]
    assert people == ["작업자"] and find_pii_columns(df) == {"작업자": "이름"}
