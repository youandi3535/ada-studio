"""틀리면 결과가 뒤집히는 질문은 사람이 닫고, 값이 망가진 여러 꼴을 조용히 넘기지 않는지."""

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.column_meanings import _read_item
from agents.data_diagnosis.own_decisions import _show_late_guess_only
from pipelines.tabular_ml.diagnosis import row_checks, value_shape_checks
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING, DiagnosisReport
from pipelines.tabular_ml.diagnosis.plain_names import name_tells
from pipelines.tabular_ml.diagnosis.reading_notes import note_reading
from tools.person_notes import PersonNotes


def _question(d, qid):
    return next((q for q in d["questions"] if q["id"] == qid), None)


def _table(n=600, seed=0):
    rng = np.random.default_rng(seed)
    heat = rng.normal(70, 5, n).round(1)
    return pd.DataFrame({"온도": heat, "속도": rng.normal(30, 3, n).round(2),
                         "불량여부": np.where(heat + rng.normal(0, 4, n) > 73, "Y", "N")})  # fmt: skip


# ── 사람이 닫는 질문 ───────────────────────────────────────────
def test_nothing_known_later_is_only_a_guess_until_the_person_says_so():
    said = {
        "future_cols": {"value": [NOTHING], "why": "모두 미리 압니다", "scan": {"a": ["before", ""]}},
        "leak:b": {"value": "later"},
    }
    out = _show_late_guess_only(said)
    assert out["future_cols"]["value"] is None and out["future_cols"]["guess"] == [NOTHING]
    assert (
        out["future_cols"]["scan"]
        and "모두 미리 압니다" in out["future_cols"]["why"]
        and out["leak:b"] == said["leak:b"]
    )
    torn = {"future_cols": {"value": None, "why": "엇갈림", "seen": ["a"]}}
    assert _show_late_guess_only(torn) == torn


def _survey(shares=True, counted="사례수"):
    rng = np.random.default_rng(0)
    parts = rng.dirichlet([2, 6, 5, 4, 2], 180) * 100
    rows = [(q, g) for q in range(1, 21)
            for g in ("전체", "남성", "여성", "20대", "30대", "40대", "50대", "60대", "70대")]  # fmt: skip
    df = pd.DataFrame(rows, columns=["문항", "구분"])
    if counted:
        df[counted] = rng.integers(80, 900, len(df))
    for i, name in enumerate(["매우만족", "만족", "보통", "불만족", "매우불만족"]):
        df[name] = parts[:, i].round(1) if shares else rng.normal(50, 9, len(df)).round(1)
    return df.assign(평균=(parts @ [5, 4, 3, 2, 1] / 100).round(2))


def test_a_table_of_shares_is_closed_by_the_person_and_can_be_refused():
    df = _survey()
    q = _question(diagnose_table(df, {}, target="평균"), "grid")
    assert q["blocking"] and q["for_person"] and "100" in q["why"]
    d = diagnose_table(df, {}, target="평균", answers={"grid": "summary"})
    assert d["verdict"]["level"] == "hold" and any("집계표" in x for x in d["verdict"]["reasons"])
    assert _question(diagnose_table(df, {}, target="평균", answers={"grid": "records"}), "grid")["answer"] == "records"


def test_shares_without_a_grid_are_asked_only_when_a_count_stands_beside_them():
    df = _survey().drop(columns=["문항", "구분"])
    assert _question(diagnose_table(df, {}, target="평균"), "grid")
    soil = df.drop(columns=["사례수"])  # 모래·흙·점토 비율은 한 곳에서 잰 실제 기록이다
    assert _question(diagnose_table(soil, {}, target="평균"), "grid") is None


def test_one_hot_columns_are_not_shares():
    df = _table().assign(건수=5)
    kind = np.random.default_rng(1).integers(0, 3, len(df))
    for i in range(3):
        df[f"k{i}"] = (kind == i).astype(int)
    assert _question(diagnose_table(df, {}, target="불량여부"), "grid") is None


# ── 망가진 값의 여러 꼴 ────────────────────────────────────────
def test_codes_turned_into_powers_of_ten_are_a_problem():
    df = _table()
    df["렌즈"] = np.random.default_rng(0).choice(
        ["1A4", "2B4", "3C1", "1.00E+03", "2.00E+05"], len(df), p=[0.3, 0.25, 0.25, 0.1, 0.1]
    )
    d = diagnose_table(df, {}, target="불량여부")
    assert any(f["code"] == "broken_dates" and "지수" in f["text"] for f in d["findings"])


@pytest.mark.parametrize(
    "values",
    [["1E3", "2E5", "3A1", "4B2"], ["1.0E-05", "2.0E-05", "3.1E-04"], ["A", "B", "1.00E+03"], ["10E0", "11E0", "3C1"]],
)
def test_real_codes_and_real_powers_are_left_alone(values):
    assert not value_shape_checks.find_broken_codes(pd.Series(values * 30))[0]


def test_long_numbers_cut_to_six_digits_are_a_problem():
    rng = np.random.default_rng(0)
    cut = pd.Series(rng.integers(100_001, 999_999, 300) * 10**7)
    assert value_shape_checks.find_cut_numbers(cut)[0]
    assert not value_shape_checks.find_cut_numbers(pd.Series(rng.integers(10**12, 10**13, 300)))[0]  # 온전한 번호
    assert not value_shape_checks.find_cut_numbers(pd.Series(rng.integers(1, 90, 300) * 10**11))[0]  # 어림한 예산


def test_a_default_value_left_in_place_is_asked_not_decided():
    df = _table()
    df.loc[df.index[::5], "속도"] = 26.0
    d = diagnose_table(df, {}, target="불량여부")
    q = _question(d, "code:속도=26")
    assert q["blocking"] and q["for_person"] and q["calc"] is None
    cell = next(c for c in d["ledger"]["cells"] if (c["p"], c["col"]) == ("hidden_missing", "속도"))
    assert cell["v"] == "unknown"


def test_rows_marked_as_training_use_are_asked_about():
    df = _table().assign(지점=np.random.default_rng(0).choice(["강남점", "부산점", "대전점"], 600))
    df.loc[[5, 50, 300], "지점"] = "본사교육용"
    assert list(value_shape_checks.find_test_rows(df)["rows"]) == [5, 50, 300]
    use = df.assign(지점=np.random.default_rng(0).choice(["주택용", "일반용", "산업용"], 600))
    use.loc[[5, 50, 300], "지점"] = "교육용"  # 전기 쓰임새의 한 종류다
    assert value_shape_checks.find_test_rows(use) is None


def _trips(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "번호": [f"T{i:04d}" for i in range(n)], "출발": rng.choice(["목동", "성수동", "역삼동"], n),
        "시각": rng.integers(5, 23, n), "거리": rng.gamma(2, 3, n).round(1), "인원": rng.integers(1, 5, n),
        "수단": rng.choice(["승용차", "대중교통", "도보"], n), "가중치": rng.normal(100, 9, n).round(2),
    })  # fmt: skip


def _shift(df, rows, start="시각"):
    out, at = df.astype(object), df.columns.get_loc(start)
    for i in rows:
        out.iloc[i, at:] = ["2가", *df.iloc[i, at:-1]]
    return out


def test_shifted_rows_are_asked_and_dropped_only_when_told():
    df = _shift(_trips(), [3, 77, 200, 311])
    assert list(value_shape_checks.find_shifted_rows(df)["rows"]) == [3, 77, 200, 311]
    d = diagnose_table(df, {}, target="수단")
    q = _question(d, "shifted_rows")
    assert q["blocking"] and q["for_person"] and any(f["code"] == "shifted_rows" for f in d["findings"])
    assert diagnose_table(df, {}, target="수단", answers={"shifted_rows": "drop"})["table"]["rows"] == 396
    assert diagnose_table(df, {}, target="수단", answers={"shifted_rows": "keep"})["table"]["rows"] == 400


def test_shifted_rows_are_found_after_the_reader_blanked_the_words():
    """파일을 읽을 때 숫자 열의 글자가 빈칸이 되어도 밀린 행을 찾고, 뒤 단계가 다시 읽은 표에서도 같은 행을 뺀다."""
    from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
    from tools.table_reader import read_table

    raw = _trips(400).to_csv(index=False).splitlines()
    for i in (3, 77, 200, 311):  # 값 속의 쉼표에서 칸이 갈라져 마지막 칸이 표 밖으로 나간 줄
        cells = raw[i + 1].split(",")
        raw[i + 1] = ",".join([*cells[:2], "2가", *cells[2:-1]])
    raw += [f"합계,,,{9999},,,"]
    df, info = read_table("\n".join(raw).encode(), "csv")
    assert pd.api.types.is_numeric_dtype(df["가중치"]) and "cells" not in info["columns"]["가중치"]["bad_numbers"]
    asked = _question(diagnose_table(df, info, target="수단"), "shifted_rows")
    assert asked["blocking"] and "(4행)" in asked["title"]
    d = diagnose_table(df, info, target="수단", answers={"shifted_rows": "drop"})
    left = apply_plan(df, info, {**d["plan"], "exclude": [], "rename": {}})
    assert d["table"]["rows"] == len(left) == 396
    assert not {"T0003", "T0077", "T0200", "T0311"} & set(left["번호"])
    assert diagnose_table(df, info, target="수단", answers={"shifted_rows": "keep"})["table"]["rows"] == 400


def test_words_for_unknown_and_mixed_text_are_not_shifted_rows():
    df = _trips().astype(object)
    df.loc[df.index[::20], ["시각", "거리", "수단", "가중치"]] = "Unknown"
    assert value_shape_checks.find_shifted_rows(df) is None
    odd = _trips().astype(object)
    odd.loc[[1, 2, 3, 4], "시각"] = "오전"
    odd.loc[[1, 2, 3, 4], "가중치"] = "보류"
    assert value_shape_checks.find_shifted_rows(odd) is None
    assert value_shape_checks.find_shifted_rows(_trips()) is None


# ── 뜻 ─────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("name", "guess"), [("Start", "시작 시점의 수치"), ("entry", "진입 위치"), ("exit", "출구 지점")]
)
def test_a_lone_word_with_many_senses_is_asked_even_when_translated_literally(name, guess):
    assert not name_tells(name, guess)


@pytest.mark.parametrize(
    ("names", "said", "kept"),
    [
        (["rainfc.1", "rainfc.2"], "강수량 예측값 1", "강수량 예측값"),
        (["pm10_1", "pm10_2"], "미세먼지 PM10", "미세먼지 PM10"),
    ],
)
def test_the_first_columns_number_does_not_stay_on_the_whole_family(names, said, kept):
    fact = {"kind": "number", "n_unique": 50, "top": [], "stats": {"min": 0, "max": 9}, "role": "input"}
    out = _read_item({"meaning": said, "type": "measure", "from": "guess"}, names, {c: fact for c in names}, set(),
                     PersonNotes())  # fmt: skip
    assert [out[c]["base"] for c in names] == [kept, kept]
    assert out[names[0]]["meaning"] != out[names[1]]["meaning"]  # 몇 번째인지는 열마다 따로 붙는다


@pytest.mark.parametrize(("word", "level"), [("없음", "info"), ("모름", "caution")])
def test_none_is_a_kind_but_not_known_is_a_problem(word, level):
    r = DiagnosisReport({}, {}, {})
    note_reading(r, {"columns": {"후가공": {"maybe_missing": {word: 30}}}})
    assert [f["level"] for f in r.findings if f["code"] == "maybe_missing"] == [level]


def test_late_columns_question_does_not_block_the_investigation():
    """나중에 아는 열은 조사를 마친 뒤 다른 질문과 한 번에 묻는다. 표가 달라지는 질문은 먼저 묻는다."""
    from agents.data_diagnosis.data_diagnosis_agent import _must_ask_first

    def asks(qid):
        q = {"id": qid, "blocking": True, "answer": None, "phase": 9, "for_person": ""}
        return _must_ask_first({"questions": [q]}, {qid: {"value": None}})

    assert not asks("future_cols") and asks("grid")


def test_new_target_not_yet_investigated_is_noticed_on_the_next_call():
    from types import SimpleNamespace

    from agents.data_diagnosis.data_diagnosis_agent import _is_target_uninvestigated

    run, vote = SimpleNamespace(looked_for="churn"), {"target": {"value": "spend"}}
    assert _is_target_uninvestigated({"before_ai": True, "decided": vote}, run)
    assert not _is_target_uninvestigated({"decided": vote}, run)  # 조사까지 마치고 정한 열이다
    assert not _is_target_uninvestigated({"before_ai": True, "decided": {"target": {"value": "churn"}}}, run)


# ── 검토에서 찾은 구멍 ─────────────────────────────────────────
def _staff(n=200):
    rng = np.random.default_rng(2)
    return pd.DataFrame({
        "번호": range(n), "지역": rng.choice(["서울", "부산"], n),
        "담당자명": rng.choice(["김민수", "이영희", "박철수"], n),
        "나이": rng.integers(20, 60, n), "금액": rng.integers(1000, 9999, n), "등급": rng.choice(["A", "B"], n),
    })  # fmt: skip


def test_personal_value_that_moved_to_the_next_column_is_never_shown():
    from tools.table_reader import read_table

    lines = _staff().to_csv(index=False).splitlines()
    for i in (3, 50, 90):
        cells = lines[i + 1].split(",")
        lines[i + 1] = ",".join([cells[0], cells[1], " 강남", *cells[2:-1]])
    df, info = read_table("\n".join(lines).encode(), "csv")
    d = diagnose_table(df, info, target="등급", pii={"담당자명": "이름"})
    q = _question(d, "shifted_rows")
    told = q["title"] + q["why"] + " ".join(f["text"] for f in d["findings"])
    assert "담당자명" in q["why"] and not any(name in told for name in ("김민수", "이영희", "박철수"))


@pytest.mark.parametrize("name", ["base_saturation", "discount", "account", "country_no", "sample_rate"])
def test_name_that_only_contains_a_count_word_is_not_a_count(name):
    assert not row_checks._COUNTED.search("표본번호") and row_checks._COUNTED.search("응답자 수")
    assert not row_checks._COUNTED.search(name)
    assert all(row_checks._COUNTED.search(x) for x in ("사례수", "n", "base", "count", "sample_size", "resp_count"))


@pytest.mark.parametrize("word", ["개발용역", "교육용품", "시험용지", "샘플용기"])
def test_ordinary_business_words_are_not_test_rows(word):
    kinds = ["공사", "물품", "임대"] * 100 + [word] * 5
    assert value_shape_checks.find_test_rows(pd.DataFrame({"계약종류": kinds, "금액": range(305)})) is None
    kinds[-5:] = ["본사교육용"] * 5
    assert len(value_shape_checks.find_test_rows(pd.DataFrame({"계약종류": kinds, "금액": range(305)}))["rows"]) == 5


def test_a_table_of_set_points_is_not_asked_column_by_column():
    rng = np.random.default_rng(1)
    moved = lambda: np.where(rng.random(600) < 0.9, 250.0, 235 + rng.gamma(4, 9, 600).round(2))  # noqa: E731
    df = pd.DataFrame({f"설정{i}": moved() for i in range(12)})
    df["불량"] = rng.choice(["Y", "N"], 600)
    d = diagnose_table(df, {}, target="불량")
    piles = [q for q in d["questions"] if q["id"].startswith("code:설정")]
    assert len(piles) == 12 and sum(q["blocking"] for q in piles) == 5
    left = next(f for f in d["findings"] if f["code"] == "one_value_pile")
    assert len(left["columns"]) == 7 and sum(f["code"] == "one_value_pile" for f in d["findings"]) == 1


def test_shift_that_could_not_be_checked_is_not_written_as_fine():
    df = _staff()
    cell = lambda d: next(c for c in d["ledger"]["cells"] if c["p"] == "shifted_rows")  # noqa: E731
    assert cell(diagnose_table(df, {}, target="등급"))["v"] == "ok"
    assert cell(diagnose_table(df, {"ragged_rows": 2}, target="등급"))["by"] == "not_checked"


def test_personal_value_that_moved_into_a_word_column_is_not_kept_as_a_common_value():
    df = _staff()[["번호", "지역", "담당자명", "등급", "나이"]].astype(object)
    for i in (3, 50, 90):
        df.iloc[i] = [i, "서울", "강남", "김민수", "A"]
    grade = next(c for c in diagnose_table(df, {}, pii={"담당자명": "이름"})["columns"] if c["name"] == "등급")
    assert [v for v, _ in grade["top"]] and "김민수" not in str(grade["top"])


def test_uneven_lines_of_a_joined_file_are_still_told():
    from tools.file_bundle import make_bundle
    from tools.table_combine import combine_name, recipe_from
    from tools.table_reader import read_table

    orders = pd.DataFrame({"고객번호": [f"C{i % 60:03d}" for i in range(300)], "금액": range(300), "수량": 1})
    people = [f"C{i:03d},{'의자, 검정' if i == 7 else '책상'},{i % 5}" for i in range(60)]
    files = [
        ("주문.csv", orders.to_csv(index=False).encode()),
        ("고객.csv", "\n".join(["고객번호,상품,등급", *people]).encode()),
    ]
    body, _ = make_bundle(files, 2**24)
    _, info = read_table(body, "zip", sheet="주문.csv")
    assert not info["ragged_rows"]
    name = combine_name(recipe_from("주문.csv", info["combine_offers"], {"combine:고객.csv": "join"}))
    _, info = read_table(body, "zip", sheet=name)
    assert info["ragged_rows"] == 1


# ── 모든 조합을 채운 표 ────────────────────────────────────────
def _cross(**levels):
    from itertools import product

    df = pd.DataFrame(list(product(*levels.values())), columns=list(levels))
    return df.assign(값=np.random.default_rng(0).integers(1, 400, len(df)))


def test_table_with_every_combination_once_is_asked_even_when_the_target_is_one_of_them():
    df = _cross(음주=["적음", "보통", "많음"], 소득=list("가나다라"), 혼인=["미혼", "기혼", "사별"], 지역=list("ABCDE"))
    q = _question(diagnose_table(df, {}, target="음주"), "grid")
    assert q["blocking"] and q["for_person"] and "기준표" in q["why"]
    assert diagnose_table(df, {}, target="음주", answers={"grid": "summary"})["stopped_by_answer"]
    assert not diagnose_table(df, {}, target="음주", answers={"grid": "records"})["stopped_by_answer"]


def test_price_list_with_decimal_steps_and_paired_columns_is_asked():
    df = _cross(서비스=["특급", "보통"], 지역번호=list(range(1, 10)), 무게_이하_kg=[x / 2 for x in range(1, 41)])
    df.insert(2, "도착지역", df["지역번호"].map(lambda v: f"지역{v}"))
    assert "기준표" in _question(diagnose_table(df, {}, target="값"), "grid")["title"]


def test_ordinary_records_and_daily_logs_are_not_a_full_cross():
    rng = np.random.default_rng(4)
    rows = pd.DataFrame({c: rng.choice(list("ABCD"), 400) for c in ("가", "나", "다", "라")})
    assert row_checks.find_full_cross(rows) is None
    log = _cross(날짜=list(pd.date_range("2026-01-01", periods=60)), 근무=["주", "야"], 라인=[1, 2, 3])
    assert row_checks.find_full_cross(log) is None


def test_cross_tables_in_other_shapes_are_asked_too():
    coded = _cross(음주=[0, 1, 2], 소득=[0, 1, 2, 3], 혼인=[0, 1, 2], 지역=[0, 1, 2, 3, 4])  # 숫자 부호로 적은 교차표
    assert _question(diagnose_table(coded, {}, target="음주"), "grid")["blocking"]
    some_empty = coded.drop(index=[7, 30, 99]).reset_index(drop=True)  # 0명인 칸은 적지 않은 교차표
    assert _question(diagnose_table(some_empty, {}, target="음주"), "grid")["blocking"]
    prices = _cross(지역=[f"{i}지역" for i in range(9)], 무게_kg=[x / 2 for x in range(1, 41)])
    assert _question(diagnose_table(prices, {}, target="값"), "grid")["blocking"]


def test_count_turned_into_ranges_is_confirmed_by_the_person():
    counts = np.random.default_rng(5).poisson(3, 400)
    df = pd.DataFrame({"너비": np.random.default_rng(6).normal(26, 2, 400).round(1), "수컷수": counts})
    q = _question(diagnose_table(df, {}, target="수컷수"), "target_kind")
    assert q["blocking"] and "bins" in q["changes"] and not q["backed"]


@pytest.mark.parametrize("words", ["배달지", "배송 위치", "물건 받는 곳", "사는 곳", "shipping address"])
def test_other_words_for_an_address_are_personal_too(words):
    from pipelines.tabular_ml.diagnosis.table_questions import is_personal_meaning

    assert is_personal_meaning(words) and not is_personal_meaning("배송 지연") and not is_personal_meaning("받는 금액")


# ── 취소·반품 전표 ─────────────────────────────────────────────
def _orders(n=600, seed=0):
    rng = np.random.default_rng(seed)
    unit = rng.choice([2400, 5200, 6800], n)
    df = pd.DataFrame(
        {
            "거래처": [f"C{i}" for i in rng.integers(0, 150, n)],
            "품목": rng.choice(["각얼음", "얼음컵"], n),
            "기온": rng.normal(15, 6, n).round(1),
            "unit_price": unit,
            "box_qty": rng.integers(1, 60, n),
        }
    )
    back = df.iloc[rng.choice(n, 15, replace=False)].assign(box_qty=lambda d: -d["box_qty"])
    out = pd.concat([df, back], ignore_index=True)
    return out.assign(supply_amt=out["unit_price"] * out["box_qty"])


def test_negative_orders_are_asked_as_cancellations_once():
    df = _orders()
    d = diagnose_table(df, {}, target="box_qty")
    q = _question(d, "reversals")
    assert q["blocking"] and q["for_person"] and "15건은 다른 칸이 같고 부호만 반대" in q["why"]
    assert not [x for x in d["questions"] if x["id"].startswith("range:")]  # 같은 음수를 열마다 또 묻지 않는다
    cell = next(c for c in d["ledger"]["cells"] if c["p"] == "reversals")
    assert cell["v"] == "unknown"


@pytest.mark.parametrize(("answer", "rows", "learned"), [("drop", 600, 600), ("keep", 615, 615), ("wrong", 615, 600)])
def test_the_answer_about_cancellations_reaches_the_later_stages(answer, rows, learned):
    from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan

    df = _orders()
    d = diagnose_table(df, {}, target="box_qty", answers={"reversals": answer})
    after = apply_plan(df, {}, {**d["plan"], "exclude": [], "rename": {}})
    assert d["table"]["rows"] == rows and len(after) == learned
    assert (after["box_qty"].min() < 0) == (answer == "keep")


def test_wrong_negatives_are_blanked_even_when_units_differ():
    """단위 열에 따라 크기가 달라 값을 더 보지 않는 열이어도, '잘못 적은 값'이라는 답은 그대로 쓴다."""
    rng = np.random.default_rng(6)
    unit = rng.choice(["kg", "g"], 600)
    df = _table().assign(
        단위=unit, 출고수량=np.where(unit == "kg", rng.integers(1, 60, 600), rng.integers(9000, 40000, 600))
    )
    df.loc[df.index[:5], "출고수량"] = [-3, -8, -11, -14, -20]
    d = diagnose_table(df, {}, target="불량여부", answers={"reversals": "wrong"})
    assert d["plan"]["valid_range"]["출고수량"][0] == 0


@pytest.mark.parametrize(
    "name", ["손익금액", "입고지연일수", "delay_total", "기온", "목표대비건수", "전월대비증감", "balance_amt"]
)
def test_values_that_may_be_negative_are_not_cancellations(name):
    df = _table()
    df[name] = np.random.default_rng(3).normal(40, 25, len(df)).round()
    assert _question(diagnose_table(df, {}, target="불량여부"), "reversals") is None


def test_a_repeated_minus_one_and_a_wrong_price_are_not_cancellations():
    df = _table().assign(판매수량=np.random.default_rng(3).integers(1, 90, 600), 단가=1500)
    df["단가"] = np.random.default_rng(4).integers(1000, 9000, 600)
    df.loc[df.index[:20], "판매수량"] = -1
    df.loc[df.index[30:34], "단가"] = [-1200, -3400, -8000, -2100]
    assert _question(diagnose_table(df, {}, target="불량여부"), "reversals") is None


def test_the_answer_stays_when_the_meaning_is_told_later():
    df = _orders()
    told = {"box_qty": "순주문 상자 수", "supply_amt": "환불을 뺀 순매출"}
    told = {f"meaning:{c}": m for c, m in told.items()}
    d = diagnose_table(df, {}, target="box_qty", answers={"reversals": "drop", **told})
    assert d["table"]["rows"] == 600


# ── 쓸 수 있는 열을 AI 혼자 빼지 않는다 ────────────────────────
def test_a_price_is_kept_when_the_amount_made_from_it_is_dropped():
    from agents.data_diagnosis.own_decisions import _keep_parts

    found = {"formula": {"columns": ["supply_amt", "unit_price"]}, "scores": {"supply_amt": 0.69, "unit_price": 0.03}}
    said = {f"leak:{c}": {"value": "later", "why": "계산 요소"} for c in ("supply_amt", "unit_price")}
    out = _keep_parts(said, found, set())
    assert out["leak:supply_amt"]["value"] == "later" and out["leak:unit_price"]["value"] is None
    only = _keep_parts({"leak:unit_price": said["leak:unit_price"]}, found, set())
    assert only["leak:unit_price"]["value"] is None  # 금액은 그대로 둔 채 단가만 빼지 않는다
    assert _keep_parts(said, found, {"unit_price"})["leak:unit_price"]["value"] == "later"  # 따로 의심한 사실이 있다


def test_no_part_is_dropped_when_it_is_unclear_which_came_from_the_answer():
    from agents.data_diagnosis.own_decisions import _keep_parts

    found = {"formula": {"columns": ["unit_price", "supply_amt"]}, "scores": {"unit_price": 0.4, "supply_amt": 0.3}}
    out = _keep_parts({"leak:unit_price": {"value": "later", "why": ""}}, found, set())
    assert out["leak:unit_price"]["value"] is None and out["leak:unit_price"]["part"]
    tie = {**found, "scores": {"unit_price": 0.6, "supply_amt": 0.55}}
    assert _keep_parts({"leak:unit_price": {"value": "later", "why": ""}}, tie, set())["leak:unit_price"]["part"]


def test_the_price_is_used_and_still_shown_to_the_person():
    df = _orders()
    kept = {"value": None, "why": "계산 요소", "part": True}
    decided = {"leak:supply_amt": {"value": "later", "why": ""}, "leak:unit_price": kept}
    d = diagnose_table(df, {}, target="box_qty", answers={"reversals": "drop"}, decided=decided, ask_when=True)
    assert "supply_amt" in d["plan"]["exclude"] and "unit_price" not in d["plan"]["exclude"]
    assert _question(d, "leak:unit_price") is None
    q = _question(d, "future_cols")
    assert "AI 는 나중 값으로 봄" in q["options"][1]["label"] and q["options"][1]["value"] == "unit_price"
    assert "빼지 않았습니다" in q["why"]


# ── 이름 ───────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("name", "guess"),
    [("spine", "등 부분의 상태"), ("plate", "접시"), ("turn", "회전"), ("Mask", "마스크 착용"), ("make", "제작 수치"),
     ("mix", "혼합 지수"), ("spine_width", "등 부분 상태")],
)  # fmt: skip
def test_a_word_that_cannot_be_checked_is_asked(name, guess):
    assert not name_tells(name, guess)


@pytest.mark.parametrize(
    ("name", "guess"),
    [("oven_temperature_c", "오븐 온도"), ("harvest_yr", "수확 연도"), ("flour_type", "밀가루 종류"),
     ("zip", "우편번호"), ("tank.id", "수조 식별 번호"), ("is_online", "온라인 거래 여부"),
     ("cement_kg_m3", "시멘트의 양")],
)  # fmt: skip
def test_plain_words_are_still_not_asked(name, guess):
    assert name_tells(name, guess)


# ── 횟수를 숫자 그대로 ─────────────────────────────────────────
def test_a_count_with_few_values_is_learned_as_an_amount():
    from types import SimpleNamespace

    from pipelines.tabular_ml.pipeline import TabularMLPipeline, decided_task

    rng = np.random.default_rng(5)
    size = rng.normal(26, 2, 400).round(1)
    df = pd.DataFrame({"너비": size, "수컷수": rng.poisson(np.exp((size - 24) / 3))})
    d = diagnose_table(df, {}, target="수컷수", answers={"target_kind": "regression"})
    assert not d["stopped_by_answer"] and d["target"]["type"] == "regression" and df["수컷수"].nunique() <= 20
    q = _question(diagnose_table(df, {}, target="수컷수"), "target_kind")
    assert not any("할 수 없습니다" in o["label"] for o in q["options"])
    y = df["수컷수"].to_numpy()
    task = decided_task(SimpleNamespace(task="regression"), y)
    assert task == "regression" and decided_task(SimpleNamespace(task="auto"), y) == "classification"
    pipe = TabularMLPipeline()
    model = pipe.train(df[["너비"]], y, "Ridge", {}, task=task)
    assert "val_r2" in pipe.evaluate(model, df[["너비"]], y, task) and len(set(model.predict(df[["너비"]]))) > 20
