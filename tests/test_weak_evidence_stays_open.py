"""근거가 약하면 확정하지 않는다 — 깨진 값·채운 값·시험용 행·요약표·정렬된 번호·한꺼번에 넘긴 뜻."""

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.person_answers import list_answers_to_ask_again, merge_answers
from pipelines.tabular_ml.diagnosis import check_ledger as cl, value_shape_checks
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.diagnosis_report import BULK, SHOWN
from pipelines.tabular_ml.diagnosis.plain_names import name_tells


def _table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    heat, speed = rng.normal(70, 5, n).round(1), rng.normal(300, 20, n).round(0)
    bad = np.where(heat + rng.normal(0, 4, n) > 73, "Y", "N")
    return pd.DataFrame({"온도": heat, "속도": speed, "호기": rng.choice(["가", "나", "다"], n), "불량여부": bad})


def _cell(d, p, col=None):
    return next(c for c in d["ledger"]["cells"] if (c["p"], c["col"]) == (p, col))


def _question(d, qid):
    return next((q for q in d["questions"] if q["id"] == qid), None)


# ── 날짜로 깨진 값 ─────────────────────────────────────────────
@pytest.mark.parametrize(
    "counts",
    [["20/1", "30/1", "40/2", "60/2", "30/2", "45/1"], ["20/1", "30/1", "40/2"], ["A-1", "B2", "C3", "D4", "E5"]],
)
def test_values_turned_into_dates_by_a_spreadsheet_are_a_problem(counts):
    df = _table()
    df["실굵기"] = np.random.default_rng(1).choice([*counts, "10월 01일", "12월 01일"], len(df))
    d = diagnose_table(df, {}, target="불량여부")
    cell = _cell(d, "type", "실굵기")
    assert cell["v"] == "issue" and "10월 01일" in cell["why"]
    assert any(f["code"] == "broken_dates" and f["level"] == "caution" for f in d["findings"])


@pytest.mark.parametrize(
    "values",
    [
        ["10월 01일", "11월 03일", "미정", "협의", "추후 공지", "없음", "보류"],  # 원래 날짜를 적는 열
        ["2024-10-01", "2024-11-03", "2024-12-05", "10월 1일", "2024-01-02", "2024-02-02", "2024-03-02"],
        ["가", "나", "다", "라", "마", "바", "사"],
        ["10월 01일", "1차", "2차"],
    ],
)
def test_ordinary_text_is_not_called_broken(values):
    s = pd.Series(np.random.default_rng(0).choice(values, 300))
    assert not value_shape_checks.find_broken_dates(s)[0]


# ── 평균으로 채운 값 ───────────────────────────────────────────
def test_a_mean_filled_column_is_asked_and_the_answer_is_applied():
    df = _table(600)
    df.loc[df.index[::5], "온도"] = round(float(df["온도"].mean()), 4)
    v = f"{df['온도'].iloc[0]:.15g}"
    d = diagnose_table(df, {}, target="불량여부")
    q = _question(d, f"code:온도={v}")
    assert q and q["blocking"] and q["for_person"] and _cell(d, "hidden_missing", "온도")["v"] == "unknown"
    told = diagnose_table(df, {}, target="불량여부", answers={q["id"]: "missing"})
    assert _cell(told, "hidden_missing", "온도")["v"] == "issue"
    assert apply_plan(df, {}, told["plan"]).isna().sum().sum() == 120
    kept = diagnose_table(df, {}, target="불량여부", answers={q["id"]: "real"})
    assert _cell(kept, "hidden_missing", "온도")["v"] == "ok" and not kept["plan"]["missing_codes"]


def test_a_naturally_common_value_is_not_asked_about():
    rng = np.random.default_rng(0)
    hours = pd.Series(np.where(rng.random(2000) < 0.5, 40, rng.integers(5, 90, 2000)))  # 주 40시간
    counts = hours.value_counts().sort_index()
    pile = value_shape_checks.find_one_value_pile(counts.index.to_numpy(float), counts.to_numpy())
    assert pile is None or not pile["sure"]
    zero = pd.Series(np.where(rng.random(2000) < 0.4, 0, rng.normal(0, 5, 2000).round(2))).value_counts().sort_index()
    assert value_shape_checks.find_one_value_pile(zero.index.to_numpy(float), zero.to_numpy()) is None  # 0 은 따로 본다


# ── 시험용 행 ──────────────────────────────────────────────────
def test_test_rows_are_asked_and_dropped_only_when_told():
    df = _table()
    df.loc[[3, 50, 77], "호기"] = ["테스트", "TEST-01", "테스트"]
    d = diagnose_table(df, {}, target="불량여부")
    assert _question(d, "test_rows")["blocking"] and _cell(d, "test_rows")["v"] == "unknown"
    gone = diagnose_table(df, {}, target="불량여부", answers={"test_rows": "drop"})
    assert gone["table"]["rows"] == len(df) - 3 and len(apply_plan(df, {}, gone["plan"])) == len(df) - 3
    kept = diagnose_table(df, {}, target="불량여부", answers={"test_rows": "keep"})
    assert kept["table"]["rows"] == len(df) and _cell(kept, "test_rows")["v"] == "ok"


def test_a_train_test_mark_and_a_common_kind_are_not_test_rows():
    df = _table()
    df["나눔"] = np.where(np.arange(len(df)) < 15, "test", "train")
    assert value_shape_checks.find_test_rows(df) is None
    df["나눔"] = np.where(np.arange(len(df)) % 3 == 0, "test", "control")
    assert value_shape_checks.find_test_rows(df) is None


# ── 요약 통계표 ────────────────────────────────────────────────
def _summary(n=60):
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({f"항목{i}": rng.normal(40 * i + 20, 5 + i, 300) for i in range(n)})
    return raw.describe().T.round(2).reset_index(names="항목")


def test_a_table_of_statistics_is_rejected_with_the_reason():
    d = diagnose_table(_summary(), {})
    assert d["verdict"]["level"] == "reject" and "통계표" in d["verdict"]["reasons"][0]
    korean = _summary().set_axis(
        ["지점", "건수", "평균", "표준편차", "최소", "1사분위수", "중앙값", "3사분위수", "최대"], axis=1
    )
    assert value_shape_checks.is_summary_table(korean) == "sure"


def test_names_alone_do_not_make_a_summary_table():
    broken = _summary().assign(min=lambda t: t["max"] + 5)  # 최소가 최대보다 크다 — 이름대로가 아니다
    assert value_shape_checks.is_summary_table(broken) is None
    rng = np.random.default_rng(0)
    low = rng.normal(5, 3, 200)
    days = pd.DataFrame({"날짜": pd.date_range("2024-01-01", periods=200).astype(str), "최저": low, "평균": low + 4,
                         "최고": low + 9, "표준편차": 2.0 + rng.random(200)})  # fmt: skip
    assert value_shape_checks.is_summary_table(days) is None  # 날마다의 기록이다


def test_statistics_with_an_outcome_beside_them_are_asked_about():
    df = _summary(80)
    df["고장"] = np.random.default_rng(0).choice(["Y", "N"], len(df))
    assert value_shape_checks.is_summary_table(df) == "maybe"
    q = _question(diagnose_table(df, {}, target="고장"), "summary_table")
    assert q["blocking"] and q["for_person"]
    assert diagnose_table(df, {}, target="고장", answers={"summary_table": "summary"})["stopped_by_answer"]


# ── 정렬된 번호는 시간이 아니다 ────────────────────────────────
def _sorted_by(name):
    df = _table()
    df.insert(0, name, np.sort(np.random.default_rng(0).integers(1, 40, len(df))))
    return df


def _concluded(name, guess=""):
    df, plan = _sorted_by(name), {}
    columns = [{"name": name, "kind": "number", "role": "input"}]
    return cl.conclude_time_column(df, columns, plan, {}, [], {name: guess} if guess else {}), plan


def test_a_sorted_number_is_time_only_when_the_name_or_meaning_says_so():
    out, plan = _concluded("district", "지역 번호")
    assert out["column"] is None and not plan
    out, plan = _concluded("wk", "실험 주차")
    assert out["column"] == plan["time_column"] == "wk"
    out, plan = _concluded("구간값")  # 아무도 뜻을 말하지 않았다 — 정하지 않고 묻는다
    assert out["column"] is None and out["sorted"] and not plan


def test_the_person_settles_whether_a_sorted_number_is_time():
    df = _sorted_by("구간값")
    d = diagnose_table(df, {}, target="불량여부", ask_when=True)
    assert _question(d, "row_date:구간값") and _cell(d, "time_column")["v"] == "unknown"
    yes = diagnose_table(df, {}, target="불량여부", ask_when=True, answers={"row_date:구간값": "time"})
    assert yes["plan"]["time_column"] == "구간값" and _cell(yes, "time_column")["by"] == "person"
    no = diagnose_table(df, {}, target="불량여부", ask_when=True, answers={"row_date:구간값": "sorted"})
    assert not no["plan"].get("time_column")


def test_a_year_column_is_not_reported_as_no_time_at_all():
    df = _table()
    rng = np.random.default_rng(0)
    df["year"], df["year_built"] = rng.integers(1980, 2020, len(df)), rng.integers(1950, 1980, len(df))
    d = diagnose_table(df, {}, target="불량여부", guesses={"year": "등반 연도", "year_built": "준공 연도"})
    cell = _cell(d, "time_column")
    assert d["plan"]["time_column"] == "year" and cell["by"] == "calc_candidate"
    assert d["plan"]["censoring"]["state"] == "unknown"  # 연도만으로 '관찰 기간 미달'이라고 하지 않는다


# ── 장부: 본 것만 문제없음 ─────────────────────────────────────
def test_ok_by_calculation_says_what_was_looked_at():
    d = diagnose_table(_table(), {}, target="불량여부")
    for c in d["ledger"]["cells"]:
        if c["v"] == "ok" and c["by"] == "calc" and c["p"] not in ("role", "other", "target"):
            assert c.get("why"), c


def test_a_check_that_did_not_run_is_not_ok():
    columns = [{"name": "a", "kind": "number", "role": "input"}]
    made = cl.build_ledger(columns=columns, findings=[], questions=[], pii={}, plan={}, inputs=["a"], target=None,
                           seen={}, time=None)  # fmt: skip
    cells = {(c["p"], c["col"]): c for c in made["cells"]}
    for key in [("range", "a"), ("hidden_missing", "a"), ("type", "a"), ("unit", "a"), ("row_unit", None)]:
        assert cells[key]["v"] == "unknown" and cells[key]["by"] == "not_checked", key


# ── 뜻 확인 ────────────────────────────────────────────────────
@pytest.mark.parametrize("name", ["duration", "stock_photo", "peak_name", "loan_amount", "age", "citizenship"])
def test_plain_english_names_do_not_vouch_for_an_unrelated_guess(name):
    assert not name_tells(name, "보험료")


def test_plain_english_names_vouch_for_a_fitting_guess():
    for name, meaning in {"age": "나이", "loan_amount": "대출 금액", "peak_name": "봉우리 이름"}.items():
        assert name_tells(name, meaning), name


def _guessed(names):
    return {c: {"guess": f"{c} 의 뜻"} for c in names}


def test_risky_columns_come_first_and_stay_out_of_the_bulk_button():
    df = _table().rename(columns={"온도": "tmp_a", "속도": "spd_b", "호기": "grp_c", "불량여부": "flg_d"})
    d = diagnose_table(df, {}, target="flg_d", confirm=_guessed(["tmp_a", "spd_b", "flg_d"]),
                 extra_questions=[{"column": "spd_b", "doubt": "late", "why": "나중 값 같음"}])  # fmt: skip
    asked = [q for q in d["questions"] if q["group"] == "meaning"]
    assert [q["alone"] for q in asked] == sorted((q["alone"] for q in asked), reverse=True)
    assert {q["column"] for q in asked if q["alone"]} == {"flg_d", "spd_b"}


def test_meanings_agreed_all_at_once_are_not_shown_as_checked_one_by_one():
    df = _table().rename(columns={"온도": "tmp_a", "속도": "spd_b"})
    both = {"meaning:tmp_a": "온도", "meaning:spd_b": "속도"}
    d = diagnose_table(df, {}, target="불량여부", confirm=_guessed(["tmp_a", "spd_b"]),
                 answers={**both, BULK: ["meaning:tmp_a"]})  # fmt: skip
    assert _cell(d, "meaning", "tmp_a")["by"] == "person_bulk" and _cell(d, "meaning", "spd_b")["by"] == "person"
    assert d["answers"][BULK] == ["meaning:tmp_a"]


class _State:
    target_column = None

    def __init__(self, answers):
        self.gate_responses = {"G1": {"user_choice": {"answers": answers}}}


def test_answering_one_column_later_takes_it_out_of_the_bulk_list():
    before = {"answers": {"meaning:a": "온도", "meaning:b": "속도", BULK: ["meaning:a", "meaning:b"]}, "questions": []}
    answers, _, _ = merge_answers(_State({"meaning:a": "습도"}), before)
    assert answers[BULK] == ["meaning:b"]


def test_only_columns_that_were_on_screen_count_as_seen():
    options = [{"value": "__none__"}, *({"value": f"c{i}"} for i in range(20))]
    before = {"answers": {}, "questions": [{"id": "future_cols", "options": options, "suspects": 14}]}
    answers, _, _ = merge_answers(_State({"future_cols": ["__none__"]}), before)
    assert answers[SHOWN] == [f"c{i}" for i in range(14)]
    q = {"id": "future_cols", "by": "person", "answer": ["__none__"], "options": options[::-1], "shown": answers[SHOWN]}
    assert set(cl.list_known_in_advance(q)) == set(answers[SHOWN])


def test_a_column_freed_from_privacy_is_asked_for_its_meaning_next():
    df = _table()
    df["mgr_nm"] = np.random.default_rng(0).choice(["Kevin", "Laura", "James", "Susan"], len(df))
    d = diagnose_table(df, {}, target="불량여부", pii={"mgr_nm": "이름"}, guesses={"mgr_nm": "담당 라인"},
                 answers={"pii:mgr_nm": "keep"})  # fmt: skip
    assert _question(d, "meaning:mgr_nm") and _cell(d, "pii", "mgr_nm")["v"] == "ok"


# ── 검토에서 찾은 구멍 ─────────────────────────────────────────
def test_features_named_like_statistics_are_asked_about_not_rejected():
    rng = np.random.default_rng(0)
    heat = rng.normal(70, 5, (300, 30))
    df = pd.DataFrame({"로트": [f"L{i}가" for i in range(300)], "temp_min": heat.min(1), "temp_mean": heat.mean(1),
                       "temp_max": heat.max(1), "temp_std": heat.std(1),
                       "defect_count": rng.poisson(3, 300)})  # fmt: skip
    d = diagnose_table(df, {}, target="defect_count")
    assert d["verdict"]["level"] == "hold" and _question(d, "summary_table")
    assert (
        diagnose_table(df, {}, target="defect_count", answers={"summary_table": "records"})["verdict"]["level"]
        != "reject"
    )


_PEAKS = ["Ama Dablam", "Cho Oyu", "Island Peak", "Mount Everest"]
_STREETS = ["서울 강남구 역삼동 12-3", "부산 해운대구 우동 7", "대구 중구 동인동 5"]


@pytest.mark.parametrize(
    ("values", "kind", "meaning", "asked"),
    [
        (["Kevin", "Laura", "James", "Susan"], "이름", "담당 구역", False),
        (_PEAKS, "이름", "봉우리 이름", False),  # 무엇의 이름인지 모를 뿐 사람이라고 하지 않았다
        (["Kevin", "Laura", "James", "Susan"], "이름", "고객 이름", True),
        (_STREETS, "주소", "고객 집 주소", True),
        (_STREETS, "주소", "매장 구역", False),
        (_STREETS, "주소", "배송지", True),
    ],
)
def test_not_personal_is_kept_or_asked_again_but_never_silently_dropped(values, kind, meaning, asked):
    df = _table()
    df["who"] = np.random.default_rng(0).choice(values, len(df))
    how = {"target": "불량여부", "pii": {"who": kind}, "guesses": {"who": "짐작한 뜻"}}
    first = diagnose_table(df, {}, answers={"pii:who": "keep"}, **how)
    first["understood"] = {"columns": {"who": {"meaning": "짐작한 뜻", "state": "guess"}}}
    answers, _, _ = merge_answers(_State({"meaning:who": meaning}), first)
    again = list_answers_to_ask_again(first, answers)
    d = diagnose_table(df, {}, answers=answers, ask_again=again, **how)
    assert bool(again) == asked and ("who" in d["inputs"]) != asked
    if asked:
        q = _question(d, "pii:who")
        assert q["blocking"] and q["answer"] is None and q["default"] is None and d["verdict"]["level"] == "hold"
        d = diagnose_table(df, {}, answers={**answers, "pii:who": "keep"}, **how)
        assert "who" in d["inputs"]


@pytest.mark.parametrize(("name", "guess"), [("state_fips", "주 코드"), ("inc", "월 소득")])
def test_a_word_that_may_or_may_not_be_time_is_asked(name, guess):
    out, plan = _concluded(name, guess)
    assert out["column"] is None and out["sorted"] and not plan


@pytest.mark.parametrize("said", ["sorted", "unknown"])
def test_one_answer_about_time_order_does_not_close_the_other_columns(said):
    df = _sorted_by("구간값")
    df["묶음값"] = df["구간값"] // 2 + 3
    how = {"target": "불량여부", "ask_when": True}
    d = diagnose_table(df, {}, answers={"row_date:구간값": said}, **how)
    assert _question(d, "row_date:묶음값")["answer"] is None and d["answers"]["row_date:구간값"] == said
    d = diagnose_table(df, {}, answers={"row_date:구간값": said}, guesses={"묶음값": "측정 주차"}, **how)
    assert d["plan"]["time_column"] == "묶음값" and d["answers"]["row_date:구간값"] == said


def test_the_answer_about_time_order_outlives_a_new_meaning():
    df = _sorted_by("구간값")
    d = diagnose_table(df, {}, target="불량여부", ask_when=True,
                 answers={"row_date:구간값": "time", "meaning:구간값": "구간 번호"})  # fmt: skip
    assert d["plan"]["time_column"] == "구간값" and d["answers"]["row_date:구간값"] == "time"


@pytest.mark.parametrize("ordered", [True, False])  # 맞힐 값이 날짜를 따라 이어지면 계산이 먼저 그 날짜를 고른다
def test_the_chosen_date_outlives_the_doubt(ordered):
    df = _table()
    days = pd.date_range("2024-01-01", periods=len(df))
    df["점검일"], df["보고일"] = days.astype(str), (days + pd.Timedelta(days=3)).astype(str)
    if not ordered:
        df["불량여부"] = np.random.default_rng(1).permutation(df["불량여부"].to_numpy())
    d = diagnose_table(df, {}, target="불량여부", ask_when=True, answers={"row_date": "보고일"})
    assert d["plan"]["time_column"] == "보고일" and d["answers"]["row_date"] == "보고일"


def test_not_knowing_about_a_filled_value_never_blanks_it():
    df = _table(600)
    df.loc[df.index[::5], "온도"] = round(float(df["온도"].mean()), 4)
    qid = f"code:온도={df['온도'].iloc[0]:.15g}"
    d = diagnose_table(df, {}, target="불량여부", answers={qid: "keep"})
    assert not d["plan"]["missing_codes"] and _cell(d, "hidden_missing", "온도")["v"] == "unknown"
    assert any("모름" in a for a in d["assumptions"])
