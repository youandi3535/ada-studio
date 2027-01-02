"""AI 가 짐작한 열의 뜻을 사람에게 확인받는지 — 묻는 열 고르기, 짐작을 보이는 질문, 답이 뒤의 판정에 쓰이는지."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ada.core.state import PipelineState
from ada.security.pii_masking import find_pii_columns
from agents.data_diagnosis.ai_report import columns_to_confirm
from agents.data_diagnosis.column_meanings import _read_item, apply_corrections, apply_person_answers
from agents.data_diagnosis.own_decisions import decide_questions, next_questions
from agents.data_diagnosis.person_answers import keep_valid_decisions, list_changed_meanings, merge_answers
from pipelines.tabular_ml.diagnosis import check_ledger
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.meaning_questions import MAX_CONFIRM, spread_group_meanings
from pipelines.tabular_ml.diagnosis.plain_names import name_tells
from tools.person_notes import PersonNotes

N = 400


@pytest.fixture
def df():
    rng = np.random.default_rng(3)
    age = rng.integers(20, 75, N).astype(float)
    age[[5, 9]] = 300
    fail = np.where(rng.normal(size=N) + age / 60 > 0.9, 1, 0)
    return pd.DataFrame(
        {
            "drv_age": age,
            "region": rng.choice(["서울", "부산", "대구"], N),
            "lcn": [f"{11 + i % 17}-{i % 90 + 10}-{100000 + i * 7}-{i % 90 + 10}" for i in range(N)],
            "fail_14d": fail,
        }
    )


GUESSES = {"drv_age": "운전자 나이", "region": "거주 지역", "fail_14d": "지난 14일 안의 고장 여부"}
AGE = {"drv_age": {"guess": "운전자 나이", "family": []}}


def run(df, answers=None, **kw):
    kw.setdefault("target", "fail_14d")
    return diagnose_table(df, {}, answers=answers or {}, pii=find_pii_columns(df[["drv_age", "region"]]), **kw)


def ask(r, qid):
    return next((q for q in r["questions"] if q["id"] == qid), None)


def read(name, meaning, kind="amount", source="values", **fact):
    fact = {"name": name, "kind": "number", "n_unique": 60, "role": "input", "top": [], **fact}
    said = {"meaning": meaning, "type": kind, "from": source}
    return _read_item(said, [name], {name: fact}, set(), PersonNotes())[name]


@pytest.mark.parametrize(
    ("name", "meaning", "asked"),
    [
        ("drv_age", "운전자 나이", True), ("ncb_yrs", "무사고 할인 기간", True), ("EXC_F", "기준 초과 여부", True),
        ("fail_14d", "최근 14일 안의 고장 여부", True), ("고객센터문의_3m", "최근 3개월 문의 횟수", True),
        ("region", "거주 지역", False), ("나이", "회원의 나이", False), ("배정건수", "배정받은 주문 수량", False),
        ("cement_kg_m3", "시멘트 함량", False), ("역거리(m)", "역까지의 거리", False), ("rain_mm", "강수량", False),
    ],
)  # fmt: skip
def test_only_names_that_do_not_tell_are_confirmed(name, meaning, asked):
    assert read(name, meaning)["ask"] is asked


def test_misfit_is_confirmed_but_unused_columns_are_not():
    assert read("성별", "성별", "yesno", n_unique=60)["ask"]  # 둘 중 하나라는데 값이 60가지다
    assert not read("pol_id", "증권 번호", role="id")["ask"]
    assert not read("drv_nm", "운전자 이름", pii="이름")["ask"]


def test_question_shows_the_guess_and_only_the_person_can_answer(df):
    r = run(df, guesses=GUESSES, confirm=AGE)
    q = ask(r, "meaning:drv_age")
    assert "문맥상 '운전자 나이' 일 가능성이 높습니다. 맞습니까?" in q["title"] and "다른 뜻이 있으면" in q["why"]
    assert [(o["value"], o["label"]) for o in q["options"]] == [("운전자 나이", "맞습니다")]
    assert q["blocking"] and q["for_person"] and q["answer"] is None and r["verdict"]["level"] == "hold"
    assert ask(r, "meaning:region") is None


async def test_ai_never_closes_it_and_the_investigation_goes_on(df):
    r = run(df, guesses=GUESSES, confirm=AGE, unsure=["region"])
    asked = {"meaning:drv_age", "meaning:region"}
    assert not asked & {q["id"] for q in next_questions(r, {}, before=True, target_set=True)}
    later = [q for q in next_questions(r, {}, before=False, target_set=True) if q["id"] in asked]
    assert len(later) == 2

    async def never(*_):
        raise AssertionError("AI 에게 묻지 않는다")

    out = await decide_questions(never, r, later, None, "")
    assert all(d["value"] is None for d in out.values())


def test_agreeing_uses_the_meaning_in_later_checks(df):
    r = run(df, {"meaning:drv_age": "운전자 나이"}, guesses=GUESSES, confirm=AGE)
    assert r["plan"]["meanings"] == {"drv_age": "운전자 나이"}
    assert "300" in ask(r, "range:drv_age")["why"]


def test_blank_keeps_the_guess_and_says_so(df):
    r = run(df, {"meaning:drv_age": "unknown"}, guesses=GUESSES, confirm=AGE)
    assert any("확인받지 못한 열(drv_age)" in a for a in r["assumptions"])
    assert not any("뜻을 모르는 열" in a for a in r["assumptions"])


def test_guess_that_would_be_personal_is_asked_and_dropped_when_right(df):
    guesses = {**GUESSES, "lcn": "운전면허번호"}
    r = run(df, guesses=guesses)
    q = ask(r, "meaning:lcn")
    assert q and "개인정보일 수 있어" in q["reason"] and str(df["lcn"][0]) not in q["reason"]
    assert "lcn" in run(df, {"meaning:lcn": "운전면허번호"}, guesses=guesses)["pii"]


def test_told_meaning_replaces_the_guess():
    known = {"columns": {"a": {**read("drv_age", "운전자 나이"), "unit": "살"}, "b": read("EXC_F", "초과 여부")}}
    out = apply_person_answers(known, {"meaning:a": "운전자 나이 (살)", "meaning:b": "초과 횟수"})["columns"]
    assert (out["a"]["state"], out["a"]["basis"], out["a"]["unit"], out["a"]["type"]) == (
        "sure",
        "person",
        "살",
        "amount",
    )
    assert (out["b"]["meaning"], out["b"]["type"], out["b"]["ask"]) == ("초과 횟수", "", False)
    # 답한 열도 원래 짐작과 함께 남긴다 — 다시 열었을 때 사람의 답을 AI 의 짐작처럼 보이지 않게
    assert {c: k["guess"] for c, k in columns_to_confirm({"columns": out}).items()} == {
        "a": "운전자 나이 (살)", "b": "초과 여부",
    }  # fmt: skip


def test_only_a_different_meaning_is_judged_again():
    previous = {
        "answers": {},
        "understood": {"columns": {"a": {"meaning": "나이", "unit": "살"}, "b": {"meaning": "수"}}},
    }
    said = {"meaning:a": "나이 (살)", "meaning:b": "unknown", "sheet": "x"}
    assert list_changed_meanings(previous, said) == []
    assert list_changed_meanings(previous, {**said, "meaning:b": "점수"}) == ["b"]


def test_ledger_does_not_call_an_unconfirmed_column_fine(df):
    r = run(df, guesses=GUESSES)
    cells = lambda open_: {  # noqa: E731
        c["p"]: c
        for c in check_ledger.record_ai_views(
            r["ledger"], meanings={"region": {"meaning": "지역", "sure": False, "open": open_}}, scan={},
            shortened_steps=[], skipped_steps=[],
        )["cells"]
        if c["col"] == "region"
    }  # fmt: skip
    assert cells(False)["hidden_missing"]["v"] == "ok"
    assert cells(True)["hidden_missing"]["v"] == "unknown" and "확인되지 않아" in cells(True)["hidden_missing"]["why"]


# ── 검증에서 찾은 구멍 ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    "veh_age cap_kw acq_source rev_adj pos_rate int_rate res_time occ_rate disc_amt prem_amt util_rate exp_date "
    "los_day ret_rate term_mon cons_kwh var_cost Q_IN status lead charges discharge temp balance hr_rest ft_employee "
    "sec_deposit avg_hr".split(),
)
def test_abbreviations_are_never_called_clear(name):
    assert not name_tells(name, "무엇이든")


@pytest.mark.parametrize(
    ("name", "meaning"),
    [
        ("price_usd", "가격"), ("monthly_income", "월 소득"), ("MonthlyCharges", "월 청구 요금"), ("rain_mm", "강수량"),
        ("order_date", "주문일"), ("heart_rate_bpm", "분당 심박수"), ("city", "도시"), ("interest_rate", "이자율"),
        ("lead_time", "준비에 걸리는 시간"), ("price_per_sqft", "제곱피트당 가격"), ("BMI", "체질량 지수"),
    ],
)  # fmt: skip
def test_everyday_names_are_clear(name, meaning):
    assert name_tells(name, meaning)


def test_hangul_abbreviation_is_not_clear():
    assert not name_tells("평잔", "평균 잔액") and name_tells("연체일수", "연체 일수")


def _group():
    names = ["vib1", "vib2", "vib3"]
    facts = {c: {"name": c, "kind": "number", "n_unique": 60, "role": "input", "top": []} for c in names}
    said = {"meaning": "진동", "type": "amount", "from": "values"}
    return _read_item(said, names, facts, set(), PersonNotes())


def test_one_answer_covers_a_numbered_group():
    known = {"columns": _group()}
    assert list(columns_to_confirm(known)) == ["vib1"]  # 묶음은 한 번만 묻는다
    assert all(k["open"] for k in known["columns"].values())
    out = apply_person_answers(known, {"meaning:vib1": "전압"})["columns"]
    assert {k["meaning"] for k in out.values()} == {"전압"} and not any(k["open"] for k in out.values())
    assert list_changed_meanings({"understood": known}, {"meaning:vib1": "전압"}) == ["vib1", "vib2", "vib3"]


def test_withdrawn_answer_returns_to_a_guess():
    known = {"columns": {"a": read("drv_age", "운전자 나이")}}
    told = apply_person_answers(known, {"meaning:a": "운전 경력"})
    back = apply_person_answers(told, {})["columns"]["a"]
    assert (back["meaning"], back["state"], back["ask"]) == ("운전자 나이", "guess", True)


def test_unused_column_is_not_asked_but_stays_open():
    k = read("pol_id", "증권 번호", role="id")
    assert not k["ask"] and k["open"]


def test_guesses_over_the_cap_are_disclosed():
    rng = np.random.default_rng(1)
    names = [f"q{chr(97 + i // 26)}{chr(97 + i % 26)}x" for i in range(MAX_CONFIRM + 5)]
    df = pd.DataFrame({c: rng.normal(size=N) for c in names} | {"y": rng.integers(0, 2, N)})
    r = diagnose_table(df, {}, answers={}, pii={}, target="y", confirm={c: {"guess": f"측정값 {c}"} for c in names})
    assert sum(q["group"] == "meaning" for q in r["questions"]) == MAX_CONFIRM
    assert any("뜻을 확인받지 못한 열" in a for a in r["assumptions"])


def test_personal_guess_stays_out_until_the_person_says(df):
    df["cnm"] = [f"mk{i % 40}" for i in range(N)]  # 값만 보아서는 이름인지 알 수 없다
    guesses = {**GUESSES, "cnm": "고객 이름"}
    for answers in ({}, {"meaning:cnm": "unknown"}):
        r = run(df, answers, guesses=guesses)
        assert "cnm" in r["pii"] and "cnm" not in r["inputs"]
        assert any("개인정보로 짐작한 열(cnm)" in a for a in r["assumptions"])
    assert "mk1" not in ask(run(df, guesses=guesses), "meaning:cnm")["reason"]
    told = run(df, {"meaning:cnm": "시험 기계 종류"}, guesses=guesses)
    assert "cnm" not in told["pii"] and "cnm" in told["inputs"]


def _state(answers):
    return PipelineState(
        job_id="t", file_id="f", category="tabular", target_column="y",
        gate_responses={"G1": {"user_choice": {"answers": answers}}},
    )  # fmt: skip


def test_new_meaning_drops_what_the_old_meaning_settled():
    previous = {
        "answers": {"range:drv_age=meaning": "keep", "code:drv_age=99": "keep", "range:drv_age_max": "keep"},
        "understood": {"columns": {"drv_age": read("drv_age", "운전자 나이")}}, "plan": {"target": "y"},
        "columns": [{"name": "y"}], "questions": [],
        "decided": {"leak:drv_age": {"value": "known"}, "leak:drv_age_max": {"value": "known"}},
    }  # fmt: skip
    answers, _, _ = merge_answers(_state({"meaning:drv_age": "운전 경력"}), previous)
    assert set(answers) - {"target"} == {"meaning:drv_age", "range:drv_age_max"}  # 이름이 비슷한 다른 열은 그대로
    assert list(keep_valid_decisions(previous, answers, target_changed=False)) == ["leak:drv_age_max"]


def test_repeating_the_same_meaning_is_not_asked_again():
    known = {"columns": {"region": {**read("region", "거주 지역"), "state": "sure"}}, "about": {}}
    out = apply_corrections(known, {"region": "거주  지역"})
    assert out["columns"]["region"]["state"] == "sure"


def test_ledger_marks_answered_meaning_as_checked_not_as_a_problem(df):
    def cell(answers):
        r = run(df, answers, guesses=GUESSES, confirm=AGE)
        return next(c for c in r["ledger"]["cells"] if c["col"] == "drv_age" and c["p"] == "meaning")

    assert (cell({"meaning:drv_age": "운전자 나이"})["v"], cell({})["v"]) == ("ok", "unknown")
    assert cell({"meaning:drv_age": "unknown"})["v"] != "ok"


def _numbered(prefix, n=4, **over):
    names = [f"{prefix}_{i}" for i in range(1, n + 1)]
    base = {"kind": "number", "n_unique": 60, "role": "input", "top": []}
    return names, {c: {"name": c, **base, **over.get(c, {})} for c in names}


def test_group_is_asked_by_its_first_usable_column():
    names, facts = _numbered("vib", vib_1={"role": "constant", "n_unique": 1})
    out = _read_item({"meaning": "진동", "type": "amount", "from": "values"}, names, facts, set(), PersonNotes())
    assert [c for c in names if out[c]["ask"]] == ["vib_2"] and out["vib_2"]["family"] == names


def test_answer_for_a_group_reaches_every_rule():
    rng = np.random.default_rng(2)
    names = [f"mbr_{i}" for i in range(1, 5)]
    df = pd.DataFrame({c: [f"zk{v}" for v in rng.integers(0, 50, N)] for c in names} | {"y": rng.integers(0, 2, N)})
    kw = {"target": "y", "pii": {}, "guesses": {c: "설비 구분" for c in names},
          "confirm": {"mbr_1": {"guess": "설비 구분", "family": names}}}  # fmt: skip
    first = diagnose_table(df, {}, answers={}, **kw)
    assert [q["id"] for q in first["questions"] if q["group"] == "meaning"] == ["meaning:mbr_1"]
    told = diagnose_table(df, {}, answers={"meaning:mbr_1": "회원 이름"}, **kw)
    assert set(told["pii"]) == set(names) and not set(told["inputs"]) & set(names)
    assert [q["id"] for q in told["questions"] if q["group"] == "meaning"] == ["meaning:mbr_1"]


def test_number_in_the_answer_is_not_copied_to_the_group():
    confirm = {"vib_1": {"guess": "진동", "family": ["vib_1", "vib_2"]}}
    told = spread_group_meanings({"meaning:vib_1": "1번 베어링 온도"}, ["vib_1", "vib_2"], confirm)
    assert told == {"vib_1": "1번 베어링 온도", "vib_2": "베어링 온도"}
    alone = spread_group_meanings({"meaning:vib_1": "온도", "meaning:vib_2": "unknown"}, ["vib_1", "vib_2"], confirm)
    assert alone == {"vib_1": "온도"}  # 따로 답한 열에는 번지지 않는다


def test_target_is_never_blocked_by_a_guess(df):
    df["drv_res"] = np.random.default_rng(4).choice(["합격", "불합격", "보류"], N)
    r = run(df, {"meaning:drv_res": "unknown"}, target="drv_res", guesses={**GUESSES, "drv_res": "담당 기사 이름"})
    assert r["target"]["name"] == "drv_res" and "drv_res" not in r["pii"]
    assert any("맞힐 값(타겟)이라 빼지 않았습니다" in a for a in r["assumptions"])


@pytest.mark.parametrize("meaning", ["거주지 주소의 시도", "고객 이름 길이", "이메일 도메인"])
def test_a_harmless_part_of_personal_data_stays_usable(df, meaning):
    df["zz"] = [f"v{i % 9}" for i in range(N)]
    assert "zz" not in run(df, guesses={**GUESSES, "zz": meaning})["pii"]
    assert "zz" in run(df, {"meaning:zz": meaning}, guesses={**GUESSES, "zz": meaning})["inputs"]


def test_plain_name_is_not_asked_because_of_an_unknown_type_word():
    assert not read("age", "신청자의 나이", kind="number")["ask"] and read("age", "성별", kind="yesno")["ask"]


def test_hangul_unit_at_the_end_is_not_part_of_the_name():
    assert name_tells("결제금액_원", "결제 금액") and not name_tells("평잔_원", "평균 잔액")


NAMES = ["John Smith", "Emma Stone", "Li Wei", "Peter Hall", "Mary Jones"]


def _with(df, column, values):
    return df.assign(**{column: np.random.default_rng(4).choice(values, N)})


def test_real_names_stay_out_even_as_the_target(df):
    df, guesses = _with(df, "drv_res", NAMES), {**GUESSES, "drv_res": "담당 기사 이름"}
    r = run(df, {"meaning:drv_res": "unknown"}, target="drv_res", guesses=guesses)
    assert "drv_res" in r["pii"] and not any(n in str(r) for n in NAMES)


def test_only_the_chosen_target_is_released(df):
    df, guesses = _with(df, "drv_res", ["합격", "불합격", "보류"]), {**GUESSES, "drv_res": "담당 기사 이름"}
    r = run(df, {"meaning:drv_res": "unknown", "target": "fail_14d"}, suggested="drv_res", target=None, guesses=guesses)
    assert r["target"]["name"] == "fail_14d" and "drv_res" in r["pii"] and "drv_res" not in r["inputs"]


@pytest.mark.parametrize(
    ("meaning", "values"),
    [
        ("집 주소 시도", ["서울 강남구 역삼동", "부산 해운대구 우동", "대구 수성구 범어동"]),
        ("집 주소 시도", ["12 Baker Street", "7 Elm Road", "33 High Street"]),
        ("고객 이름 국가", NAMES),
        ("연락처 국가", ["+1 415 555 1000", "+1 415 555 2000", "+44 20 7946 0958"]),
    ],
)
def test_a_harmless_word_does_not_leak_whole_values(df, meaning, values):
    df = _with(df, "zz", values)
    for answers in ({}, {"meaning:zz": meaning}):
        r = run(df, answers, guesses={**GUESSES, "zz": meaning})
        assert "zz" in r["pii"] and "zz" not in r["inputs"]


def test_group_moves_on_when_the_first_column_is_just_a_counter(df):
    df["vib_1"], df["vib_2"] = np.arange(N) + 20.5, np.random.default_rng(5).normal(size=N)
    group = {"vib_1": {"guess": "진동", "family": ["vib_1", "vib_2"]}}
    assert ask(run(df, confirm=group), "meaning:vib_2") and not ask(run(df, confirm=group), "meaning:vib_1")
    assert run(df, {"meaning:vib_2": "온도"}, confirm=group)["plan"]["meanings"] == {"vib_1": "온도", "vib_2": "온도"}


@pytest.mark.parametrize("values", [["김씨", "이씨", "박씨"], ["Smith", "Brown", "Nakata"], ["민수", "서연", "지훈"]])
def test_target_values_are_hidden_until_the_meaning_is_confirmed(df, values):
    df, guesses, memo = _with(df, "drv_res", values), {**GUESSES, "drv_res": "담당 기사 이름"}, {}
    df.loc[[3, 4, 5], "drv_res"] = "Rossi"  # 드물게 나오는 이름도 가린다
    r = run(df, {"meaning:drv_res": "unknown"}, target="drv_res", guesses=guesses, memo=memo)
    shown = {k: v for k, v in r.items() if k != "plan"}  # 값을 읽는 규칙은 뒤 단계가 쓴다
    assert not any(v in str(shown) for v in [*values, "Rossi"])
    told = run(df, {"meaning:drv_res": "정비 결과"}, target="drv_res", guesses=guesses, memo=memo)
    assert values[0] in str(told["target"]["classes"])


@pytest.mark.parametrize(
    ("name", "wrong", "right"),
    [
        ("입고금액", "입고된 수량", "입고한 금액(원)"),
        ("불량률", "불량 개수", "불량 비율"),
        ("방문건수", "방문한 시간", "방문한 횟수"),
        ("접수일자", "접수한 곳", "접수한 날"),
        ("회원수", "회원의 나이", "회원의 인원"),
        ("수술횟수", "수술 날짜", "수술한 횟수"),
        ("건물수", "건물의 높이", "건물 개수"),
    ],
)
def test_the_kind_of_value_in_the_name_must_match_the_guess(name, wrong, right):
    assert not name_tells(name, wrong) and name_tells(name, right)
