"""1단계의 유일한 고침 — 모든 열 이름을 영어 소문자(띄어쓰기 없음)로 바꾼다."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import Masker
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.time_plan import Clock
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.column_rename import (
    build_rename,
    convert_to_new_name,
    convert_to_original_name,
    make_ascii_name,
)
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.facts_from_diagnosis import facts_from_diagnosis


@pytest.mark.parametrize(
    ("name", "new"),
    [
        ("Pclass", "pclass"),
        ("Ticket No", "ticket_no"),
        ("PassengerId", "passenger_id"),
        ("AGE", "age"),
        ("injSeverity", "inj_severity"),
        ("Price ($)", "price"),
        ("2019 sales", "c_2019_sales"),
        ("  survived  ", "survived"),
    ],
)
def test_english_names_become_lower_case_with_underscores(name, new):
    assert make_ascii_name(name) == new


def test_korean_names_take_the_ai_english_and_never_keep_spaces_or_capitals():
    english = {"외래환자수": "Outpatient Count", "낙찰가_만원": "bid price 10k won"}
    out = build_rename(["외래환자수", "낙찰가_만원", "이름없는열"], english)
    assert out == {
        "외래환자수": "outpatient_count",
        "낙찰가_만원": "bid_price_10k_won",
        "이름없는열": "ireumeopneunyeol",
    }


def test_names_that_end_up_the_same_get_numbers():
    out = build_rename(["Name", "name", "NAME "])
    assert list(out.values()) == ["name", "name_2", "name_3"]
    assert all(v == v.lower() and " " not in v for v in out.values())


def test_renamed_and_original_go_both_ways():
    plan = {"rename": {"외래환자수": "outpatient_count"}}
    assert convert_to_new_name(plan, "외래환자수") == "outpatient_count"
    assert convert_to_original_name(plan, "outpatient_count") == "외래환자수"
    assert (
        convert_to_new_name(plan, "없는열") == "없는열"
        and convert_to_new_name({}, "x") == "x"
        and convert_to_new_name(plan, None) is None
    )


def test_the_analysis_table_has_the_new_names_and_the_target_follows():
    g = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame(
        {"Pclass": g.integers(1, 4, n), "운임 금액": g.normal(30, 9, n).round(2), "Survived": g.integers(0, 2, n)}
    )
    r = diagnose_table(df, {}, target="Survived")
    plan = {**r["plan"], "rename": build_rename(df.columns, {"운임 금액": "fare_amount"})}
    out = apply_plan(df, {}, plan)
    assert list(out.columns) == ["pclass", "fare_amount", "survived"]
    assert out["fare_amount"].tolist() == df["운임 금액"].tolist()  # 값은 그대로, 이름만
    assert convert_to_new_name(plan, plan["target"]) == "survived"
    state = SimpleNamespace(target_column="survived", category_extras={"tabular": {"diagnosis": {**r, "plan": plan}}})
    assert facts_from_diagnosis(out, state)["task"] == r["target"]["type"]  # 바뀐 이름으로도 1단계 판정을 이어 받는다


def test_personal_columns_stay_hidden_after_renaming():
    plan = {"rename": {"전화번호": "phone_number", "나이": "age"}}
    masker = Masker({convert_to_new_name(plan, c): kind for c, kind in {"전화번호": "phone"}.items()})
    rows = masker.rows([{"phone_number": "010-1234-5678", "age": 31}])
    assert rows[0]["phone_number"] != "010-1234-5678" and rows[0]["age"] == 31


def test_the_agent_asks_ai_only_for_non_english_names_and_survives_a_failure():
    asked: list[str] = []

    async def ask(rules, question, max_tokens):
        asked.append(question)
        return {"외래환자수": "outpatient count"}

    async def broken(rules, question, max_tokens):
        raise RuntimeError("down")

    report = {
        "columns": [{"name": "Visit Date"}, {"name": "외래환자수"}],
        "plan": {"meanings": {"외래환자수": "외래 환자 수"}},
    }
    me = SimpleNamespace(_ask_model=ask, logger=SimpleNamespace(warning=lambda *a, **k: None), _clock=Clock())
    out = asyncio.run(DataDiagnosisAgent._english_names(me, report))
    assert out == {"Visit Date": "visit_date", "외래환자수": "outpatient_count"}
    assert len(asked) == 1 and "외래환자수: 외래 환자 수" in asked[0] and "Visit Date" not in asked[0]
    me._ask_model = broken
    assert asyncio.run(DataDiagnosisAgent._english_names(me, report)) == {
        "Visit Date": "visit_date",
        "외래환자수": "oeraehwanjasu",  # AI 가 옮기지 못하면 소리 나는 대로 — col_2 보다 무슨 열인지 안다
    }


def test_names_are_translated_before_topics_and_not_asked_again():
    asked: list[str] = []

    async def ask(rules, question, max_tokens):
        asked.append(question)
        return {"외래환자수": "outpatient count", "진료과": "department"}

    report = {
        "columns": [{"name": "외래환자수"}, {"name": "진료과"}],
        "plan": {"meanings": {"외래환자수": "외래 환자 수", "진료과": "진료 과목"}},
    }
    me = SimpleNamespace(_ask_model=ask, logger=SimpleNamespace(warning=lambda *a, **k: None), _clock=Clock())
    first = asyncio.run(DataDiagnosisAgent._english_names(me, report))
    assert asyncio.run(DataDiagnosisAgent._english_names(me, report, report["english"])) == first and len(asked) == 1
    report["plan"]["meanings"]["진료과"] = "검사 종류"  # 사람이 뜻을 고쳤다 — 그 열만 다시 옮긴다
    asyncio.run(DataDiagnosisAgent._english_names(me, report, report["english"]))
    assert len(asked) == 2 and "진료과" in asked[1] and "외래환자수" not in asked[1]


def test_names_answered_by_number_go_to_the_right_column_even_when_a_column_is_a_number():
    async def ask(rules, question, max_tokens):
        return {"1": "outpatient_count", "2": "department"}

    report = {"columns": [{"name": "외래환자수"}, {"name": "진료과"}, {"name": "2"}], "plan": {"meanings": {}}}
    me = SimpleNamespace(_ask_model=ask, logger=SimpleNamespace(warning=lambda *a, **k: None), _clock=Clock())
    out = asyncio.run(DataDiagnosisAgent._english_names(me, report))
    assert (out["외래환자수"], out["진료과"]) == ("outpatient_count", "department")
