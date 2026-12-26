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
from pipelines.tabular_ml.diagnosis.column_rename import ascii_name, build_rename, original, renamed
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose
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
    assert ascii_name(name) == new


def test_korean_names_take_the_ai_english_and_never_keep_spaces_or_capitals():
    english = {"외래환자수": "Outpatient Count", "낙찰가_만원": "bid price 10k won"}
    out = build_rename(["외래환자수", "낙찰가_만원", "이름없는열"], english)
    assert out == {"외래환자수": "outpatient_count", "낙찰가_만원": "bid_price_10k_won", "이름없는열": "col_3"}


def test_names_that_end_up_the_same_get_numbers():
    out = build_rename(["Name", "name", "NAME "])
    assert list(out.values()) == ["name", "name_2", "name_3"]
    assert all(v == v.lower() and " " not in v for v in out.values())


def test_renamed_and_original_go_both_ways():
    plan = {"rename": {"외래환자수": "outpatient_count"}}
    assert renamed(plan, "외래환자수") == "outpatient_count"
    assert original(plan, "outpatient_count") == "외래환자수"
    assert renamed(plan, "없는열") == "없는열" and renamed({}, "x") == "x" and renamed(plan, None) is None


def test_the_analysis_table_has_the_new_names_and_the_target_follows():
    g = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame(
        {"Pclass": g.integers(1, 4, n), "운임 금액": g.normal(30, 9, n).round(2), "Survived": g.integers(0, 2, n)}
    )
    r = diagnose(df, {}, target="Survived")
    plan = {**r["plan"], "rename": build_rename(df.columns, {"운임 금액": "fare_amount"})}
    out = apply_plan(df, {}, plan)
    assert list(out.columns) == ["pclass", "fare_amount", "survived"]
    assert out["fare_amount"].tolist() == df["운임 금액"].tolist()  # 값은 그대로, 이름만
    assert renamed(plan, plan["target"]) == "survived"
    state = SimpleNamespace(target_column="survived", category_extras={"tabular": {"diagnosis": {**r, "plan": plan}}})
    assert facts_from_diagnosis(out, state)["task"] == r["target"]["type"]  # 바뀐 이름으로도 1단계 판정을 이어 받는다


def test_personal_columns_stay_hidden_after_renaming():
    plan = {"rename": {"전화번호": "phone_number", "나이": "age"}}
    masker = Masker({renamed(plan, c): kind for c, kind in {"전화번호": "phone"}.items()})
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
        "외래환자수": "col_2",
    }
