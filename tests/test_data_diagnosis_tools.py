"""agents.data_diagnosis.diagnosis_tools — 도구가 사실과 다른 빈 결과를 주지 않는지."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import Masker
from agents.data_diagnosis.diagnosis_tools import DiagnosisTools
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table


@pytest.fixture
def kit():
    g, n = np.random.default_rng(0), 1200
    churn = g.integers(0, 2, n)
    d = pd.DataFrame(
        {
            "tenure": g.integers(1, 60, n).astype(float),
            "city": g.choice(["서울", "부산"], n),
            "joined": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "fee": np.where((churn == 1) & (g.random(n) < 0.3), g.gamma(3, 10, n).round(1), 0.0),
            "churn": churn,
        }
    )
    d.loc[:4, "tenure"] = np.nan
    return DiagnosisTools(d, {}, diagnose_table(d, {}, target="churn"), Masker({}))


@pytest.mark.parametrize("value", [40, "40", 40.0, "40.0"])
def test_same_number_written_differently_finds_the_same_rows(kit, value):
    got = kit.show_rows(column="tenure", value=value)
    assert len(got["rows"]) == 5 and all(row["tenure"] == 40 for row in got["rows"])


def test_dates_texts_and_blanks_can_be_picked(kit):
    assert len(kit.show_rows(column="joined", value="2024-03-01")["rows"]) == 1
    assert kit.show_rows(column="city", value="서울")["rows"][0]["city"] == "서울"
    assert kit.show_rows(column="tenure", value="빈 값")["rows"][0]["tenure"] is None


def test_nothing_found_says_so_and_shows_real_values(kit):
    got = kit.show_rows(column="tenure", value=999)
    assert got["rows"] == [] and "0개" in got["note"] and "예:" in got["note"]
    assert len(kit.show_rows(column="city")["rows"]) == 5  # 값을 빠뜨리면 빈 목록이 아니라 앞 행을 준다


def test_check_leak_separates_the_zeros(kit):
    rows = {r["값"]: r for r in kit.check_leak("fee", "churn")["값별 정답"]}
    assert rows["0"]["행"] > 800
    assert all(r["정답 비율"] == {"1": 1.0} for k, r in rows.items() if k != "0") and len(rows) > 3


def test_question_about_the_target_is_turned_away(kit):
    assert "적지 않아도" in kit.note_doubt("churn", "meaning", "뜻")
    assert kit.questions == []


def test_late_columns_are_never_cut_by_the_question_limit(kit):
    for c in ("tenure", "city", "joined"):
        kit.note_doubt(c, "wrong", "이상")
    assert "의심을 적었습니다" in kit.note_doubt("fee", "late", "해지 뒤의 값")
    assert [q["doubt"] for q in kit.questions] == ["wrong"] * 3 + ["late"]
    with pytest.raises(ValueError, match="late"):
        kit.note_doubt("fee", "이상함", "x")


def test_odd_values_are_passed_on_only_when_they_exist(kit):
    with pytest.raises(ValueError, match="그런 값이 없습니다"):
        kit.note_doubt("tenure", "wrong", "있을 수 없는 값", values=[12345])
    kit.note_doubt("tenure", "wrong", "이상한 값", values=["40", 12345])
    assert kit.questions[-1]["values"] == [40.0]
    kit.note_doubt("city", "meaning", "무슨 뜻인지 모름", values=["서울"])
    assert kit.questions[-1]["values"] == []  # 값을 짚는 것은 '이상한 값'일 때만 뜻이 있다


def test_target_can_be_asked_only_about_odd_values(kit):
    assert "적지 않아도" in kit.note_doubt("churn", "wrong", "이상함")
    kit.note_doubt("churn", "wrong", "이상한 값", values=[1])
    assert kit.questions[-1]["column"] == "churn"
