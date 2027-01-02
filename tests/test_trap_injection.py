"""깨끗한 표에 함정을 하나씩 심어, 1단계 계산이 빠짐없이 짚는지와 깨끗한 표에서 헛짚지 않는지 잰다.

AI 없이 계산만 돈다(같은 입력이면 늘 같은 결과). 함정마다 '그 함정을 보고 생겨야 할 질문'과 '계산이 가리키는 답'을
확인한다. 깨끗한 표에서는 함정 질문이 하나도 생기지 않아야 한다(오경보 0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.own_decisions import _hand_over_risky_decisions
from pipelines.tabular_ml.diagnosis.copy_checks import find_twins
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.time_checks import find_time_order
from tools.table_reader import read_table

N = 600
TRAP_HEADS = ("total_rows", "hidden_totals", "code:", "unit:", "entity:", "blank_words", "range")


def _clean(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.normal(300, 60, N).round(1)
    return pd.DataFrame({
        "나이": rng.integers(20, 70, N),
        "소득": income,
        "지역": rng.choice(["서울", "부산", "대구", "광주"], N),
        "체중": rng.normal(65, 10, N).round(1),
        "가입일": pd.date_range("2025-01-01", periods=N, freq="h").strftime("%Y-%m-%d %H:%M"),
        "이탈": np.where(income + rng.normal(0, 60, N) > 300, "예", "아니오"),
    })  # fmt: skip


def _run(df: pd.DataFrame) -> dict:
    """사람이 올린 CSV 를 읽는 길 그대로 — 글자로 적힌 단위·표시는 읽기 단계에서 짚힌다."""
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    return diagnose_table(table, info, target="이탈")


def _asked(report: dict) -> dict[str, dict]:
    return {q["id"]: q for q in report["questions"]}


def _traps(report: dict) -> list[str]:
    return [q for q in _asked(report) if q.startswith(TRAP_HEADS)]


def test_clean_table_raises_no_trap_question():
    assert _traps(_run(_clean())) == []


def test_total_row_is_asked_and_calc_points_to_drop():
    df = _clean().astype({"소득": object})
    df.loc[len(df)] = ["", f"{df['소득'].astype(float).sum():.1f}", "합계", "", "", ""]
    q = _asked(_run(df)).get("total_rows")
    assert q is not None and q["calc"] == "drop"


def test_marker_value_is_asked():
    df = _clean()
    df.loc[df.sample(15, random_state=1).index, "나이"] = 999
    assert any(k.startswith("code:나이=999") for k in _asked(_run(df)))


def test_masked_card_number_is_an_entity_candidate():
    rng = np.random.default_rng(3)
    df = _clean()
    cards = [f"{rng.integers(4000, 5999)}-****-****-{rng.integers(1000, 9999)}" for _ in range(60)]
    df.insert(0, "card_mask", rng.choice(cards, N))
    assert "entity:card_mask" in _asked(_run(df))


def test_mixed_units_are_asked_and_dropping_them_needs_a_person():
    df = _clean().astype({"체중": object})
    df["체중"] = [f"{w}kg" if i % 3 else f"{w * 1000:.0f}g" for i, w in enumerate(_clean()["체중"])]
    r = _run(df)
    q = _asked(r).get("unit:체중")
    assert q is not None and "exclude" in q["changes"]
    out = _hand_over_risky_decisions({"unit:체중": {"value": "exclude", "why": "단위가 섞임"}}, r["questions"], r)
    assert out["unit:체중"]["value"] is None


def test_written_blank_word_is_asked():
    df = _clean()
    df.loc[df.sample(40, random_state=2).index, "지역"] = "미입력"
    assert "blank_words" in _asked(_run(df))


def test_twin_of_target_is_found():
    rng = np.random.default_rng(5)
    gen = pd.Series(rng.gamma(4, 50, N))
    df = pd.DataFrame({"gen": gen, "settle": gen * 142 + rng.normal(0, 30, N), "temp": rng.normal(15, 5, N)})
    pairs = find_twins(df, ["settle", "temp"] + ["gen"])
    assert any({"gen", "settle"} == {a, b} for a, b, _ in pairs)


def test_mostly_blank_later_date_is_not_the_time_order():
    df = _clean()
    y = df["이탈"]
    df["첫결제일"] = np.where(y == "예", "2025-03-01", None)
    df.loc[y == "예", "첫결제일"] = pd.date_range("2025-02-01", periods=int((y == "예").sum()), freq="h").strftime(
        "%Y-%m-%d"
    )
    order = find_time_order(df.drop(columns=["가입일"]), y, "classification")
    assert order["by"] != "첫결제일"


@pytest.mark.parametrize("trap", ["calc_differs", "calc_agrees"])
def test_ai_cannot_close_against_the_calculation(trap):
    df = _clean().astype({"소득": object})
    df.loc[len(df)] = ["", "999999.0", "합계", "", "", ""]
    r = _run(df)
    said = {"total_rows": {"value": "keep" if trap == "calc_differs" else "drop", "why": "AI 판단"}}
    out = _hand_over_risky_decisions(said, r["questions"], r)
    assert (out["total_rows"]["value"] is None) == (trap == "calc_differs")
