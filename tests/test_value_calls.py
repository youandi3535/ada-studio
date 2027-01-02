"""1단계는 값을 고치지 않고 판정만 넘긴다 — 그 판정을 AI 혼자, 근거 없이 내리지 않는지.

전처리가 값·행을 바꾸게 될 판정(plan["value_calls"])은 사람이 결과가 적힌 보기를 골랐거나, AI 가 직접 골랐고
계산이 받칠 때(흔한 무응답 표시 모양, 물리적으로 있을 수 없는 값)만 생긴다. 형식상 읽을 수 없는 값은 규칙으로.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.own_decisions import _hand_over_risky_decisions
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.diagnosis_report import UNKNOWN

N = 1000


@pytest.fixture
def messy():
    rng = np.random.default_rng(11)
    score = rng.integers(1, 6, N).astype(float)
    score[rng.choice(N, 20, replace=False)] = 99  # 흔한 무응답 표시 모양
    age = rng.integers(20, 70, N).astype(float)
    age[[1, 2, 3]] = [455, 210, -3]  # 있을 수 없는 나이
    level = rng.normal(5, 1, N).round(2).astype(object)
    level[rng.choice(N, 100, replace=False)] = "측정불가"  # 숫자 열에 글자가 10%
    income = rng.normal(300, 50, N).round(1)
    return pd.DataFrame({
        "소득": income, "만족도": score, "나이": age, "검사값": level,
        "결과": np.where(income + rng.normal(0, 60, N) > 300, "예", "아니오"),
    })  # fmt: skip


def _filled(report):
    """꼭 정할 질문을 모두 'AI 가 시간이 모자라 채운 안전한 답'으로."""
    qs = [q for q in report["questions"] if q["blocking"] and q["safe"] is not None]
    return {q["id"]: {"value": q["safe"], "why": "시간", "filled": "time"} for q in qs}


def test_filled_answers_never_make_a_value_call(messy):
    r = diagnose_table(messy, {}, target="결과")
    assert any(q["changes"] for q in r["questions"])
    decided = {
        k: d for k, d in _hand_over_risky_decisions(_filled(r), r["questions"], r).items() if d["value"] is not None
    }
    again = diagnose_table(messy, {}, decided=decided, target="결과")
    assert all(x["by"] == "rule" for x in again["plan"]["value_calls"]), again["plan"]["value_calls"]
    assert not again["plan"].get("missing_codes") and not again["plan"].get("valid_range")


def test_no_one_answering_makes_no_value_call(messy):
    r = diagnose_table(messy, {}, target="결과")
    assert all(x["by"] == "rule" for x in r["plan"]["value_calls"]), r["plan"]["value_calls"]


def test_unknown_option_says_what_happens(messy):
    """'모름'을 고르면 판정이 생기는 질문은 보기 글자에 결과가 적혀 있다 — 사람이 모르고 고르지 않게."""
    r = diagnose_table(messy, {}, target="결과")
    for q in r["questions"]:
        if UNKNOWN in q["changes"]:
            label = next(o["label"] for o in q["options"] if o["value"] == UNKNOWN)
            assert "—" in label and ("빈 값" in label or "뺍니다" in label), (q["id"], label)


def test_ai_call_needs_a_marker_shape_or_a_person(messy):
    r = diagnose_table(messy, {}, target="결과")
    marker = next(q for q in r["questions"] if q["id"].startswith("code:만족도"))
    assert marker["backed"]
    said = {marker["id"]: {"value": "missing", "why": "1~5 점수에 99 는 무응답"}}
    kept = _hand_over_risky_decisions(dict(said), r["questions"], r)
    assert kept[marker["id"]]["value"] == "missing"
    again = diagnose_table(messy, {}, decided=kept, target="결과")
    assert {"id": marker["id"], "answer": "missing", "by": "ai"} in again["plan"]["value_calls"]
    # 계산이 받치지 않는 값(표시 모양이 아님)을 AI 가 직접 빈 값으로 보자고 하면 사람에게
    plain = {**marker, "id": "code:형제수=8", "backed": False}
    out = _hand_over_risky_decisions({"code:형제수=8": {"value": "missing", "why": "많아 보임"}}, [plain], r)
    assert out["code:형제수=8"]["value"] is None


def test_target_values_are_always_judged_by_a_person(messy):
    r = diagnose_table(messy, {}, target="결과")
    q = {"id": "code:결과=99", "changes": ["missing"], "backed": True, "by_target": True}
    out = _hand_over_risky_decisions({"code:결과=99": {"value": "missing", "why": "표시"}}, [q], r)
    assert out["code:결과=99"]["value"] is None


@pytest.fixture
def dated():
    rng = np.random.default_rng(5)
    start = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 300, N), unit="D")
    end = start + pd.to_timedelta(rng.integers(10, 200, N), unit="D")
    end = end.where(np.arange(N) >= 30, start - pd.Timedelta(days=5))  # 30행은 끝이 시작보다 빠름
    spend = rng.normal(100, 20, N).round(1)
    return pd.DataFrame({
        "가입일": start.strftime("%Y-%m-%d"), "마지막접속일": end.strftime("%Y-%m-%d"), "사용액": spend,
        "해지": np.where(spend + rng.normal(0, 20, N) > 100, "예", "아니오"),
    })  # fmt: skip


def test_reversed_dates_are_judged_by_a_person_not_the_ai(dated):
    """날짜가 거꾸로인 행을 빈 값으로 두는 답은 값을 바꾸는 답이라, AI 가 직접 골라도 사람에게 넘어간다."""
    r = diagnose_table(dated, {}, target="해지")
    q = next(q for q in r["questions"] if q["id"].startswith("reversed:"))
    assert tuple(q["changes"]) == ("missing",)
    said = {q["id"]: {"value": "missing", "why": "잘못 적은 듯"}}
    assert _hand_over_risky_decisions(said, r["questions"], r)[q["id"]]["value"] is None
    by_person = diagnose_table(dated, {}, answers={q["id"]: "missing"}, target="해지")
    calls = [c for c in by_person["plan"]["value_calls"] if c["id"] == q["id"]]
    assert calls and calls[0]["by"] != "ai"
