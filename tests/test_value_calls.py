"""1단계는 값을 고치지 않고 판정만 넘긴다 — 그 판정을 AI 혼자, 근거 없이 내리지 않는지.

전처리가 값·행을 바꾸게 될 판정(plan["value_calls"])은 사람이 결과가 적힌 보기를 골랐거나, AI 가 직접 골랐고
계산이 받칠 때(흔한 무응답 표시 모양, 물리적으로 있을 수 없는 값)만 생긴다. 형식상 읽을 수 없는 값은 규칙으로.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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
