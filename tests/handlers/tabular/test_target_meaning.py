"""pipelines.tabular_ml.diagnosis.target_meaning — 정답의 뜻을 묻고, 답대로 바꾼 정답을 진단과 학습이 똑같이 본다."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.diagnosis_tools import DiagnosisTools
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.diagnosis_report import TARGET
from pipelines.tabular_ml.diagnosis.target_meaning import (
    apply_target_rule,
    find_cut_points,
    find_tags,
    group_same_words,
    is_maybe_few_kinds,
)
from tools.table_reader import read_table

N = 1200
G = np.random.default_rng(0)
A, B = G.normal(40, 8, N), G.gamma(3, 40, N)
Z = (A - 40) / 8 + B / 60 - 2 + G.normal(0, 1, N)


def _run(y, answers=None, name="답"):
    df = pd.DataFrame({"나이": A.round(1), "금액": B.round(2), "지역": G.choice(list("가나다"), N), name: y})
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    return table, info, diagnose_table(table, info, target=name, answers=answers or {})


def _asked(r, blocking=True):
    return [
        q["id"]
        for q in r["questions"]
        if q["phase"] == TARGET and q["blocking"] == blocking and q["id"] != "independent"
    ]


def _learned(table, info, r):
    return apply_plan(table, info, r["plan"])[r["plan"]["target"]]


def _kinds(*args):
    return set(_learned(*args))


def test_blank_may_mean_no():
    y = np.where(Z > 0.5, "Y", "")
    table, info, r = _run(y)
    assert _asked(r) == ["target_blank"] and "답" in r["target_options"]
    table, info, r = _run(y, {"target_blank": "no"})
    assert (
        r["verdict"]["level"] != "hold" and _kinds(table, info, r) == {"Y", "N"} and len(_learned(table, info, r)) == N
    )
    _, _, r = _run(y, {"target_blank": "drop"})
    assert r["stopped_by_answer"]  # 남는 종류가 하나뿐이다


def test_date_or_blank_becomes_written_or_not():
    y = [f"2024-{i % 12 + 1:02d}-{i % 28 + 1:02d}" if z > 0.5 else "" for i, z in enumerate(Z)]
    table, info, r = _run(y, {"target_blank": "no"}, "해지일")
    assert r["target"]["type"] == "classification" and _kinds(table, info, r) == {"적혀 있음", "비어 있음"}


def test_amount_stays_a_number_when_blank_means_zero():
    y = np.where(G.random(N) < 0.1, np.nan, (Z * 30 + 200).round(1))
    _, _, r = _run(y)
    assert _asked(r) == ["target_blank"]
    table, info, r = _run(y, {"target_blank": "zero"})
    got = _learned(table, info, r)
    assert r["target"]["type"] == "regression" and pd.api.types.is_float_dtype(got) and (got == 0).sum() > 50
    table, info, r = _run(y, {"target_blank": "drop"})
    assert len(_learned(table, info, r)) == int(np.isfinite(y).sum())


@pytest.mark.parametrize(("name", "blocks"), [("방문횟수", True), ("만족도", False), ("label", False)])
def test_few_numbers_kind_or_amount(name, blocks):
    y = np.clip(np.round(Z + 3), 0, 6).astype(int)
    _, _, r = _run(y, name=name)
    assert (_asked(r) == ["target_kind"]) is blocks and "target_kind" in _asked(r, blocks)
    table, info, r = _run(y, {"target_kind": "bins"}, name)
    assert r["verdict"]["level"] != "hold" and 2 <= len(_kinds(table, info, r)) <= 3
    _, _, r = _run(y, {"target_kind": "regression"}, name)
    assert not r["stopped_by_answer"] and r["target"]["type"] == "regression"  # 몇 가지뿐이어도 숫자 그대로 배운다


def test_yes_no_and_amounts_are_not_asked():
    for y, kind in (((Z > 0).astype(int), "classification"), ((Z * 30 + 200).round(1), "regression")):
        _, _, r = _run(y)
        assert _asked(r) == [] and r["target"]["type"] == kind


def test_several_answers_in_one_cell():
    words = ["골프", "여행", "독서"]
    y = [";".join(np.random.default_rng(i).choice(words, 1 + i % 3, replace=False)) for i in range(N)]
    _, _, r = _run(y)
    assert _asked(r) == ["target_tags"]
    table, info, r = _run(y, {"target_tags": "has:1"})
    assert len(_kinds(table, info, r)) == 2
    assert _run(y, {"target_tags": "stop"})[2]["stopped_by_answer"]


def test_what_is_not_a_list_of_answers():
    assert find_tags(pd.Series(["A/S", "N/A급", "정상"] * 50)) is None
    assert find_tags(pd.Series(["서울, 강남", "서울, 마포", "부산, 사하"] * 50)) is None


def test_spelling_groups():
    assert group_same_words(["Y", "N", "yes", "예", "No"]) == [["Y", "yes", "예"], ["N", "No"]]
    assert group_same_words(["A", "A-", "B"]) == []
    assert group_same_words(["High", "high ", "Low"]) == [["High", "high "]]
    table, info, r = _run(
        np.where(Z > 0, G.choice(["Y", "yes"], N, p=[0.8, 0.2]), G.choice(["N", "n"], N, p=[0.8, 0.2]))
    )
    assert _asked(r, blocking=False) == ["target_spelling"] and _kinds(table, info, r) == {"Y", "N"}


def test_too_many_kinds_and_too_few_rows():
    y = [f"p{int(v)}" for v in np.abs(Z * 14).round()]
    _, _, r = _run(y)
    assert _asked(r) == ["target_many"]
    table, info, r = _run(y, {"target_many": "top"})
    assert len(_kinds(table, info, r)) <= 20 and "기타" in _kinds(table, info, r)
    y = np.where(np.arange(N) < 3, "VVIP", np.where(Z > 0, "A", "B"))
    _, _, r = _run(y)
    assert _asked(r) == ["rare"]
    table, info, r = _run(y, {"rare": "drop"})
    assert _kinds(table, info, r) == {"A", "B"}


def test_rows_dropped_from_number_kinds_keep_numbers():
    y = np.where(np.arange(N) < 3, 9, (Z > 0).astype(int))
    table, info, r = _run(y, {"rare": "drop", "target_kind": "classification"})
    assert pd.api.types.is_integer_dtype(_learned(table, info, r)) and _kinds(table, info, r) == {0, 1}


def test_names_not_in_the_rule_stay_and_none_is_dropped():
    rule = {"column": "y", "values": {"a": "가", "b": None}, "text": True}
    got = apply_target_rule(pd.Series(["a", "b", "c", np.nan]), rule)
    assert got.tolist()[0] == "가" and got.tolist()[2] == "c" and got.isna().tolist() == [False, True, False, True]


def test_cut_points_need_enough_rows():
    assert find_cut_points(pd.Series([0] * 600 + [1] * 5)) == {}
    assert len(find_cut_points(pd.Series(list(range(6)) * 100))) == 3


def test_agent_tools_see_the_same_answer_as_training():
    from ada.security.pii_masking import Masker

    table, info, r = _run(np.where(Z > 0.5, "Y", ""), {"target_blank": "no"})
    kit = DiagnosisTools(table, info, r, Masker({}))
    assert kit.work["답"].tolist() == _learned(table, info, r).tolist()
    assert kit.check_target("답")["problem"] is None


def test_notices():
    codes = lambda r: {f["code"] for f in r["findings"]}  # noqa: E731
    assert "ratio" in codes(_run((1 / (1 + np.exp(-Z))).round(3))[2])
    assert "imbalance" in codes(_run((G.random(N) < 0.04).astype(int))[2])
    assert "ordered" in codes(_run(pd.cut(Z, 3, labels=["하", "중", "상"]).astype(str))[2])
    assert "capped" in codes(_run(np.minimum((Z * 30 + 200).round(1), 230))[2])


def test_nine_next_to_yes_and_no_may_mean_unknown():
    y = np.where(np.random.default_rng(2).random(N) < 0.12, 9, (Z > 0).astype(int))
    _, _, r = _run(y)
    assert "code:답=9" in [q["id"] for q in r["questions"] if q["blocking"] and q["answer"] is None]
    table, info, r = _run(y, {"code:답=9": "missing"})
    assert _asked(r) == [] and _kinds(table, info, r) == {0, 1}
    _, _, r = _run(y, {"code:답=9": "real"})
    assert _asked(r) == ["target_kind"]
    _, _, r = _run(np.where(Z > 1, 3, np.where(Z > 0, 2, 1)))  # 1·2·3 은 무응답 표시가 아니다
    assert not [q for q in r["questions"] if q["id"].startswith("code:")]


def test_too_few_kinds_left_after_splitting():
    few = pd.Series([*list(range(19)) * 60, 19, 20, 21])  # 한 번만 나온 값 셋 가운데 둘이 빠지면 20가지가 된다
    assert is_maybe_few_kinds(few)
    assert not is_maybe_few_kinds(pd.Series(list(range(22)) * 60))
    assert is_maybe_few_kinds(pd.Series(list(range(20)) * 60))


def test_counts_that_never_reach_zero():
    y = 1 + np.random.default_rng(4).poisson(np.exp(1.2 + 0.4 * Z))
    _, _, r = _run(y)
    assert "count" in {f["code"] for f in r["findings"]}


def test_a_cleaned_column_is_measured_again():
    """무응답 표시를 빈칸으로 바꾼 뒤에는, 바꾸기 전에 잰 점수와 새는 열을 다시 쓰지 않는다."""
    rng = np.random.default_rng(0)
    price = rng.normal(100, 20, 1000).round(2)
    copied = np.where(rng.random(1000) < 0.1, -999.0, price * 2)
    df = pd.DataFrame({"size": rng.normal(50, 9, 1000).round(1), "fee": copied, "price": price})
    memo: dict = {}
    before = diagnose_table(df, {}, target="price", memo=memo)
    answers = {q["id"]: "missing" for q in before["questions"] if q["id"].startswith("code:fee")}
    assert answers
    after = diagnose_table(df, {}, target="price", answers=answers, memo=memo)
    fresh = diagnose_table(df, {}, target="price", answers=answers)
    assert after["target"] == fresh["target"] and after["questions"] == fresh["questions"]
    assert after["target"]["scores"]["fee"] > before["target"]["scores"]["fee"]
