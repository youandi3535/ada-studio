"""pipelines.tabular_ml.diagnosis.leak_checks — 정답이 새는 열 찾기와 사람에게 묻기."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.leak_checks import (
    find_filled_up_columns,
    find_formula,
    find_giveaway_value,
    find_pair,
    is_late_sounding,
    is_sibling_result,
    measure_same_order,
)


def _customers(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    a, b = g.normal(size=n), g.normal(size=n)
    d = pd.DataFrame({"tenure": (40 + 10 * a).round(1), "spend": (60 + 9 * b).round(2)})
    d["churn"] = (a + 0.8 * b + g.normal(0, 1.2, n) > 0.5).astype(int)
    return d


def _question(r, start):
    return next((q for q in r["questions"] if q["id"].startswith(start)), None)


def _level(r):
    return r["verdict"]["level"]


# ---------------------------------------------------------------------------
# 값 하나가 답을 드러내는 열
# ---------------------------------------------------------------------------
def test_value_written_only_after_the_result_is_asked():
    """해지한 사람에게만 위약금이 적힌다 — 0 이 대부분이라 점수는 낮다."""
    d, g = _customers(), np.random.default_rng(1)
    d["fee"] = np.where((d["churn"] == 1) & (g.random(len(d)) < 0.6), g.gamma(3, 10, len(d)).round(1), 0)
    r = diagnose_table(d, {}, target="churn")
    assert _level(r) == "hold" and _question(r, "leak:fee")["blocking"]


def test_the_same_shape_written_as_blanks_is_asked():
    d, g = _customers(), np.random.default_rng(1)
    d["fee"] = np.where((d["churn"] == 1) & (g.random(len(d)) < 0.6), g.gamma(3, 10, len(d)).round(1), np.nan)
    assert _question(diagnose_table(d, {}, target="churn"), "leak:fee")["blocking"]


def test_mostly_zero_column_unrelated_to_the_answer_is_not_asked():
    d, g = _customers(), np.random.default_rng(1)
    d["gift"] = np.where(g.random(len(d)) < 0.2, g.gamma(3, 10, len(d)).round(1), 0)
    r = diagnose_table(d, {}, target="churn")
    assert _question(r, "leak:") is None and _level(r) == "pass"


def test_giveaway_needs_enough_rows():
    y = pd.Series([1] * 20 + [0] * 980)
    assert find_giveaway_value(pd.Series([5.0] * 20 + [0.0] * 980), y) is None


# ---------------------------------------------------------------------------
# 숫자 정답
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("copy", [lambda y: (y / 10).round() * 10, np.log, lambda y: -3 * y + 7])
def test_reshaped_copy_of_a_number_must_be_answered(copy):
    d = _customers()
    d["price"] = (d["tenure"] * 3 + np.random.default_rng(2).normal(200, 40, len(d))).round(2)
    d["copied"] = copy(d["price"])
    r = diagnose_table(d.drop(columns="churn"), {}, target="price")
    assert _level(r) == "hold" and _question(r, "leak:copied")["blocking"]


def _invoice(n: int = 1500):
    g = np.random.default_rng(3)
    d = pd.DataFrame({"unit": g.gamma(3, 30, n).round(2), "qty": g.integers(1, 12, n), "age": g.integers(20, 70, n)})
    d["fee"] = g.gamma(3, 30, n).round(2)
    return d


@pytest.mark.parametrize(
    "make,parts",
    [
        (lambda d: d.unit * d.qty, {"unit", "qty"}),
        (lambda d: d.unit / d.qty, {"unit", "qty"}),
        (lambda d: d.unit + d.fee, {"unit", "fee"}),
        (lambda d: d.unit - d.fee, {"unit", "fee"}),
    ],
)
def test_answer_made_from_other_columns_names_exactly_those_columns(make, parts):
    d = _invoice()
    d["amount"] = make(d)
    r = diagnose_table(d, {}, target="amount")
    ids = {f"leak:{c}" for c in parts}
    assert _level(r) == "hold" and {q["id"] for q in r["questions"] if q["group"] == "leak"} == ids
    gone = diagnose_table(d, {}, target="amount", answers=dict.fromkeys(ids, "later"))
    assert parts <= set(gone["plan"]["exclude"]) and "age" in gone["inputs"]
    assert not parts & set(apply_plan(d, {}, gone["plan"]).columns)
    kept = diagnose_table(d, {}, target="amount", answers=dict.fromkeys(ids, "known"))
    assert parts <= set(kept["inputs"]) and _level(kept) == "caution"


def test_each_part_of_a_formula_keeps_its_own_answer():
    """단가는 미리 알고 수량은 나중에 안다 — 하나를 어떤 질문으로 빼든 나머지 답이 사라지지 않는다."""
    d = _customers()
    d["rent"], d["food"], d["etc"] = d.tenure * 10, d.spend * 5, np.random.default_rng(6).normal(90, 20, len(d))
    d["total"] = d.rent + d.food + d.etc
    d = d[["rent", "food", "etc", "churn", "total"]]
    answers = {"leak:rent": "later", "leak:etc": "known", "future_cols": ["food"]}
    r = diagnose_table(d, {}, target="total", answers=answers)
    assert {"rent", "food"} <= set(r["plan"]["exclude"]) and "etc" in r["inputs"]
    part = diagnose_table(d, {}, target="total", answers={"future_cols": ["food"], "leak:rent": "unknown"})
    assert {"rent", "food"} <= set(part["plan"]["exclude"])


def test_ordinary_good_prediction_is_not_called_a_formula():
    g, d = np.random.default_rng(4), _invoice()
    y = d.unit * 2 + d.fee * 1.5 + g.normal(0, 40, len(d))  # 설명되는 정도 약 0.9
    assert find_formula(d, y, list(d.columns)) is None and measure_same_order(d.unit, y) < 0.9


# ---------------------------------------------------------------------------
# 이름
# ---------------------------------------------------------------------------
def test_names_that_sound_like_results():
    assert all(map(is_late_sounding, ["recovered_amount", "위약금", "해지 사유", "closed_at", "refund_yn"]))
    assert not any(
        map(is_late_sounding, ["previous_cancellations", "이전 해지 횟수", "방문_사유", "poutcome", "credit_score"])
    )
    assert is_sibling_result("불량B_여부", "불량A_여부") and is_sibling_result("defect_b", "defect_a")
    assert not is_sibling_result("결혼_여부", "재구매_여부") and not is_sibling_result("q2", "q1")


def test_suspicious_name_without_any_relation_is_not_asked():
    d = _customers()
    d["close_reason"] = np.random.default_rng(5).choice(["a", "b", "c"], len(d))
    assert _question(diagnose_table(d, {}, target="churn"), "leak:") is None


# ---------------------------------------------------------------------------
# 에이전트가 뜻을 보고 의심한 열
# ---------------------------------------------------------------------------
def _late(column):
    return [{"column": column, "doubt": "late", "why": "결과가 나온 뒤의 값"}]


def test_column_the_agent_doubts_by_meaning_is_held_until_answered():
    d = _customers()
    r = diagnose_table(d, {}, target="churn", extra_questions=_late("spend"))
    q = _question(r, "leak:spend")
    assert _level(r) == "hold" and q["blocking"] and "결과가 나온 뒤의 값" in q["why"]
    later = diagnose_table(d, {}, target="churn", extra_questions=_late("spend"), answers={"leak:spend": "later"})
    assert _level(later) != "hold" and "spend" in later["plan"]["exclude"]
    known = diagnose_table(d, {}, target="churn", extra_questions=_late("spend"), answers={"leak:spend": "known"})
    assert "spend" in known["inputs"]


@pytest.mark.parametrize("doubt", ["late", "wrong", "meaning"])
def test_the_answer_column_itself_is_never_taken_away(doubt):
    """예측할 열에 '뺄까요?' 를 물으면, '모름' 한 번에 예측할 열이 사라진다."""
    d = _customers()
    q = [{"column": "churn", "doubt": doubt, "why": "뜻을 모르겠다"}]
    r = diagnose_table(
        d, {}, target="churn", extra_questions=q, answers={"agent:churn": "unknown", "leak:churn": "unknown"}
    )
    # '결과가 나온 뒤에 안다'는 맞힐 값에는 당연한 말이라 기록만 한다. 맞힐 값이 틀렸다는 의견은 주의
    want = {"meaning": "hold", "wrong": "caution", "late": "pass"}[doubt]
    assert r["target"]["name"] == "churn" and _level(r) == want
    assert not any(x["id"] in ("agent:churn", "leak:churn") for x in r["questions"])


def test_not_picking_more_late_columns_is_written_down():
    d = _customers()
    assert any("예측하는 시점에" in a for a in diagnose_table(d, {}, target="churn")["assumptions"])
    assert not any(
        "예측하는 시점에" in a
        for a in diagnose_table(d, {}, target="churn", answers={"future_cols": ["__none__"]})["assumptions"]
    )


# ---------------------------------------------------------------------------
# 검토에서 나온 놓침과 헛경보
# ---------------------------------------------------------------------------
def _amount(d, g, shape):
    if shape == "단가x수량+배송비":
        return d.unit * d.qty + d.fee, {"unit", "qty", "fee"}
    if shape == "수량 0 이 많은 곱":
        d["qty"] = np.where(g.random(len(d)) < 0.15, 0, d.qty)
        return d.unit * d.qty, {"unit", "qty"}
    total = d.unit + 10 * d.fee + d.qty * 5
    if shape == "재료에 빈 값":
        d["unit"] = d.unit.where(g.random(len(d)) > 0.12)
    else:
        total.iloc[[3, 70, 900]] = 1e7
    return total, {"unit", "qty", "fee"}


@pytest.mark.parametrize("shape", ["단가x수량+배송비", "수량 0 이 많은 곱", "재료에 빈 값", "정답에 극단값"])
def test_formula_is_found_in_messy_tables(shape):
    g = np.random.default_rng(7)
    n = 1500
    d = pd.DataFrame({"unit": g.gamma(4, 20, n).round(2), "qty": g.integers(1, 20, n), "fee": g.normal(40, 9, n)})
    d["age"] = g.integers(20, 70, n)
    d["amount"], parts = _amount(d, g, shape)
    found = {q["column"] for q in diagnose_table(d, {}, target="amount")["questions"] if q["group"] == "leak"}
    assert found and found <= parts and len(found) >= 2


def test_everyday_column_names_never_block():
    """이름은 흔한 말이라 근거가 약하다. 관계가 있어도 가볍게만 묻는다."""
    g, n = np.random.default_rng(8), 2000
    a, b = g.normal(size=n), g.normal(size=n)
    near = {"EnclosedPorch": a, "REASON": a, "계약종료일수": b, "cancellation_policy": b, "closing_price": a}
    d = pd.DataFrame({k: (v + g.normal(0, 0.8, n)).round(3) for k, v in near.items()})
    d["churn"] = (a - b + g.normal(0, 1, n) > 1).astype(int)
    r = diagnose_table(d, {}, target="churn")
    assert _level(r) != "hold" and not any(q["blocking"] for q in r["questions"])


def test_column_already_removed_is_not_asked_again():
    d = _customers()
    r = diagnose_table(d, {}, target="churn", answers={"future_cols": ["spend"]},
                 extra_questions=[{"column": "spend", "doubt": "late", "why": "해지 뒤 정산"}])  # fmt: skip
    assert _question(r, "leak:") is None and "spend" in r["plan"]["exclude"]


def test_a_late_sounding_name_with_a_strong_score_blocks():
    d = _customers()
    d["처리결과"] = np.where(np.random.default_rng(9).random(len(d)) < 0.12, 1 - d.churn, d.churn)
    assert _question(diagnose_table(d, {}, target="churn"), "leak:처리결과")["blocking"]


# ---------------------------------------------------------------------------
# 둘을 함께 봐야 드러나는 누수, 조금 어긋난 셈, 적혀 있는지만으로 드러나는 누수
# ---------------------------------------------------------------------------
def test_two_answers_that_together_make_the_target_are_named():
    g, n = np.random.default_rng(0), 3000
    d = pd.DataFrame({"나이": g.integers(20, 45, n), "관심": g.integers(1, 11, n)})
    d["내선택"], d["상대선택"] = g.integers(0, 2, n), g.integers(0, 2, n)
    d["짝"] = d["내선택"] * d["상대선택"]
    assert set(find_pair(d, d["짝"], ["나이", "관심", "내선택", "상대선택"])) == {"내선택", "상대선택"}
    plain = pd.Series((g.random(n) < 1 / (1 + np.exp(2 - d["내선택"] - d["상대선택"]))).astype(int))
    assert find_pair(d, plain, ["나이", "관심", "내선택", "상대선택"]) == []


def test_tip_left_over_from_the_total_is_a_formula_even_with_hidden_fees():
    """표에 없는 수수료가 몇 가지 정해진 값이면, 총액에서 요금을 뺀 값이 곧 팁이다."""
    g, n = np.random.default_rng(1), 4000
    fare, tolls = g.gamma(3, 4, n).round(1), np.where(g.random(n) < 0.1, 5.76, 0)
    tip = np.where(g.random(n) < 0.35, 0, (fare * g.uniform(0.1, 0.3, n)).round(2))
    total = (fare + tolls + tip + g.choice([0.8, 3.3, 3.8], n, p=[0.2, 0.5, 0.3])).round(2)
    d = pd.DataFrame({"fare": fare, "tolls": tolls, "total": total, "passengers": g.integers(1, 6, n)})
    assert {"fare", "total"} <= set(find_formula(d, pd.Series(tip), list(d))["columns"])
    guess = pd.Series((fare * 0.18 + g.normal(0, 1, n)).round(2))
    assert find_formula(d.drop(columns="total"), guess, ["fare", "tolls", "passengers"]) is None


def test_column_filled_only_after_the_result_is_asked():
    """값이 저마다 달라도, 적혀 있다는 것만으로 답이 정해진다(해지한 사람에게만 해지 사유 번호)."""
    d, g = _customers(), np.random.default_rng(2)
    d["close_note"] = np.where(d["churn"] == 1, g.normal(50, 9, len(d)).round(2), np.nan)
    assert _question(diagnose_table(d, {}, target="churn"), "leak:close_note")["blocking"]


def test_part_of_a_total_is_asked_even_when_it_was_only_weakly_suspected():
    """혼자서도 답을 꽤 맞혀 약하게 의심해 둔 열이, 합계의 한 조각이면 따로 묻는다(마지막 확인에 묻히지 않게)."""
    g = np.random.default_rng(0)
    members, guests = g.normal(4000, 1200, 800).round(), g.gamma(2, 300, 800).round()
    df = pd.DataFrame({"members": members, "guests": guests, "temp": g.normal(15, 5, 800), "total": members + guests})
    r = diagnose_table(df, {}, target="total", ask_when=True)
    asked = {q["id"] for q in r["questions"] if q["blocking"]}
    assert {"leak:members", "leak:guests"} <= asked


def _loans(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """다 갚은 대출만 갚은 원금이 대출액에 다 차고 잔액이 0 이 된다. 갚은 총액은 원금과 이자를 더한 값이다."""
    g = np.random.default_rng(seed)
    amount = g.integers(10, 400, n) * 100.0
    status = g.choice(["Current", "Fully Paid", "Late"], n, p=[0.88, 0.07, 0.05])
    share = np.where(status == "Fully Paid", 1.0, g.uniform(0.01, 0.6, n))
    principal = (amount * share).round(2)
    interest = (principal * g.uniform(0.02, 0.2, n)).round(2)
    return pd.DataFrame({"loan_amount": amount, "income": g.normal(5e4, 1e4, n).round(), "paid_principal": principal,
                         "balance": (amount - principal).round(2), "paid_interest": interest,
                         "paid_total": (principal + interest).round(2), "loan_status": status})  # fmt: skip


def test_amounts_that_fill_up_only_after_the_result_are_asked():
    r = diagnose_table(_loans(), {}, target="loan_status", pii={})
    asked = {q["id"] for q in r["questions"]}
    assert {"leak:paid_principal", "leak:balance", "leak:paid_total"} <= asked
    assert not {"leak:loan_amount", "leak:income"} & asked  # 재료가 모두 새는 열인 대출액은 묻지 않는다


def test_two_counts_that_are_both_zero_have_not_filled_up():
    """떠난 고객은 30일·90일 접속이 둘 다 0 인 일이 많다 — 미리 아는 활동 기록이지 다 찬 값이 아니다."""
    g = np.random.default_rng(3)
    churn = g.random(3000) < 0.1
    d90 = np.where(churn & (g.random(3000) < 0.5), 0, g.integers(5, 90, 3000))
    d30 = np.where(d90 == 0, 0, (d90 * g.uniform(0.1, 0.9, 3000)).astype(int))
    df = pd.DataFrame({"logins_30d": d30, "logins_90d": d90, "churn": churn.astype(int)})
    assert not find_filled_up_columns(df, df["churn"], ["logins_30d", "logins_90d"])


def test_a_value_is_outstanding_only_when_it_is_far_more_common_than_the_next():
    g = np.random.default_rng(1)
    y = pd.Series(g.choice(["a", "b"], 2000, p=[0.95, 0.05]))
    zero_when_b = pd.Series(np.where(y == "b", 0.0, g.uniform(1, 100, 2000).round(1)))
    assert find_giveaway_value(zero_when_b, y) == "0"
    spread = pd.Series(g.integers(0, 60, 2000).astype(float))  # 가장 잦은 값도 다른 값과 비슷하게 나온다
    assert find_giveaway_value(spread, y) is None


def test_a_column_the_ai_called_late_is_asked_on_its_own_once_the_numbers_make_it_clear():
    """AI 가 '나중 값일 수 있다'고만 해 마지막 확인에 넣은 열도, 계산으로 분명해지면 따로 묻는다."""
    late = [{"column": "paid_principal", "doubt": "late", "why": "다 갚았을 때만 원금이 다 찹니다"}]
    d = _loans().drop(columns=["balance", "paid_total"])  # 계산으로 이어진 다른 열 없이 이 열만 본다
    r = diagnose_table(d, {}, target="loan_status", pii={}, extra_questions=late, ask_when=True)
    q = _question(r, "leak:paid_principal")
    assert q is not None and q["blocking"]


def test_one_column_that_alone_tells_the_answer_is_a_firm_doubt_but_several_are_not():
    """혼자서 답을 많이 맞히는 열이 하나뿐이면 결과가 그 열에 달려 있어 확실히 묻는다.

    여럿이면 원래 잘 갈리는 자료다.
    """
    g = np.random.default_rng(9)
    y = g.integers(0, 2, 800)
    one = pd.DataFrame({"a": y + g.normal(0, 0.3, 800), "c": g.normal(size=800), "합격": y})
    two = one.assign(b=y + g.normal(0, 0.3, 800))
    firm = {s["column"]: s["sure"] for s in diagnose_table(one, {}, target="합격")["target"]["leaks"]}
    light = {s["column"]: s["sure"] for s in diagnose_table(two, {}, target="합격")["target"]["leaks"]}
    assert firm == {"a": True} and light == {"a": False, "b": False}
