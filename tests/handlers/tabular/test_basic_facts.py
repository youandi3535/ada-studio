"""기본 사실 — 번호·기간·반복·계산 값·모순·섞인 단위를 값만 보고 알아내는지."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.basic_facts import write_fact_lines
from pipelines.tabular_ml.diagnosis.data_description import describe_data
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table

N = 400


def _rng():
    return np.random.default_rng(0)


def _codes(report):
    return {f["code"] for f in report["findings"]}


def test_number_that_marks_a_row_and_its_repeats():
    r = _rng()
    df = pd.DataFrame(
        {"주문번호": [f"A{i:05d}" for i in range(N)], "금액": r.normal(50, 9, N).round(1), "반품": r.integers(0, 2, N)}
    )
    df.loc[1, "주문번호"] = "A00000"
    report = diagnose_table(df, {}, target="반품")
    assert report["facts"]["key"] == {"columns": ["주문번호"], "twice": 1, "clash": 1} and "key_twice" in _codes(report)
    assert "key_twice" not in _codes(diagnose_table(df.drop(1), {}, target="반품"))


def test_period_and_step_of_dated_rows():
    r = _rng()
    df = pd.DataFrame(
        {"날짜": pd.date_range("2024-01-01", periods=N), "기온": r.normal(size=N), "매출": r.normal(size=N)}
    )
    period = diagnose_table(df, {}, target="매출")["facts"]["period"]
    assert (period["from"], period["to"], period["step"]) == ("2024-01-01", "2025-02-03", "하루")


def test_computed_columns_and_rows_that_break_the_rule():
    r = _rng()
    df = pd.DataFrame({"수량": r.integers(1, 9, N), "단가": r.integers(10, 99, N) * 100, "반품": r.integers(0, 2, N)})
    df["금액"] = df["수량"] * df["단가"]
    clean = diagnose_table(df, {}, target="반품")
    assert clean["facts"]["computed"][0]["text"] == "금액 = 수량 × 단가" and "computed" in _codes(clean)
    df.loc[:2, "금액"] += 777
    broken = diagnose_table(df, {}, target="반품")
    assert broken["facts"]["computed"][0]["off"] == 3 and "computed_off" in _codes(broken)
    assert any("서로 맞지 않는 값" in x for x in describe_data(broken)["fix"])


def test_low_above_high_is_a_contradiction():
    r = _rng()
    low = r.normal(50, 5, N).round(1)
    df = pd.DataFrame({"최저가": low, "최고가": low + 3, "상승": r.integers(0, 2, N)})
    assert "upside_down" not in _codes(diagnose_table(df, {}, target="상승"))
    df.loc[5:8, "최저가"] += 10
    assert diagnose_table(df, {}, target="상승")["facts"]["upside_down"] == [
        {"low": "최저가", "high": "최고가", "count": 4}
    ]


def test_amounts_in_two_currencies_are_not_rescaled():
    r = _rng()
    money = np.where(np.arange(N) % 2, "USD", "KRW")
    won = r.normal(50_000, 8_000, N)
    df = pd.DataFrame(
        {"통화": money, "결제액": np.where(money == "USD", won / 1300, won).round(2), "이탈": r.integers(0, 2, N)}
    )
    report = diagnose_table(df, {}, target="이탈")
    assert "unit_by_column" in _codes(report) and not report["plan"].get("unit_scale")
    assert not [q for q in report["questions"] if q["id"].startswith("scale:")]


def test_facts_reach_the_description_in_plain_words():
    r = _rng()
    df = pd.DataFrame(
        {
            "환자번호": np.repeat(np.arange(N // 4), 4),
            "방문일": pd.date_range("2024-01-01", periods=N),
            "혈압": r.normal(120, 9, N).round(),
            "재입원여부": r.integers(0, 2, N),
            "사망여부": r.integers(0, 2, N),
        }
    )
    report = diagnose_table(df, {}, target="재입원여부", answers={"entity:환자번호": "new"})
    d = describe_data(report)
    assert d["facts"] == write_fact_lines(report["facts"]) and any("자료의 기간" in x for x in d["facts"])
    assert any("되풀이되는 대상: 환자번호 100가지, 보통 4줄씩" in x for x in d["facts"])
    assert len(d["kinds"]) == 3


def test_groups_turned_into_words_do_not_break_the_facts():
    """맞힐 숫자를 묶음(낮음·보통)으로 바꿔 읽어도 멈추지 않는다."""
    r = _rng()
    df = pd.DataFrame({"a": r.normal(size=N), "b": r.normal(size=N), "만족도": r.integers(1, 6, N)})
    assert diagnose_table(df, {}, target="만족도", answers={"target_kind": "bins"})["verdict"]["level"] != "reject"


def test_columns_that_are_mostly_zero_are_not_called_computed():
    """거의 다 0 인 열은 무엇으로 나누든 맞는 것처럼 보인다."""
    r = _rng()
    df = pd.DataFrame(
        {"기온": r.normal(20, 5, N).round(1), "풍속": r.integers(1, 9, N), "강수": np.where(r.random(N) < 0.04, 3, 0)}
    )
    df.loc[:4, "강수"] = [1, 2, 4, 5, 6]
    assert "computed" not in diagnose_table(df.assign(피해=r.integers(0, 2, N)), {}, target="피해")["facts"]


def test_other_outcomes_are_not_any_yes_or_no_column():
    r = _rng()
    df = pd.DataFrame(
        {"AXIS_LENGTH": r.integers(1, 9, N), "is_weekend": r.integers(0, 2, N), "churn": r.integers(0, 2, N)}
    )
    assert "other_outcomes" not in _codes(diagnose_table(df, {}, target="churn"))


def test_amounts_in_two_units_are_noted_by_the_unit_column():
    g = _rng()
    unit = g.choice(["kg", "g"], 600)
    weight = g.normal(5, 0.5, 600)
    d = pd.DataFrame({"무게": np.where(unit == "kg", weight.round(3), (weight * 1000).round(1)), "단위": unit})
    d["불량"] = g.integers(0, 2, 600)
    r = diagnose_table(d, {}, target="불량", pii={})
    assert "unit_by_column" in _codes(r) and r["facts"]["units"][0]["by"] == "단위"


def test_columns_that_only_sound_like_low_and_high_are_not_called_wrong():
    g = _rng()
    d = pd.DataFrame({"min_price": g.integers(10, 90, 500), "max_price": g.integers(10, 90, 500)})
    d["sold"] = g.integers(0, 2, 500)
    assert "upside_down" not in _codes(diagnose_table(d, {}, target="sold", pii={}))


def test_step_is_told_only_for_steady_records():
    g = _rng()
    steady = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=600, freq="10min").astype(str)})
    steady["temp"] = g.normal(20, 3, 600).round(2)
    assert diagnose_table(steady, {}, target="temp", pii={})["facts"]["period"]["step"] == "10분"
    days = pd.Series(pd.date_range("2024-01-01", periods=90)).astype(str)
    sales = pd.DataFrame({"판매일": g.choice(days, 900), "수량": g.integers(1, 30, 900), "반품": g.integers(0, 2, 900)})
    assert diagnose_table(sales, {}, target="반품", pii={})["facts"]["period"]["step"] == ""


def test_year_a_thing_was_made_is_not_the_period_of_the_data():
    g = _rng()
    d = pd.DataFrame({"제조연도": g.integers(1995, 2023, 600), "주행거리": g.integers(1, 200_000, 600)})
    d["가격"] = (d["제조연도"] - 1990) * 100 + g.integers(0, 300, 600)
    assert not diagnose_table(d, {}, target="가격", pii={})["facts"].get("period")


def test_time_and_status_are_told_even_before_a_target_is_chosen():
    g = _rng()
    d = pd.DataFrame({"time": g.exponential(200, 600).round(1), "status": g.integers(0, 2, 600)})
    d["arm"] = g.integers(0, 3, 600)
    assert "survival" in _codes(diagnose_table(d, {}, target=None, pii={}))


def test_a_column_that_has_nothing_to_do_with_the_unit_is_left_alone():
    g = _rng()
    money = g.choice(["KRW", "USD"], 600)
    d = pd.DataFrame({"통화": money, "금액": np.where(money == "KRW", 1300, 1) * g.normal(50, 5, 600)})
    d["배송일수"] = np.where(money == "KRW", 2, 7) + g.integers(0, 3, 600)
    d["반품"] = g.integers(0, 2, 600)
    assert diagnose_table(d, {}, target="반품", pii={})["facts"]["units"][0]["columns"] == ["금액"]


def test_how_long_it_was_watched_and_whether_it_happened_are_told_together():
    """기간과 일어났는지가 짝으로 있으면, 무엇을 맞힐 자료인지 정할 때 그 사실을 함께 본다."""
    rng = np.random.default_rng(4)
    d = pd.DataFrame(
        {"time": rng.integers(5, 900, 200), "status": rng.integers(1, 3, 200), "age": rng.integers(30, 80, 200)}
    )
    assert any("지켜본 기간" in x and "time, status" in x for x in write_fact_lines(diagnose_table(d, {})["facts"]))
    assert not any("지켜본 기간" in x for x in write_fact_lines(diagnose_table(d.drop(columns="time"), {})["facts"]))
    sick = d.assign(heart_failure=(d.index % 3 == 0).astype(int))  # 처음부터 있던 병력이 사건처럼 보인다
    assert not any("지켜본 기간" in x for x in write_fact_lines(diagnose_table(sick, {})["facts"]))


def test_row_numbers_do_not_hide_a_repeated_id():
    """행 번호(1, 2, 3 …)가 붙은 표에서도, 같은 대상이 몇 번 나오는 진짜 번호 열을 번호로 본다."""
    r = _rng()
    ids = np.concatenate([np.arange(1000, 1000 + 360), r.integers(1000, 1360, 40)])
    df = pd.DataFrame(
        {"rownames": np.arange(1, N + 1), "ID": ids, "V1": r.integers(1, 11, N), "class": r.integers(0, 2, N)}
    )
    report = diagnose_table(df, {}, target="class")
    role = {c["name"]: c["role"] for c in report["columns"]}
    assert report["facts"]["key"]["columns"] == ["ID"] and role["ID"] == "id"


def test_one_value_written_two_ways_is_a_pair():
    """임금과 로그 임금처럼 순서가 같은 두 열은 한 값을 달리 적은 쌍이다. 같은 대상의 반복으로 보지 않는다."""
    r = _rng()
    wage = r.lognormal(3, 0.5, N)
    df = pd.DataFrame({"나이": r.integers(20, 60, N), "임금": wage.round(2), "로그임금": np.log(wage).round(4)})
    report = diagnose_table(df, {}, target="임금")
    assert ["임금", "로그임금"] in report["facts"]["same_order"]
    assert not any(q["id"] in ("hidden_entity", "entity") for q in report["questions"])


def test_a_chosen_target_still_shows_how_it_is_computed():
    """맞힐 열로 고른 열도 다른 열로 계산되는지 찾는다(할인 뒤 가격 = 가격 - 할인)."""
    r = _rng()
    price = r.choice(np.round(np.arange(1.59, 2.3, 0.1), 2), N)
    disc = r.choice([0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5], N)
    df = pd.DataFrame({"가격": price, "할인": disc, "할인뒤가격": (price - disc).round(2), "구매": r.integers(0, 2, N)})
    report = diagnose_table(df, {}, target="할인뒤가격")
    assert any("할인뒤가격" in (x["column"], *x["parts"]) for x in report["facts"].get("computed") or [])


def test_a_numbered_customer_id_is_still_the_key_and_a_code_is_not_an_id():
    """차례대로 매긴 customer_id(1, 2, 3 …)도 번호 열이다. zip_code · credit_index 처럼 값일 수도 있는 이름은
    몇 번 겹친다고 번호로 보지 않는다."""
    r = _rng()
    df = pd.DataFrame(
        {"customer_id": np.arange(1, N + 1), "zip_code": r.choice(np.arange(5000), N, replace=False),
         "credit_index": r.integers(300, 850, N), "y": r.integers(0, 2, N)}
    )  # fmt: skip
    df["credit_index"] = np.concatenate([r.choice(np.arange(300, 850), 340, replace=False), np.full(60, 555)])
    report = diagnose_table(df, {}, target="y")
    role = {c["name"]: c["role"] for c in report["columns"]}
    assert report["facts"]["key"]["columns"] == ["customer_id"] and "key_twice" not in _codes(report)
    share = df["credit_index"].nunique() / N
    assert 0.8 <= share < 0.99 and role["credit_index"] == "input"
