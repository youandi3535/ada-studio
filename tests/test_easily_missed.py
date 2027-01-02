"""실제 자료에 흔하지만 놓치기 쉬운 것 — 섞인 소수점, 모두 한 번호로 적은 줄, 다 차지 않은 마지막 달, 덧붙인 번호."""

import io

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.meaning_checks import _add_name_if_missing
from pipelines.tabular_ml.diagnosis import column_relations, date_and_number_patterns
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import read_numbers
from pipelines.tabular_ml.diagnosis.column_checks import parse_dates
from pipelines.tabular_ml.diagnosis.column_measurements import (
    find_fitting_unit,
    find_only_place,
    find_unit_suspects,
    is_yes_no,
)
from pipelines.tabular_ml.diagnosis.column_pair_oddities import find_pair_oddities, find_restarted_numbers
from pipelines.tabular_ml.diagnosis.column_relations import find_proportional_amounts
from pipelines.tabular_ml.diagnosis.date_value_checks import find_later_dates
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.drift_checks import find_drift, is_counting_up
from pipelines.tabular_ml.diagnosis.odd_row_groups import find_odd_groups, say_group
from pipelines.tabular_ml.diagnosis.time_checks import _is_mostly_alike
from pipelines.tabular_ml.diagnosis.value_checks import count_values, find_cap, find_reversals, find_signs_by_kind
from pipelines.tabular_ml.diagnosis.value_part_oddities import (
    find_different_judges,
    find_part_oddities,
    find_revealing_parts,
)
from pipelines.tabular_ml.diagnosis.value_questions import _describe_how_written
from tests.diagnosis_fakes import FakeAI, bundled, go, make_runner, many
from tools.number_spelling import says_a_number
from tools.table_combine import described_columns
from tools.table_keys import find_unmatched_pile
from tools.table_reader import read_table

RNG = np.random.default_rng(7)


def read(df):
    out = read_table(df.to_csv(index=False).encode(), "csv")
    return out[0], out[1]


def test_points_and_commas_mixed_in_one_column_are_all_read_as_decimals():
    n = 400
    x = RNG.normal(300, 40, n).round(1)
    text = [str(v).replace(".", ",") if i % 3 == 0 else str(v) for i, v in enumerate(x)]
    df, info = read(pd.DataFrame({"무게": text, "k": range(n)}))
    assert np.allclose(df["무게"], x)
    assert info["columns"]["무게"]["decimal_mixed"]["count"] == sum("," in t for t in text)


def test_thousands_commas_are_not_taken_for_decimals():
    n = 300
    x = RNG.integers(900, 90_000, n)
    text = [f"{v:,}" if i % 2 else f"{v}.5" for i, v in enumerate(x)]
    df, info = read(pd.DataFrame({"금액": text, "k": range(n)}))
    assert "decimal_mixed" not in info["columns"]["금액"]


def test_a_decimal_comma_is_never_dropped_into_a_ten_times_larger_number():
    df = pd.DataFrame({"a": ["216,1", "1,234", "12,345,678", "7", "1,234.5"]})
    got = read_numbers(df, {}, {"as_number": ["a"]})["a"]
    assert np.isnan(got[0]) and got[1:].tolist() == [1234, 12345678, 7, 1234.5]


def visits(n=2000):
    who = [f"M{v:04d}" for v in RNG.integers(1000, 1400, n)]
    who = np.where(RNG.random(n) < 0.2, "M0000", who)
    return pd.DataFrame({"회원번호": who, "금액_원": np.where(RNG.random(n) < 0.6, 0, RNG.integers(1, 9000, n))})


def test_many_rows_under_one_member_number_are_pointed_out():
    df = visits()
    found = date_and_number_patterns.find_shared_number(df, list(df.columns))
    assert [(x["column"], x["value"]) for x in found] == [("회원번호", "M0000")]
    assert not date_and_number_patterns.find_shared_number(df[df["회원번호"] != "M0000"], ["회원번호"])


def test_unmatched_rows_under_one_number_do_not_lower_the_match():
    df = visits()
    alone = find_unmatched_pile(df["회원번호"], pd.Series(sorted(set(df["회원번호"]) - {"M0000"})))
    assert alone["value"] == "M0000" and alone["match"] == 1.0
    spread = find_unmatched_pile(df["회원번호"], pd.Series([f"M{v:04d}" for v in range(1000, 1200)]))
    assert spread is None


def test_a_number_written_again_with_a_mark_is_pointed_out():
    ids = [f"PB{70000 + i}" for i in range(500)]
    df = pd.DataFrame({"no": [*ids, *(f"{v}/R" for v in ids[::9])]})
    x = date_and_number_patterns.find_rewritten_numbers(df, ["no"])[0]
    assert x["rows"] == len(ids[::9]) and x["mark"] == ["/R"]
    assert not date_and_number_patterns.find_rewritten_numbers(
        pd.DataFrame({"no": [f"A{i}-{i % 7}" for i in range(500)]}), ["no"]
    )
    assert not date_and_number_patterns.find_rewritten_numbers(pd.DataFrame({"no": ids}), ["no"])


def monthly(cut=1.0, trend=0.0):
    months = pd.date_range("2025-01-01", periods=18, freq="MS")
    rows = [(f"P{k}", m, i) for i, m in enumerate(months) for k in range(60)]
    df = pd.DataFrame(rows, columns=["app", "month", "i"])
    size = 100 * (1 + trend) ** df["i"] * RNG.lognormal(0, 0.4, len(df))
    df["downloads"] = np.where(df["i"] == 17, size * cut, size).round()
    df["stars"] = RNG.normal(4, 0.3, len(df)).round(2)
    return df.drop(columns="i").assign(pulled=pd.Timestamp("2026-06-11"))


def test_a_last_month_that_is_not_over_is_pointed_out():
    x = date_and_number_patterns.find_short_last_period(monthly(0.35), ["downloads", "stars"], ["month", "pulled"])
    assert x["last"] == "2026-06" and [c["column"] for c in x["columns"]] == ["downloads"]
    assert x["cut"] == {"column": "pulled", "day": "2026-06-11"}


@pytest.mark.parametrize("trend", [0.0, 0.05, -0.05])
def test_a_full_last_month_is_left_alone(trend):
    assert (
        date_and_number_patterns.find_short_last_period(
            monthly(1.0, trend), ["downloads", "stars"], ["month", "pulled"]
        )
        is None
    )


def test_a_grade_set_by_a_running_total_goes_with_it():
    total = pd.Series(RNG.integers(0, 1_000_000, 700))
    df = pd.DataFrame({"total": total, "grade": pd.cut(total, 3, labels=["a", "b", "c"]).astype(str)})
    df["town"] = RNG.choice(["x", "y", "z"], 700)
    assert column_relations.find_dependent_columns(df, "total", ["grade", "town"]) == ["grade"]


@pytest.mark.parametrize(
    "values, pair", [(["예", "아니요"], True), (["Y", "N"], True), ([1.0, 0.0], True), (["완료", "대기"], False)]
)
def test_yes_and_no_are_both_results(values, pair):
    assert is_yes_no(values) is pair


@pytest.mark.asyncio
async def test_no_is_not_recommended_as_a_result_that_has_not_come(tmp_path):
    n = 500
    df = pd.DataFrame({"size": RNG.integers(10, 90, n), "week": RNG.integers(1, 30, n)})
    df["완성"] = np.where(RNG.random(n) < 0.7, "예", "아니요")
    ai = FakeAI(target="완성", final={"1": {"is": "final"}, "2": {"is": "not_yet", "why": "아직"}})
    seen = await go(make_runner(df, tmp_path, ai))
    assert "final:완성" not in [i for _, i in seen]


@pytest.mark.asyncio
@pytest.mark.parametrize("told", ["after", "before"])  # before: 고를 때는 짚고 따로 물으면 먼저라고 해 답이 갈린다
async def test_a_grade_from_the_same_file_as_a_running_total_is_left_to_look_into(tmp_path, told):
    n = 900
    who = [f"B{i % 150:03d}" for i in range(n)]
    total = RNG.integers(0, 1_000_000, 150)
    people = pd.DataFrame({"buyer": sorted(set(who)), "total_amt": total})
    people["grade"] = pd.cut(total, 3, labels=["a", "b", "c"]).astype(str)
    people["town"] = RNG.choice(["x", "y", "z"], 150)
    orders = pd.DataFrame({"order_id": range(n), "buyer": who, "qty": RNG.integers(1, 40, n)})
    orders["result"] = RNG.choice(["ok", "bad"], n, p=[0.7, 0.3])
    ai = FakeAI(late={"later": ["total_amt"]}, late_check={"total_amt": {"is": told, "when": "뽑은 날"}})
    w = many(bundled(orders=orders, people=people), tmp_path, ai)
    await go(w, {"sheet": {"how": "no", "value": "orders.csv"}, "combine:people.csv": {"how": "no", "value": "join"}})
    look = w.open_final_work().state["look_into"]
    assert "total_amt" in look and "total_amt" in look.get("grade", "") and "town" not in look


def dated(n=900):
    day = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(RNG.integers(0, 360, n)), "D")
    who = RNG.integers(0, 200, n)
    df = pd.DataFrame({"주문날": day, "who": who, "수량": RNG.integers(1, 40, n)})
    df["찾은날"] = day + pd.to_timedelta(RNG.integers(1, 9, n), "D")
    df["보낼예정일"] = day + pd.to_timedelta(RNG.integers(1, 9, n), "D")
    df["끝날"] = df.groupby("who")["주문날"].transform("max")  # 마지막 주문은 같은 날이라 '늦은 줄'이 90%에 못 미친다
    df["result"] = RNG.choice(["ok", "bad"], n, p=[0.7, 0.3])
    return df


async def test_a_last_date_is_found_even_when_some_rows_are_the_last_one():
    df = dated()
    assert 0.5 < (df["끝날"] > df["주문날"]).mean() < 0.9
    assert set(find_later_dates(df, "주문날", ["찾은날", "보낼예정일", "끝날"])) == {"찾은날", "보낼예정일", "끝날"}
    mixed = df.assign(끝날=df["주문날"] + pd.to_timedelta(RNG.integers(-3, 9, len(df)), "D"))
    assert "끝날" not in find_later_dates(mixed, "주문날", ["끝날"])


async def test_a_later_date_of_guessed_meaning_is_looked_into_even_if_the_ai_says_before(tmp_path):
    df = dated().drop(columns="who")
    for c in ("주문날", "찾은날", "보낼예정일", "끝날"):
        df[c] = df[c].dt.strftime("%Y-%m-%d")
    w = make_runner(df, tmp_path, FakeAI())  # 이 AI 는 결과 뒤에 적은 열이 하나도 없다고 한다
    await go(w, {"row_date": {"how": "no", "value": "주문날"}})
    assert w.finished, w.stopped
    look = w.open_final_work().state["look_into"]
    assert {"찾은날", "끝날"} <= set(look) and "보낼예정일" not in look


def test_a_count_cut_at_its_largest_value_is_told():
    count = np.minimum(RNG.negative_binomial(4, 0.33, 2600), 20)  # 20 이 넘는 것도 20 으로 적었다
    assert find_cap(count_values(pd.Series(count))) == int((count == 20).sum())
    assert find_cap(count_values(pd.Series(RNG.negative_binomial(4, 0.33, 2600)))) is None
    score = pd.Series(RNG.choice(range(1, 11), 2600, p=[0.02, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.15, 0.2]))
    assert find_cap(count_values(score)) is None  # 10점 만점의 10점은 잘라 적은 값이 아니다


def clocks(hours):
    return [f"{h}:{m:02d}" for h, m in zip(hours, RNG.integers(0, 60, len(hours)), strict=True)]


def test_a_clock_without_morning_or_afternoon_is_told():
    day = RNG.integers(6, 23, 900)  # 6시~22시
    twelve = pd.DataFrame({"주운시각": clocks([(h - 1) % 12 + 1 for h in day])})
    assert [x["column"] for x in date_and_number_patterns.find_half_day_clock(twelve, ["주운시각"])] == ["주운시각"]
    split = twelve.assign(때=np.where(day < 12, "오전", "오후"))
    assert not date_and_number_patterns.find_half_day_clock(split, ["주운시각"])
    assert not date_and_number_patterns.find_half_day_clock(pd.DataFrame({"t": clocks(day)}), ["t"])
    assert not date_and_number_patterns.find_half_day_clock(
        pd.DataFrame({"t": clocks(RNG.integers(8, 13, 900))}), ["t"]
    )  # 오전만 여는 곳
    assert any(x["code"] == "half_day" for x in column_relations.write_relation_notes(twelve, [], set()))


def looms(machine="베틀번호", *, spread=True, n=1200):
    heat = "습도_퍼센트"
    df = pd.DataFrame({machine: [f"{v}호기" for v in RNG.integers(1, 13, n)], heat: RNG.normal(60, 6, n).round(1)})
    df["불량"] = np.where(RNG.random(n) < 0.3, "예", "아니오")
    at = df.index[df[machine] == "9호기"][:25]
    df.loc[at, heat] = RNG.uniform(105, 140, len(at)).round(1) if spread else -99.9
    return df


@pytest.mark.parametrize("spread", [True, False])
def test_odd_values_from_one_machine_name_the_machine(spread):
    d = diagnose_table(looms(spread=spread), {}, target="불량", answers={})
    told = [f["text"] for f in d["findings"]] + [q["why"] for q in d["questions"]]
    assert any("'베틀번호' 이(가) 9호기 인 줄" in x for x in told), told


def test_the_name_of_a_person_is_never_written_next_to_impossible_values():
    df = looms("작업자")
    d = diagnose_table(df, {}, target="불량", answers={}, pii={"작업자": "이름"})
    assert not any("9호기" in f["text"] for f in d["findings"]) and not any("9호기" in q["why"] for q in d["questions"])


def test_broken_letters_are_not_taken_for_a_change_over_time():
    n = 1000
    kinds = RNG.choice(["면", "마", "모시"], n)
    broken = np.where((np.arange(n) >= 700), [k.encode().decode("latin-1") for k in kinds], kinds)
    when = pd.Series(pd.date_range("2025-01-01", periods=n, freq="D"))
    assert not find_drift(pd.DataFrame({"실": broken}), when, ["실"])
    moved = np.where(np.arange(n) >= 600, "면", kinds)
    assert find_drift(pd.DataFrame({"실": moved}), when, ["실"])


def test_an_answered_doubt_about_repeats_is_not_raised_again():
    who = np.repeat(np.arange(60), 10)
    df = pd.DataFrame({"키": RNG.normal(170, 8, 60).round(1)[who], "나이": RNG.integers(20, 80, 60)[who],
                       "사는곳": RNG.choice(list("가나다라마"), 60)[who], "걸음수": RNG.integers(1000, 9000, 600),
                       "결과": RNG.choice(["예", "아니오"], 600)})  # fmt: skip
    levels = {}
    for answers in ({}, {"hidden_entity": "separate"}):
        d = diagnose_table(df, {}, target="결과", answers=answers)
        levels[len(answers)] = [(f["level"], f["text"]) for f in d["findings"] if f["code"] == "hidden_entity"]
    assert levels[0][0][0] in ("strong", "caution")
    assert levels[1][0][0] == "info" and "줄마다 다른 대상으로 보았습니다" in levels[1][0][1]


def test_the_example_of_two_values_in_one_cell_comes_from_the_table():
    n = 300
    df = pd.DataFrame(
        {"크기": [f"{a}/{b}" for a, b in zip(RNG.integers(31, 60, n), RNG.integers(61, 99, n), strict=True)]}
    )
    df["k"], df["y"] = RNG.normal(size=n), RNG.choice(["a", "b"], n)
    text = [f["text"] for f in diagnose_table(df, {}, target="y", answers={})["findings"] if f["code"] == "two_in_one"]
    assert text and "120/80" not in text[0] and any(v in text[0] for v in df["크기"])


def test_one_clock_time_far_from_all_others_is_told():
    n = 1500
    real = [f"{h:02d}:{m:02d}" for h, m in zip(RNG.integers(9, 18, n), RNG.integers(0, 60, n), strict=True)]
    some = np.where(RNG.random(n) < 0.2, "00:00", real)
    [x] = date_and_number_patterns.find_lone_clock_time(pd.DataFrame({"시각": some}), ["시각"])
    assert x["value"] == "00:00" and x["rows"] == int((some == "00:00").sum())
    whole = pd.Series(pd.Timestamp("2025-03-01")).repeat(n).reset_index(drop=True) + pd.to_timedelta(
        [f"{v}:00" for v in some]
    )
    assert date_and_number_patterns.find_lone_clock_time(pd.DataFrame({"때": whole}), ["때"])
    assert not date_and_number_patterns.find_lone_clock_time(pd.DataFrame({"시각": real}), ["시각"])
    night = [f"{h % 24:02d}:{m:02d}" for h, m in zip(RNG.integers(20, 26, n), RNG.integers(0, 4, n) * 15, strict=True)]
    assert not date_and_number_patterns.find_lone_clock_time(
        pd.DataFrame({"시각": night}), ["시각"]
    )  # 자정 앞뒤로 이어지는 시각


def test_two_known_values_written_in_one_cell_are_told():
    n = 800
    one = np.array([f"B{v:02d}" for v in RNG.integers(1, 9, n)])
    some = np.where(np.arange(n) % 20 == 0, "B03+B04", one)
    [x] = date_and_number_patterns.find_joined_values(pd.DataFrame({"구역": some}), ["구역"])
    assert (x["example"], x["rows"], x["parts"]) == ("B03+B04", 40, ["B03", "B04"])
    for other in (one, np.where(np.arange(n) % 20 == 0, "A/S", one), [f"{i % 7}/{i % 5}" for i in range(n)]):
        assert not date_and_number_patterns.find_joined_values(pd.DataFrame({"구역": other}), ["구역"])


def closed_days(n=2000):
    hours = np.where(RNG.random(n) < 0.05, 0, RNG.choice([14, 15, 16], n))
    songs = np.where(hours == 0, 0, RNG.poisson(3, n))
    drinks = np.where(hours == 0, 0, RNG.poisson(3, n))
    return pd.DataFrame({"문연시간": hours, "음료": drinks, "값_원": RNG.choice([500, 700, 900], n), "곡수": songs})


def test_a_value_that_leaves_only_one_possible_result_is_found():
    df = closed_days()
    [x] = column_relations.find_fixed_results(df, "곡수", ["문연시간", "값_원"])
    assert (x["column"], x["value"], x["result"]) == ("문연시간", 0, 0)
    assert not column_relations.find_fixed_results(df[df["문연시간"] > 0], "곡수", ["문연시간", "값_원"])


async def test_days_that_could_have_no_result_are_told_and_not_called_mistakes(tmp_path):
    w = make_runner(closed_days(), tmp_path, FakeAI(target="곡수"))
    await go(w)
    told = w.open_final_work().state["relations"]
    assert "일어날 수 없던 줄" in told["fixed:문연시간"]["text"]


MEANT = {"문연시간": "그날 문을 연 시간. 닫은 날은 0", "음료": "그날 판 음료의 수", "곡수": "그날 부른 곡의 수"}


def described(header=("열이름", "설명", "단위")):
    return pd.DataFrame([[k, v, "시간" if k == "문연시간" else ""] for k, v in MEANT.items()], columns=list(header))


def test_a_file_that_explains_the_columns_is_read_as_their_meanings():
    body = bundled(days=closed_days(), notes=described())
    df, info = read_table(body, "zip")
    assert len(df) == 2000 and info["described"]["columns"]["문연시간"] == MEANT["문연시간"]
    assert info["described"]["files"] == ["notes.csv"] and not info.get("combine_offers")


def test_a_sheet_that_explains_the_columns_is_read_even_without_a_title_row():
    out = io.BytesIO()
    with pd.ExcelWriter(out) as x:
        closed_days().to_excel(x, sheet_name="기록", index=False)
        described().iloc[:, :2].to_excel(x, sheet_name="설명", index=False, header=False)
    df, info = read_table(out.getvalue(), "xlsx")
    assert len(df) == 2000 and info["described"]["columns"] == MEANT


def test_records_that_only_mention_column_names_are_not_an_explanation():
    names = list(closed_days().columns)
    long = pd.DataFrame({"항목": names * 50, "적은말": [f"메모 {i}번" for i in range(200)], "값": range(200)})
    assert described_columns(long, names) == {}
    prices = pd.DataFrame({"항목": names, "값": [1, 2, 3, 4]})  # 뜻이 아니라 숫자만 적힌 표
    assert described_columns(prices, names) == {}


async def test_written_meanings_are_used_and_never_asked(tmp_path):
    w = many(bundled(days=closed_days(), notes=described()), tmp_path, FakeAI(target="곡수"))
    seen = await go(w)
    assert not [q for _, q in seen if q.removeprefix("meaning:") in MEANT and q.startswith("meaning:")]
    checks = {c["name"]: c["text"] for e in w.records.done for c in e["body"]["checks"]}
    assert "notes.csv" in checks["열의 뜻을 적은 설명표"] and checks["올린 설명표에 적힌 뜻"].startswith("3개")


def test_an_outcome_that_only_settles_at_large_values_is_not_a_special_value():
    n = 4000
    size = RNG.integers(1, 21, n)
    died = np.where(size >= 19, 1, (RNG.random(n) < size / 22).astype(int))
    assert not column_relations.find_fixed_results(pd.DataFrame({"규모": size, "결과": died}), "결과", ["규모"])


def test_an_age_that_grows_every_year_is_not_a_renamed_kind():
    day = pd.Series(pd.date_range("2024-01-01", periods=900))
    old = pd.DataFrame({"날": day, "나이": 20 + (day.dt.year - 2024) + RNG.integers(0, 4, 900)})
    assert not column_relations.find_changed_names(old, ["나이"], "날")
    word = pd.DataFrame({"날": day, "반": np.where(day < "2025-06-01", "가", "A")})
    word.loc[::3, "반"] = "나"
    assert [x["column"] for x in column_relations.find_changed_names(word, ["반"], "날")] == ["반"]


def test_zero_sales_and_zero_hours_together_are_pointed_out():
    n = 2000
    shut = RNG.random(n) < 0.05
    df = pd.DataFrame({"부른곡수": np.where(shut, 0, RNG.integers(20, 200, n)), "k": RNG.integers(0, 9, n)})
    x = find_only_place(df, pd.Series(shut), ["부른곡수", "k"])
    assert (x["column"], x["at"]) == ("부른곡수", "0")


def test_a_note_that_does_not_say_what_the_column_is_keeps_the_name():
    assert _add_name_if_missing("최고기온_C", "기상청에서 받은 값 (도)") == "최고기온 — 기상청에서 받은 값 (도)"
    assert _add_name_if_missing("최고기온_C", "그날 가장 높은 기온") == "그날 가장 높은 기온"
    assert _add_name_if_missing("svc_yrs", "쓴 햇수") == "쓴 햇수"


def test_a_line_of_units_under_the_title_is_told_as_such():
    n = 60
    body = "번호,날짜,무게,두께\n,YYMMDD,g,mm\n" + "".join(
        f"R{i},2501{i % 28 + 1:02d},{40 + i},{i % 9}\n" for i in range(n)
    )
    df, info = read_table(body.encode(), "csv")
    assert len(df) == n and info["two_row_header"]["units"] == ["YYMMDD", "g", "mm"]
    found = next(f for f in diagnose_table(df, info, answers={})["findings"] if f["code"] == "two_row_header")
    assert "YYMMDD, g, mm" in found["text"] and "2023" not in found["text"]


async def test_rows_only_the_other_file_has_are_told(tmp_path):
    booked = pd.DataFrame({"예약번호": [f"R{i:04d}" for i in range(700)], "손님나이": RNG.integers(20, 60, 700)})
    came = pd.DataFrame({"예약번호": [f"R{i:04d}" for i in range(600)], "result": ["yes", "no"] * 300})
    came["무게"] = RNG.integers(40, 90, 600)
    w = many(bundled(came=came, booked=booked), tmp_path)
    await go(w, {"sheet": {"how": "no", "value": "came.csv"}})
    checks = {c["name"]: c["text"] for e in w.records.done for c in e["body"]["checks"]}
    assert "100줄(14%)" in checks["booked.csv 에만 있는 줄"]


def test_two_answers_for_the_same_visit_are_found():
    n = 600
    df = pd.DataFrame({"집": [f"H{i:03d}" for i in range(n)], "날": "2025-01-02", "답": RNG.choice(["가", "나"], n)})
    df["크기"] = RNG.integers(1, 90, n)
    again = df.head(40).assign(답=df["답"].head(40).map({"가": "나", "나": "가"}))
    x = column_relations.find_conflicting_answers(pd.concat([df, again], ignore_index=True), "답", ["집", "날"])
    assert (x["groups"], x["differ"], x["alike"]) == (40, 40, True)
    assert (
        column_relations.find_conflicting_answers(pd.concat([df, df.head(40)], ignore_index=True), "답", ["집", "날"])
        is None
    )


@pytest.mark.parametrize(
    "odd, said", [([-18, -12, -25], "부호를 떼면"), ([2001, 2009, 2015], "연도"), ([900, 950, 990], "")]
)
def test_values_written_in_another_way_are_not_called_slips_of_the_pen(odd, said):
    s = pd.Series([*RNG.integers(5, 30, 300), *odd])
    got = _describe_how_written(s, {"low": 0, "high": 100})
    assert said in got and bool(got) == bool(said)


def test_a_six_digit_day_is_read_as_a_date_and_other_numbers_are_not():
    day = pd.Series(pd.date_range("2025-01-01", periods=300))
    got, problem = parse_dates(day.dt.strftime("%y%m%d").astype(int))
    assert (got == day).all() and problem is None
    assert parse_dates(pd.Series(RNG.integers(100101, 491231, 300)))[0] is None


def dives(name, n=1200):
    who, deep = RNG.choice([f"I{i:02d}" for i in range(12)], n), RNG.integers(8, 32, n)
    df = pd.DataFrame({"강사": who, name: np.where(who == "I05", -deep, deep), "물온도": RNG.normal(20, 3, n).round(1)})
    return df.assign(result=np.where(RNG.random(n) < deep / 40, "yes", "no"))


async def test_a_length_written_with_a_minus_is_kept_and_passed_on(tmp_path):
    w = make_runner(dives("길이_m"), tmp_path)
    await go(w, {"meaning:길이_m": {"how": "text", "text": "늘어뜨린 줄의 길이"}})
    said = {k: v for k, v in w.open_final_work().state["answers"].items() if k.startswith("range:길이_m")}
    assert list(said.values()) == ["written"]
    text = [f["text"] for f in w.open_final_work().get_report()["findings"] if f["columns"] == ["길이_m"]]
    assert any("부호를 떼면" in t and "전처리에서 맞춰야" in t for t in text)


def test_one_person_who_writes_the_sign_the_other_way_is_named():
    df = dives("깊이_m")  # 이름만으로는 음수가 이상한지 모르는 열
    [x] = [x for x in column_relations.write_relation_notes(df, [], set()) if x["code"] == "sign_by_kind"]
    assert "I05" in x["text"] and x["columns"] == ["깊이_m", "강사"]
    mixed = df.assign(깊이_m=np.where(RNG.random(len(df)) < 0.1, -df["깊이_m"].abs(), df["깊이_m"].abs()))
    assert not find_signs_by_kind(mixed, ["깊이_m"])


def test_cancelled_deals_are_still_taken_for_cancellations():
    df = dives("금액")
    deals = df.rename(columns={"강사": "거래구분"}).assign(거래구분=df["강사"].replace("I05", "취소"))
    assert find_reversals(deals)["columns"] == ["금액"]
    assert find_reversals(df) is None


def test_every_kind_of_unusual_rows_is_found_without_a_rule_for_it():
    n = 2000
    who = RNG.choice([f"G{i:02d}" for i in range(20)], n)
    df = pd.DataFrame(
        {"가게": who, "값": RNG.normal(50, 5, n).round(2), "자리": RNG.choice(["A1", "A2", "B1", "C7"], n)}
    )
    df["뒤"] = RNG.normal(20, 3, n).round(2)
    assert find_odd_groups(df) == []  # 이상한 곳이 없는 표에서는 조용하다
    odd = df.assign(
        값=np.where(who == "G03", 777.0, df["값"]), 자리=np.where(np.arange(n) % 40 == 0, "A1+B1", df["자리"])
    )
    found = {g["column"]: g for g in find_odd_groups(odd)}
    assert found["값"]["where"][0]["at"] == ["G03"] and "G03" in say_group(found["값"])
    assert found["자리"]["rows"] == 50


async def test_rows_no_other_check_speaks_of_are_told_and_asked_once(tmp_path):
    n = 1500
    day = pd.Series(pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(RNG.integers(0, 90, n)), unit="D"))
    when = RNG.choice(["전화", "방문", "글"], n)
    code = np.where(
        (when == "글") & (RNG.random(n) < 0.5),
        [f"재확인{i % 90}" for i in range(n)],
        [f"K-{i % 300:03d}" for i in range(n)],
    )
    place = np.where(np.arange(n) % 12 == 5, "〃", RNG.choice(["안골", "앞벌", "바깥여"], n))
    heat = RNG.normal(1000, 20, n) + np.where(np.arange(n) > 800, 45, 0)
    # 날짜를 글자로 적은 파일에서도 한 번에 옮겨 앉은 때를 찾는다
    df = pd.DataFrame(
        {"날": day.dt.strftime("%Y-%m-%d"), "길": when, "표찰": code, "자리": place, "온도": heat.round(1)}
    )
    df["result"] = RNG.choice(["yes", "no"], n)
    ai = FakeAI()
    w = make_runner(df, tmp_path, ai)
    seen = await go(w)
    told = {c["name"]: c for e in w.records.done for c in e["body"]["checks"] if "다르게 생긴 줄" in c["name"]}
    assert "'길'이 글 인 줄" in told["표찰 에서 다르게 생긴 줄"]["text"]
    assert "한 번에 옮겨 앉음" in told["온도 에서 다르게 생긴 줄"]["text"]
    assert [q for _, q in seen].count("groups") == 1 and "groups" not in ai.calls  # AI 에게는 묻지 않는다
    assert w.open_final_work().state["group_answers"] == {
        "자리:mark": "doubt",
    }  # 실제일 수도 있는 온도는 권하지 않았으니, '네' 를 온도의 답으로 읽지 않는다. 꼴만 다른 것은 묻지 않는다
    left = [c for e in w.records.done for c in e["body"]["checks"] if c["name"].startswith("온도 의 ")]
    assert [c["state"] for c in left] == ["unseen"]


def test_rows_that_break_a_promise_between_two_columns_are_found():
    n = 2000
    who = RNG.integers(0, 40, n)
    size = np.where(who % 3 == 0, "큼", np.where(who % 3 == 1, "작음", "가운데"))
    size = np.where((who == 7) & (np.arange(n) % 2 == 0), "큼", size)
    asked = pd.Timestamp("2025-01-01") + pd.to_timedelta(RNG.integers(0, 300, n), unit="D")
    came = asked + pd.to_timedelta(RNG.integers(0, 20, n), unit="D")
    came = pd.Series(came).mask(pd.Series(np.arange(n) % 90 == 0), pd.Series(asked) - pd.Timedelta(days=30))
    net = RNG.integers(100, 9000, n) * 10.0
    paid = np.where(np.arange(n) % 9 == 4, net, net * 1.1)
    df = pd.DataFrame({"가게번호": who, "크기": size, "신청날": asked, "도착날": came, "값": net, "낸돈": paid})
    found = {g["how"].partition(":")[0]: g for g in find_pair_oddities(df)}
    assert set(found) == {"fixed", "order", "times"}
    assert found["fixed"]["column"] == "가게번호" and "1개('7' 등)" in say_group(found["fixed"])
    assert found["order"]["rows"] == 23 and "'신청날' 이(가) '도착날' 보다" in say_group(found["order"])
    assert found["times"]["rows"] == 222 and "1.1배" in say_group(found["times"])
    plain = pd.DataFrame({"가": RNG.normal(5, 1, n), "나": RNG.normal(9, 1, n), "종류번호": RNG.integers(0, 30, n)})
    assert find_pair_oddities(plain) == []


async def test_a_zero_that_belongs_to_one_kind_is_told_but_not_asked(tmp_path):
    n = 1500
    card = RNG.choice(["없음", "초급", "중급"], n)
    before = np.where(card == "없음", np.where(RNG.random(n) < 0.9, 0, 3), RNG.integers(1, 200, n))
    df = pd.DataFrame({"자격": card, "해본횟수": before, "무게": RNG.normal(50, 9, n).round(1)})
    df["result"] = RNG.choice(["yes", "no"], n)
    w = make_runner(df, tmp_path, FakeAI())
    assert "groups" not in [q for _, q in await go(w)]
    told = [c for e in w.records.done for c in e["body"]["checks"] if c["name"].startswith("해본횟수 에서 다르게")]
    assert all(c["state"] != "warn" for c in told)


def test_marks_rare_names_late_clocks_and_shared_zeros_are_found():
    n = 2400
    place = RNG.choice(["안골", "앞벌", "바깥여", "큰바위 앞"], n).astype(object)
    place[RNG.choice(n, 150, replace=False)] = "〃"
    kiln = np.array([f"P{i:02d}" for i in RNG.integers(1, 13, n)], dtype=object)
    kiln[500:530] = [f"P{i}" for i in range(20, 50)]
    hour = RNG.integers(10, 26, n)
    town = np.array([f"Z{i:02d}" for i in RNG.integers(1, 15, n)], dtype=object)
    far = {f"Z{i:02d}": 0.0 if i == 14 else round(0.4 + 0.3 * i, 1) for i in range(1, 15)}
    lamps = {f"Z{i:02d}": 0 if i == 14 else 1 + i % 5 for i in range(1, 15)}
    df = pd.DataFrame(
        {
            "자리": place,
            "가마": kiln,
            "부른시각": [f"{h}:{m:02d}" for h, m in zip(hour, RNG.integers(0, 60, n), strict=True)],
        }
    )
    df["동네"], df["거리"], df["신호등"] = town, [far[t] for t in town], [lamps[t] for t in town]
    found = {(g["column"], g["how"]): g for g in find_odd_groups(df)}
    assert found["자리", "mark"]["rows"] == 150 and "'〃' 표시만" in say_group(found["자리", "mark"])
    assert found["가마", "rare"]["rows"] == 30
    assert found["부른시각", "late"]["rows"] == int((hour >= 24).sum())
    zeros = found["거리", "zeros"]
    assert zeros["also"] == ["신호등"] and zeros["where"][0]["at"] == ["Z14"]


def test_values_shared_within_a_day_and_a_one_time_shift_are_found():
    n = 2400
    day = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(RNG.integers(0, 100, n)), unit="D")
    nets = RNG.integers(1, 20, n)
    shared = pd.Series(day).dt.dayofyear.isin([10, 30, 50, 70]).to_numpy()
    nets[shared] = pd.Series(day).dt.dayofyear.to_numpy()[shared] // 10 + 3
    heat = RNG.normal(1000, 20, n) + np.where(np.arange(n) > 1400, 40, 0)
    slow = RNG.normal(1000, 20, n) + np.linspace(0, 80, n)
    df = pd.DataFrame({"날": day, "캔망수": nets, "가마온도": heat, "차츰": slow})
    found = {(g["column"], g["how"].partition(":")[0]): g for g in find_pair_oddities(df)}
    assert set(found) == {("캔망수", "flat"), ("가마온도", "step")}
    assert found["캔망수", "flat"]["rows"] == int(shared.sum()) and "4곳" in say_group(found["캔망수", "flat"])


def test_a_column_that_only_restates_the_count_is_not_called_exposure():
    nets = pd.Series(RNG.integers(1, 20, 800), name="캔망수").astype(float)
    df = pd.DataFrame({"캔망수": nets, "판무게": nets * 4.4 + RNG.normal(0, 0.5, 800) + 3})
    assert find_proportional_amounts(nets, df, ["판무게"]) == []


def test_a_value_fixed_by_the_menu_is_not_called_far_off_or_missing():
    n = 3000
    menu = np.array([f"M{i:02d}" for i in RNG.integers(1, 11, n)])
    minutes = {f"M{i:02d}": [6, 7, 7, 8, 8, 9, 9, 10, 28, 32][i - 1] for i in range(1, 11)}
    df = pd.DataFrame(
        {"메뉴번호": menu, "만드는시간_분": [minutes[m] for m in menu], "값": RNG.normal(50, 9, n).round(1)}
    )
    lamps = {f"M{i:02d}": [0, 1, 2, 3, 4, 5, 6, 7, 2, 9][i - 1] for i in range(1, 11)}
    df["신호등수"] = [lamps[m] for m in menu]
    df["결과"] = RNG.choice(["늦음", "제때"], n)
    report = diagnose_table(df, {}, target="결과", answers={})
    assert not [q for q in report["questions"] if "만드는시간_분" in q["id"] or q["id"] == "code:신호등수=9"]
    assert not [f for f in report["findings"] if "동떨어진" in f["text"] and "만드는시간_분" in f["columns"]]


def test_one_machine_written_twice_as_large_is_found_but_natural_differences_are_not():
    n = 2400
    line = RNG.choice(["L1", "L2", "L3", "L4"], n)
    glue = RNG.normal(158, 9, n)
    df = pd.DataFrame({"기계": line, "풀": np.where(line == "L3", 2 * glue, glue).round()})
    df["무게"] = (glue * pd.Series(line).map({"L1": 1.0, "L2": 1.4, "L3": 2.0, "L4": 2.6})).round(1)  # 종류마다 다르다
    df["온도"] = np.where(line == "L4", RNG.normal(316, 2, n), RNG.normal(158, 9, n)).round(1)  # 퍼진 모양이 다르다
    found = [g for g in find_pair_oddities(df) if g["how"].startswith("scaled")]
    assert [(g["column"], g["rows"]) for g in found] == [("풀", int((line == "L3").sum()))]
    assert "약 2배" in say_group(found[0])
    df["진하기"] = np.where(line == "L3", 70, 35) + RNG.integers(0, 9, n)  # 다른 열에서도 다르면 원래 다른 종류다
    assert not [g for g in find_pair_oddities(df) if g["how"].startswith("scaled")]


def test_a_number_that_restarts_every_year_is_told_apart_from_a_repeated_customer():
    n = 900
    day = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) * 9 // 10, unit="D")
    df = pd.DataFrame({"날": day, "번호": pd.Series(day.year).groupby(day.year).cumcount() + 1})
    df["손님"] = RNG.integers(1, 200, n)
    assert find_restarted_numbers(df, ["번호", "손님"], ["날"]) == {"번호": {"by": "'날' 의 해", "groups": 3}}


def test_one_rainy_week_is_not_a_change_of_unit():
    weeks = np.repeat(pd.date_range("2025-01-06", periods=30, freq="7D"), 40)
    rain = np.where(weeks == weeks[600], 6, 2) + RNG.integers(0, 2, len(weeks))
    df = pd.DataFrame({"주": weeks, "비": rain})
    assert date_and_number_patterns.find_level_shifts(df, ["비"], "주") == []
    df["비"] = np.where(weeks >= weeks[800], 60, 6) + RNG.integers(0, 2, len(weeks))
    assert [x["column"] for x in date_and_number_patterns.find_level_shifts(df, ["비"], "주")] == ["비"]


def test_numbers_written_in_words_make_a_number_column():
    assert all(map(says_a_number, ["다섯 마리", "열두 개", "스물", "seven", "twenty-one", "삼십 명"]))
    assert not any(map(says_a_number, ["한강", "두부", "이마트", "일산", "one way", "A1"]))
    words = ["하나", "두 마리", "세 마리", "네 마리", "다섯 마리"]
    v = [words[i % 5] if i % 16 == 0 else str(i % 23) for i in range(1600)]
    df, info = read(pd.DataFrame({"고양이수": v, "온고양이": RNG.integers(0, 30, 1600), "k": range(1600)}))
    report = diagnose_table(df, info, target="온고양이", answers={})
    ask = next(q for q in report["questions"] if q["id"] == "number:고양이수")
    assert ask["default"] == "number" and "말로 적었습니다" in ask["why"]


def test_a_value_too_large_for_the_unit_in_its_name():
    n = 300
    df = pd.DataFrame({"사료_kg": RNG.integers(4, 70, n) * 100, "체중_kg": RNG.integers(400, 520, n)})
    x = find_unit_suspects(df, list(df.columns))
    assert [c["column"] for c in x] == ["사료_kg"]
    assert find_fitting_unit(x[0], {"low": 1, "high": 5}) == {"unit": "g", "times": 1000}
    assert find_fitting_unit(x[0], {"low": 1000, "high": 5000}) is None
    assert find_fitting_unit(x[0], {"low": 30, "high": 200}) is None and find_fitting_unit(x[0], {}) is None


async def test_the_doubled_machine_is_told_once_even_when_its_rows_were_asked_as_far_off(tmp_path):
    n = 1200
    line = np.where(np.arange(n) % 4 == 2, "L3", np.where(np.arange(n) % 2, "L1", "L2"))
    glue = RNG.normal(158, 6, n)
    df = pd.DataFrame({"만든날": pd.date_range("2025-01-01", periods=n, freq="8h").strftime("%Y-%m-%d"), "기계": line})
    df["풀양"] = np.where(line == "L3", 2 * glue, glue).round()
    df["열"] = RNG.normal(125, 3, n).round(1)
    df["result"] = RNG.choice(["좋음", "나쁨"], n)
    df["기계"] = np.where(np.arange(n) % 8 == 5, "L4", df["기계"])
    w = make_runner(df, tmp_path)
    seen = await go(w, until="target")
    assert ("odd", "range:풀양=far") in seen and ("odd", "groups") not in seen
    assert "약 2배" in str(w.records.done)


def found_parts(df):
    return {g["how"]: g for g in find_part_oddities(df, list(df.columns))}


def test_a_weekday_that_does_not_fit_its_date_is_found():
    days = pd.Series(pd.date_range("2025-03-03", periods=600, freq="D"))
    week = days.dt.dayofweek.map(dict(enumerate("월화수목금토일")))
    df = pd.DataFrame({"간날": days, "요일": week, "계절": np.where(days.dt.month < 7, "봄", "가을")})
    assert found_parts(df) == {}
    df["요일"] = np.where(days.dt.month == 5, week.shift(1), week)
    x = found_parts(df)["date_part"]
    assert x["columns"] == ["요일", "간날"] and x["mask"].sum() == int((days.dt.month == 5).sum())


def test_hours_and_minutes_written_with_a_point_are_found():
    n = 800
    hour, minute = RNG.integers(6, 23, n), RNG.choice([0, 15, 30, 45], n)
    df = pd.DataFrame({"걸린": (hour + minute / 100).round(2), "잰": RNG.normal(9, 3, n).round(2)})
    df["반"] = hour + RNG.choice([0, 0.5], n)  # 0.5 단위는 어느 쪽인지 가릴 수 없다
    assert {g["columns"][0] for g in find_part_oddities(df, list(df.columns))} == {"걸린"}


def test_a_value_stopped_by_another_is_found_but_a_part_of_a_whole_is_not():
    n = 1500
    made = RNG.integers(40, 90, n)
    want = made + RNG.integers(-30, 12, n)
    df = pd.DataFrame({"구운수": made, "나간수": np.minimum(made, want)})
    x = found_parts(df)["capped"]
    assert x["columns"] == ["나간수", "구운수"] and x["mask"].sum() == int((want >= made).sum())
    df["나간수"] = made - RNG.integers(0, 30, n)  # 우연히 같은 만큼만 같다
    assert found_parts(df) == {}
    df["나간수"] = np.where(np.arange(n) % 9 == 4, made, made * 0.8)  # 늘 같은 배로 계산한 값이다
    assert "capped" not in found_parts(df)


def test_an_inspector_who_always_writes_the_same_is_found():
    n = 2400
    who = np.array([f"W{i:02d}" for i in RNG.integers(1, 13, n)])
    df = pd.DataFrame({"본사람": who, "결과": RNG.choice(["맞음", "틀림", "모름"], n, p=[0.5, 0.3, 0.2])})
    assert found_parts(df) == {}
    df["결과"] = np.where(who == "W07", "맞음", df["결과"])
    x = found_parts(df)["one_only"]
    assert x["columns"] == ["결과", "본사람"] and x["mask"].sum() == int((who == "W07").sum())


def test_an_id_whose_first_letter_gives_the_answer_away_is_found():
    n = 1200
    y = RNG.choice(["불", "안개", "먼지"], n)
    head = pd.Series(y).map({"불": "A", "안개": "B", "먼지": "C"})
    num = pd.Series(np.arange(n)).astype(str).str.zfill(5)
    df = pd.DataFrame({"알림": head + "-" + num, "표": RNG.choice(list("ABC"), n) + num, "답": y})
    assert [(x["column"], x["part"]) for x in find_revealing_parts(df, "답", ["알림", "표"])] == [("알림", "앞 글자")]


async def test_what_was_found_on_the_target_is_said_again_when_it_is_chosen(tmp_path):
    n = 1500
    made = RNG.integers(40, 90, n)
    sold = np.minimum(made, made + RNG.integers(-30, 12, n))
    y = RNG.choice(["불", "안개"], n)
    df = pd.DataFrame({"번호": [f"{'A' if v == '불' else 'B'}-{i:05d}" for i, v in enumerate(y)], "구운수": made})
    df["온도"], df["result"] = RNG.normal(20, 4, n).round(1), sold
    w = make_runner(df, tmp_path / "a", FakeAI())
    seen = await go(w, {"pile:result": {"how": "no", "value": "all"}})
    assert "groups" not in [q for _, q in seen]  # 막힌 값은 묻지 않고 알린다
    told = [c for e in w.records.done for c in e["body"]["checks"] if c["name"] == "맞힐 값 'result' 에서 살펴볼 것"]
    assert [c["state"] for c in told] == ["warn"] and "넘지 않는데" in told[0]["text"]
    w = make_runner(df.drop(columns="result").assign(result=y), tmp_path / "b", FakeAI())
    await go(w)
    told = [c for e in w.records.done for c in e["body"]["checks"] if c["name"] == "번호 의 앞 글자와 결과"]
    assert [c["state"] for c in told] == ["warn"] and "part_tells:번호" in w.open_final_work().state["relations"]


def test_excel_day_numbers_among_dates_are_read_as_dates():
    days = pd.Series(pd.date_range("2025-01-01", periods=500, freq="D"))
    text = days.dt.strftime("%Y-%m-%d")
    serial = (days - pd.Timestamp("1899-12-30")).dt.days.astype(str)
    mixed = text.mask(pd.Series(np.arange(500) % 9 == 2), serial)
    assert (parse_dates(mixed)[0] == days).all()
    far = mixed.replace(serial[2], "21000")  # 다른 날짜와 동떨어진 숫자는 날짜라고 볼 수 없다
    assert parse_dates(far)[0] is None
    x = RNG.normal(50, 5, 500).round(1)
    r = diagnose_table(*read(pd.DataFrame({"검사일": mixed, "무게": x, "판정": np.where(x > 52, "A", "B")})))
    said = [f["text"] for f in r["findings"] if f["columns"] == ["검사일"]]
    assert any("숫자로 적혀 있습니다" in t for t in said)  # 날짜로 읽어 냈어도 말은 한다


def test_a_size_that_goes_with_the_kind_of_thing_is_not_a_mixed_unit():
    kind = RNG.choice(["소형", "대형"], 600)
    kg = (np.where(kind == "대형", 300, 30) * RNG.uniform(0.8, 1.2, 600)).round(1)
    more = {"나이": RNG.integers(20, 70, 600), "판정": RNG.choice(["A", "B"], 600)}

    def asked(name):
        r = diagnose_table(*read(pd.DataFrame({name: kind, "무게": kg, **more})))
        return any(q["id"] == "scale:무게" and q["blocking"] for q in r["questions"])

    assert asked("자료출처") and not asked("상자크기")  # 무엇의 종류인지 모르는 열이면 묻는다


def test_moments_that_only_coincide_are_not_one_record_written_twice():
    n = 1200
    when = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(RNG.integers(0, 40_000, n)), unit="min")
    df = pd.DataFrame({"때": when, "산것": RNG.integers(0, 40, n), "낸돈": RNG.integers(10, 900, n)})
    df["나이"] = RNG.integers(20, 70, n)
    df.loc[100:130, "때"] = df["때"].to_numpy()[99:130]  # 두 창구에서 한꺼번에 받았다
    assert not _is_mostly_alike(df, rel_time(df["때"]), ["산것", "낸돈", "나이"])
    both = pd.concat([df.iloc[:200], df.iloc[:200]], ignore_index=True)
    assert _is_mostly_alike(both, rel_time(both["때"]), ["산것", "낸돈", "나이"])


def rel_time(s):
    return pd.Series(pd.to_datetime(s).to_numpy(dtype="datetime64[s]").astype(float))


def test_a_place_whose_answers_differ_from_all_the_others_is_told():
    n = 2400
    place = RNG.choice(["가", "나", "다", "라", "마"], n)
    bad = RNG.random(n) < np.where(place == "라", 0.85, 0.3)
    df = pd.DataFrame({"지점": place, "고장": np.where(bad, "예", "아니오"), "무게": RNG.normal(50, 5, n)})
    x = find_different_judges(df, "고장", ["지점", "무게"])
    assert [(g["column"], g["kind"]) for g in x] == [("지점", "라")] and "다른 곳은" in x[0]["text"]
    assert [
        g["kind"] for g in find_different_judges(df.assign(무게=df["무게"] + 9 * (place == "나")), "무게", ["지점"])
    ] == ["나"]
    df["무게"] += pd.Series(place).map({"가": 0, "나": 9, "다": 18, "라": 27, "마": 36})  # 곳마다 조금씩 다르다
    assert find_different_judges(df, "무게", ["지점"]) == []
    kinds = pd.DataFrame({"날씨": place, "고장": np.where(bad, "예", "아니오")})  # 날씨 탓은 배울 내용이다
    assert find_different_judges(kinds, "고장", ["날씨"]) == []


def test_a_count_that_grows_with_each_visit_is_not_a_change():
    """몇 번째 치료인지는 손님마다 커진다. 뒤쪽 날에 큰 수가 많은 것은 달라진 것이 아니다."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"손님": [f"P{x}" for x in rng.integers(0, 80, 1500)], "점수": rng.integers(0, 40, 1500)})
    df["몇번째"] = df.groupby("손님").cumcount() + 1
    day = pd.Series(pd.date_range("2024-01-01", periods=1500, freq="6h"))
    assert is_counting_up(df, day, "몇번째") and not is_counting_up(df, day, "점수")
