"""동떨어진 값, 늘 같은 합, 고쳐 적은 파일처럼 줄과 줄 사이에서 보이는 것을 찾는지 본다."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.file_checks import _guess_join_way
from agents.data_diagnosis.odd_value_checks import _pick_shorter_side
from agents.data_diagnosis.substep_runner import build_screen_view
from agents.data_diagnosis.substep_tasks import build_next_stage_input
from pipelines.tabular_ml.diagnosis import column_relations, date_and_number_patterns
from pipelines.tabular_ml.diagnosis.column_checks import is_number
from pipelines.tabular_ml.diagnosis.column_measurements import is_category_number, is_not_a_date, is_split_ready
from pipelines.tabular_ml.diagnosis.date_value_checks import explain_unread_dates
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.row_checks import find_test_results
from pipelines.tabular_ml.diagnosis.similar_labels import find_similar_labels
from pipelines.tabular_ml.diagnosis.time_checks import find_same_moment
from pipelines.tabular_ml.diagnosis.value_checks import explain_over_midnight
from pipelines.tabular_ml.diagnosis.value_shape_checks import explain_written_amounts
from tests.diagnosis_fakes import (
    DAY,
    FakeAI,
    N,
    NamedAI,
    _weekly,
    go,
    list_codes,
    make_runner,
    make_weekly_table,
    orders,
    repairs,
    rng,
    watched,
)
from tools.number_spelling import triangles_first
from tools.table_combine import combine_name, offers_for, worked_from
from tools.table_reader import read_table


def test_rows_missing_whenever_the_count_would_be_zero_are_told():
    df = make_weekly_table()
    left = df[df["건수"] > 0].reset_index(drop=True)
    left["건수"] += (left.index % 9 == 0) * 12  # 드물게 큰 값이 있어도 센 값이다
    found = column_relations.find_missing_zero_rows(left, ["건수", "습도"], ["주"])
    assert found and found["columns"] == ["건수"] and found["by"] == "곳" and found["lost"] > 100
    text = next(x["text"] for x in column_relations.write_relation_notes(left, ["주"], set()) if x["code"] == "no_zero")
    assert f"{found['lost']:,}번의 줄이 없고" in text and "0 이 하나도 없음" in text


def test_a_full_panel_or_one_with_zeros_is_left_alone():
    df = make_weekly_table()
    assert column_relations.find_missing_zero_rows(df, ["건수", "습도"], ["주"]) is None  # 0 이 적혀 있다
    full = df.assign(건수=df["건수"] + 1 + (df.index % 9 == 0) * 12)
    assert column_relations.find_missing_zero_rows(full, ["건수", "습도"], ["주"]) is None  # 빠진 주가 없다


def test_one_place_far_above_the_rest_is_named():
    df = make_weekly_table()
    df["건수"] = rng().uniform(2, 6, len(df)).round(1) + (df["곳"] == "S07") * 40
    [x] = column_relations.find_one_far_apart(df, ["건수", "습도"], ["주"])
    assert (x["kind"], x["column"], x["rows"]) == ("S07", "건수", 60) and x["times"] > 5
    text = next(n["text"] for n in column_relations.write_relation_notes(df, ["주"], set()) if n["code"] == "one_far")
    assert "S07" in text and "60줄" in text


def test_places_that_simply_differ_in_size_are_not_called_far():
    r, df = rng(), make_weekly_table()
    size = dict(zip(df["곳"].unique(), np.exp(r.normal(3, 0.8, 30)), strict=True))
    df["건수"] = (df["곳"].map(size) * r.uniform(0.7, 1.3, len(df))).round(1)
    top = df.groupby("곳")["건수"].median().sort_values()
    assert top.iloc[-1] < 3 * top.iloc[-2]  # 고르게 이어지는 크기
    assert column_relations.find_one_far_apart(df, ["건수", "습도"], ["주"]) == []


def test_columns_that_always_add_up_to_the_same_number_are_told():
    r = rng()
    a, b = r.integers(20, 60, N), r.integers(5, 30, N)
    df = orders(가루=a, 물=b, 소금=100 - a - b)
    names = [c for c in df.columns if is_number(df[c])]
    [x] = column_relations.find_steady_sums(df, names)
    assert set(x["columns"]) == {"가루", "물", "소금"} and x["total"] == 100 and x["off"] == 0
    df.loc[:4, "소금"] += 7  # 몇 줄 어긋나도 그 관계를 말하고, 어긋난 줄을 센다
    assert column_relations.find_steady_sums(df, names)[0]["off"] == 5


def test_ordinary_numbers_do_not_add_up_to_the_same_number():
    df = orders()
    assert column_relations.find_steady_sums(df, [c for c in df.columns if is_number(df[c])]) == []


# ---------------------------------------------------------------------------
# 앞 파일의 줄을 고쳐 다시 적은 파일
# ---------------------------------------------------------------------------
def bundle_of(**tables):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, t in tables.items():
            z.writestr(f"{name}.csv", t.to_csv(index=False))
    return out.getvalue()


def numbered():
    df = orders()
    return df.assign(번호=[f"J{40000 + i * 3}" for i in range(len(df))])


def test_a_file_that_rewrites_known_rows_is_not_new_records():
    a = numbered()
    b = a.sample(60, random_state=1)
    col = next(c for c in a.columns if is_number(a[c]))
    b = b.assign(**{col: b[col] * 10})
    _, info = read_table(bundle_of(a=a, b=b), "zip")
    [x] = info["stacked_rewritten"]
    assert (x["name"], x["of"], x["key"], x["rows"], x["changed"]) == ("b.csv", "a.csv", "번호", 60, 60)
    assert x["columns"] == [col]


def test_rewritten_rows_are_still_told_after_another_table_is_joined():
    a = numbered().assign(손님=lambda d: [f"P{i % 60:03d}" for i in range(len(d))])
    col = next(c for c in a.columns if is_number(a[c]))
    b = a.sample(60, random_state=1).assign(**{col: lambda d: d[col] + 7})
    people = pd.DataFrame({"손님": [f"P{i:03d}" for i in range(60)], "등급": ["가", "나", "다"] * 20})
    body = bundle_of(a=a, b=b, c=people)
    _, alone = read_table(body, "zip")
    offer = next(o for o in alone["combine_offers"] if o["part"] == "c.csv" and o["kind"] == "join")
    join = [{"part": offer["part"], "key": offer["key"]}]
    _, info = read_table(body, "zip", sheet=combine_name({"stack": ["a.csv", "b.csv"], "join": join}))
    assert info["combined"]["joined"]
    assert info["stacked_rewritten"] == alone["stacked_rewritten"] != []


@pytest.mark.parametrize("how", ["새 번호", "해마다 다시", "번호만 1부터"])
def test_new_records_with_the_same_columns_are_simply_stacked(how):
    a = numbered()
    if how == "새 번호":
        b = a.assign(번호=[f"K{i}" for i in range(len(a))])
    elif how == "해마다 다시":  # 같은 사람을 이듬해에 다시 적었다
        a, b = a.assign(해=2024), a.assign(해=2025)
    else:
        a = a.assign(번호=range(1, len(a) + 1))
        b = a.sample(300, random_state=2).assign(번호=range(1, 301))
    _, info = read_table(bundle_of(a=a, b=b), "zip")
    assert info["stacked"] and info["stacked_rewritten"] == []


def test_a_key_written_two_ways_inside_one_table_still_meets():
    a = pd.DataFrame({"기계": [f"P-{i % 40:02d}" if i < 300 else f"P{i % 40:02d}" for i in range(N)], "값": range(N)})
    b = pd.DataFrame({"기계": [f"P{i:02d}" for i in range(40)], "들인해": [2015 + i % 9 for i in range(40)]})
    [o] = offers_for(a, [("b.csv", b)])
    assert o["match"] == 1.0 and o["zeros"] == "form"
    # 기호가 놓인 자리가 다르면 다른 번호다
    c = pd.DataFrame({"기계": ["1-11", "11-1"] * 300, "값": range(N)})
    d = pd.DataFrame({"기계": ["111", *[str(900 + i) for i in range(30)]], "들인해": range(31)})
    assert not [o for o in offers_for(c, [("d.csv", d)]) if o.get("zeros") == "form"]


@pytest.mark.parametrize(
    "days, says",
    [(pd.date_range("2025-01-06", periods=30, freq="7D"), "월요일로만"),
     (pd.date_range("2024-01-01", periods=14, freq="MS"), "그 달의 1일"),
     (pd.date_range("2025-01-01", periods=30, freq="D"), None)],
)  # fmt: skip
def test_how_dates_are_spaced_is_told_to_the_ai(days, says):
    """'주시작일' 을 '공사가 시작된 날짜' 로 읽지 않게, 값이 어떤 간격으로 적혔는지 함께 보인다."""
    from pipelines.tabular_ml.diagnosis.column_checks import _describe_date_range

    text = _describe_date_range(pd.Series(days.repeat(3)))
    assert text.startswith(f"{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}")
    assert says in text if says else "로만" not in text


# ---------------------------------------------------------------------------
# 검증자가 찾은 반례 — 멀쩡한 표에서 틀린 말을 하지 않는다
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("odd, plain", [("1-12", "112"), ("1.5", "15"), ("-5", "5")])
def test_a_mark_between_digits_is_part_of_the_number(odd, plain):
    """1동 12호(1-12)와 112호는 다른 방이다."""
    rooms = [str(100 + i) for i in range(40)] + [plain]
    a = pd.DataFrame({"방": [*rooms, odd] * 15, "값": range(15 * 42)})
    b = pd.DataFrame({"방": list(dict.fromkeys(rooms)), "넓이": [20 + i % 9 for i in range(len(set(rooms)))]})
    assert not [o for o in offers_for(a, [("b.csv", b)]) if o.get("zeros") == "form"]


def test_a_steady_mark_in_one_file_still_meets_the_other():
    a = pd.DataFrame({"번호": [f"01-{i % 40:03d}" for i in range(N)], "값": range(N)})
    b = pd.DataFrame({"번호": [f"01{i:03d}" for i in range(40)], "들인해": [2015 + i % 9 for i in range(40)]})
    [o] = offers_for(a, [("b.csv", b)])
    assert o["match"] == 1.0


def rewritten(a, b):
    _, info = read_table(bundle_of(a=a, b=b), "zip")
    assert info["stacked"]
    return info["stacked_rewritten"]


def test_corrected_rows_are_found_in_less_tidy_files():
    a = numbered()
    col = next(c for c in a.columns if is_number(a[c]))
    fix = lambda d: d.assign(**{col: d[col] * 10})  # noqa: E731
    [x] = rewritten(a, fix(a.sample(4, random_state=1)))  # 고친 줄이 넷뿐
    assert (x["rows"], x["all"]) == (4, 4)
    new = numbered().tail(40).assign(번호=[f"K{i}" for i in range(40)])
    [x] = rewritten(a, pd.concat([fix(a.sample(30, random_state=1)), new]))  # 새 줄도 섞임
    assert (x["rows"], x["all"]) == (30, 70)
    [x] = rewritten(pd.concat([a, a.head(1)]), fix(a.sample(60, random_state=1)))  # 앞 파일에 겹친 줄 하나
    assert x["rows"] == 60
    two = a.assign(번호=[f"J{i // 3}" for i in range(N)], 순번=[i % 3 for i in range(N)])
    two = two[["번호", "순번", *[c for c in two.columns if c not in ("번호", "순번")]]]
    [x] = rewritten(two, fix(two.sample(60, random_state=1)))  # 두 열이 함께 번호
    assert x["rows"] == 60 and "번호" in x["key"] and "순번" in x["key"]


def test_a_monthly_list_of_the_same_people_covers_nearly_everyone():
    """다달이 다시 적은 명부인지 고친 줄인지 표만으로는 모른다 — 앞 파일을 거의 덮는다는 것을 함께 넘긴다."""
    a = numbered()
    col = next(c for c in a.columns if is_number(a[c]))
    [x] = rewritten(a, a.assign(**{col: a[col] + 1}))
    assert x["covered"] > 0.9


def test_shops_that_close_on_sundays_have_no_missing_zero():
    r = rng()
    days = pd.date_range("2025-01-01", periods=150)
    at = pd.MultiIndex.from_product([[f"S{i}" for i in range(12)], days]).to_frame(index=False)
    df = pd.DataFrame({"가게": at[0], "날": at[1], "손님": 1 + r.poisson(2, len(at)) + (r.random(len(at)) < 0.05) * 15})
    assert (
        column_relations.find_missing_zero_rows(df[df["날"].dt.dayofweek != 6], ["손님"], ["날"]) is None
    )  # 모두 일요일에 쉼
    own = df["가게"].str[1:].astype(int) % 7
    assert (
        column_relations.find_missing_zero_rows(df[df["날"].dt.dayofweek != own], ["손님"], ["날"]) is None
    )  # 가게마다 다른 날


def test_a_daily_ranking_has_no_missing_zero():
    r = rng()
    days = pd.date_range("2025-01-01", periods=120)
    rows = [(d, f"곡{k}", n + 1) for d in days for n, k in enumerate(r.permutation(25)[:15])]
    df = pd.DataFrame(rows, columns=["날", "곡", "순위"])
    assert column_relations.find_missing_zero_rows(df, ["순위"], ["날"]) is None


def test_two_columns_that_hardly_vary_do_not_make_a_steady_sum():
    r = rng()
    a = np.where(r.random(N) < 0.97, 1, r.integers(2, 6, N))
    b = np.where(r.random(N) < 0.985, 0, r.integers(1, 4, N))
    df = orders(수량=a, 쿠폰수=b)
    assert not any(
        {"수량", "쿠폰수"} <= set(x["columns"]) for x in column_relations.find_steady_sums(df, ["수량", "쿠폰수"])
    )


def test_a_capital_letter_does_not_let_two_rooms_meet():
    """A동 1-12 와 A동 112 는 다른 방이다. 대문자로 적어도 마찬가지다."""
    rooms = [f"A{100 + i}" for i in range(40)]
    a = pd.DataFrame({"방": [*rooms, "A1-12"] * 15, "값": range(15 * 41)})
    b = pd.DataFrame({"방": [f"A{100 + i}" for i in range(40)], "넓이": [20 + i % 9 for i in range(40)]})
    assert not [o for o in offers_for(a, [("b.csv", b)]) if o.get("zeros") == "form"]


def test_a_second_visit_is_marked_as_newly_dated():
    a = numbered().assign(방문일=pd.date_range("2025-01-01", periods=N).astype(str))
    col = next(c for c in a.columns if is_number(a[c]))
    again = a.sample(60, random_state=1)
    again = again.assign(**{col: again[col] + 3}, 방문일=pd.date_range("2027-01-01", periods=60).astype(str))
    assert all(x["dated"] for x in rewritten(a, again))
    [x] = rewritten(a, a.sample(60, random_state=1).assign(**{col: 7}))
    assert not x["dated"]


def test_a_big_whole_number_named_as_an_order_number_is_a_key():
    a = numbered()
    col = next(c for c in a.columns if is_number(a[c]))
    two = a.assign(주문번호=[10001 + i // 3 for i in range(N)], 순번=[i % 3 for i in range(N)]).drop(columns=["번호"])
    two = two[["주문번호", "순번", *[c for c in two.columns if c not in ("주문번호", "순번")]]]
    some = two.sample(60, random_state=1)
    [x] = rewritten(two, some.assign(**{col: some[col] * 10}))
    assert x["rows"] == 60 and "주문번호" in x["key"]


@pytest.mark.parametrize("last", [4, 5])
def test_missing_zeros_are_found_when_nobody_works_on_weekends(last):
    r = rng()
    days = pd.date_range("2025-01-01", periods=200)
    days = days[days.dayofweek <= last]
    at = pd.MultiIndex.from_product([[f"S{i}" for i in range(12)], days]).to_frame(index=False)
    df = pd.DataFrame({"가게": at[0], "날": at[1], "건수": r.poisson(1.5, len(at))})
    assert column_relations.find_missing_zero_rows(df, ["건수"], ["날"]) is None  # 0 이 적혀 있다
    found = column_relations.find_missing_zero_rows(df[df["건수"] > 0], ["건수"], ["날"])
    assert found and found["columns"] == ["건수"] and found["lost"] > 0


def test_a_rarely_used_ingredient_still_adds_up_to_the_same_total():
    r = rng()
    c = np.where(r.random(N) < 0.85, 0, r.integers(2, 15, N))
    a = np.round(r.uniform(20, 70, N), 1)
    df = orders(가=a, 나=np.round(100 - a - c, 1), 다=c)
    [x] = column_relations.find_steady_sums(df, ["가", "나", "다"])
    assert set(x["columns"]) == {"가", "나", "다"} and x["total"] == 100


@pytest.mark.parametrize("name", ["제작년도", "전월세구분", "사전날짜", "수직전압"])
def test_a_word_that_only_looks_like_last_month_is_not_earlier(name):
    assert not date_and_number_patterns.is_earlier(name)
    assert (
        date_and_number_patterns.is_earlier("전월 매출")
        and date_and_number_patterns.is_earlier("작년도_실적")
        and date_and_number_patterns.is_earlier("직전 분기 연체")
    )


def test_a_rating_is_not_a_count_without_zeros():
    r = rng()
    days = pd.date_range("2025-01-01", periods=120)
    at = pd.MultiIndex.from_product([[f"S{i}" for i in range(12)], days]).to_frame(index=False)
    df = pd.DataFrame({"가게": at[0], "날": at[1]})
    for p in ([0.05, 0.1, 0.2, 0.35, 0.3], [0.2] * 5):
        some = df.assign(평점=r.choice(5, len(df), p=p) + 1).sample(frac=0.7, random_state=0)
        assert column_relations.find_missing_zero_rows(some, ["평점"], ["날"]) is None


def test_dates_in_another_calendar_are_told_apart_from_shelf_numbers():
    r = rng()
    days = pd.Series(pd.date_range("2024-04-01", periods=300))
    era = days.map(lambda d: f"R{d.year - 2018}.{d.month}.{d.day}")
    assert "일본 연호" in explain_unread_dates(era) and "= 2024년" in explain_unread_dates(era)
    assert "불기" in explain_unread_dates(days.map(lambda d: f"{d.year + 543}-{d.month:02d}-{d.day:02d}"))
    assert "대만" in explain_unread_dates(days.map(lambda d: f"{d.year - 1911}/{d.month}/{d.day}"))
    shelf = pd.Series([f"{a}-{b}-{c}" for a, b, c in r.integers(1, 40, (300, 3))])
    assert explain_unread_dates(shelf) == "" and explain_unread_dates(pd.Series(["R6.4.1"] * 9)) == ""
    assert explain_unread_dates(days) == "" and explain_unread_dates(days.astype(str)) == ""


def test_a_length_of_time_written_in_words_is_told():
    r = rng()
    said = [f"{a}년 {b}개월" if a else f"{b}개월" if b else f"{c}일" for a, b, c in r.integers(0, [9, 12, 30], (N, 3))]
    [x] = [
        x
        for x in column_relations.write_relation_notes(orders(근속=said), ["주문일"], set())
        if x["code"] == "amount_words"
    ]
    assert "한 단위로" in x["text"] and x["columns"] == ["근속"]
    for other in (["서울 3구"] * N, [f"{i}호" for i in range(N)], [f"{i % 40} kg" for i in range(N)]):
        assert explain_written_amounts(pd.Series(other)) == ""


def test_repeated_people_without_an_id_are_told_and_do_not_stop_the_analysis():
    """번호 열이 없다고 분석할 수 없는 표가 되지는 않는다. 점수를 조심해 읽으라고 알린다."""
    r = rng()
    who = np.repeat(np.arange(60), 10)
    df = pd.DataFrame({"키": r.normal(170, 8, 60).round(1)[who], "나이": r.integers(20, 80, 60)[who],
                       "사는곳": r.choice(list("가나다라마"), 60)[who], "걸음수": r.integers(1000, 9000, 600),
                       "결과": r.choice(["예", "아니오"], 600)})  # fmt: skip
    d = diagnose_table(df, {}, target="결과")
    assert any(q["id"] == "hidden_entity" for q in d["questions"])
    d = diagnose_table(df, {}, target="결과", answers={"hidden_entity": "repeated"})
    assert not d["stopped_by_answer"] and any(f["code"] == "no_entity_id" for f in d["findings"])


def test_one_job_written_in_two_lines_is_told_by_its_number():
    jobs = [f"J{70000 + i}-1" for i in range(400)]
    halves = [f"J{70000 + i}-2" for i in range(0, 400, 9)]
    (x,) = date_and_number_patterns.find_split_numbers(pd.DataFrame({"번호": jobs + halves}), ["번호"])
    assert (x["groups"], x["rows"], x["example"]) == (len(halves), 2 * len(halves), ["J70000-1", "J70000-2"])
    # 모두 -1 뿐이거나, 손님마다 여러 번 온 차례이거나, 뒤가 차례가 아닌 번호는 아니다
    assert not date_and_number_patterns.find_split_numbers(pd.DataFrame({"번호": jobs}), ["번호"])
    visits = [f"P{i // 4:03d}-{i % 4 + 1}" for i in range(400)]
    lots = [f"L{i:04d}-{(i * 7) % 90}" for i in range(400)]
    assert not date_and_number_patterns.find_split_numbers(pd.DataFrame({"a": visits, "b": lots}), ["a", "b"])


def test_letters_typed_in_place_of_digits_are_told():
    codes = pd.Series(["K10"] * 50 + ["K1O"] * 9 + ["K01"] * 40 + ["K11"] * 30 + ["가마O"] * 5)
    assert [(x["a"], x["b"]) for x in find_similar_labels(codes)] == [("K10", "K1O")]
    assert find_similar_labels(pd.Series(["CO2"] * 9 + ["H2O"] * 9 + ["A1"] * 9 + ["AI"] * 9 + ["K1"] * 9)) == []
    assert find_similar_labels(pd.Series(["Молоко-A"] * 30 + ["Молоко-А"] * 5))[0]["look"]  # 뒤의 것은 키릴 문자


async def test_ai_saying_it_is_another_thing_still_asks_about_a_changed_name(tmp_path):
    w = make_runner(watched(), tmp_path, FakeAI("횟수", changed={"is": "other"}, over={"is": "cause"}))
    seen = {q for _, q in await go(w, {"changed:둘레": {"how": "no", "value": "same"}})}
    assert "changed:둘레" in seen and w.open_final_work().state["relations"]["changed:둘레"]["same"] == "same"


async def test_similar_names_stay_on_record_when_the_person_does_not_know(tmp_path):
    df = _weekly()
    df["솥"] = np.array(["K01", "K02", "K10", "K11"])[np.arange(len(df)) % 4]
    df.loc[df.index % 40 == 2, "솥"] = "K1O"
    w = make_runner(df, tmp_path, FakeAI(target="팔린수"))
    await go(w, {"same_labels": {"how": "unknown"}})
    assert "K10 / K1O" in w.open_final_work().state["relations"]["same_labels:솥"]["text"]
    assert any("K1O" in r for r in w.open_final_work().state["verdict"]["reasons"])


def test_one_row_in_the_middle_that_happens_to_add_up_is_not_a_total():
    """2,600줄 한가운데의 한 줄이 앞줄들의 합과 같은 것은 우연이다. 맨 끝의 한 줄은 합계일 수 있다."""
    from pipelines.tabular_ml.diagnosis.row_checks import find_unlabeled_totals

    rng = np.random.default_rng(11)
    df = pd.DataFrame({"양": rng.integers(100, 9000, 600), "돈": rng.integers(1000, 90000, 600)})
    middle, end = df.copy(), df.copy()
    middle.iloc[300] = df.iloc[296:300].sum()
    end.loc[600] = df.sum()
    assert find_unlabeled_totals(middle) == [] and find_unlabeled_totals(end) == [600]


@pytest.mark.parametrize("years", [1, 3])
def test_a_number_that_never_moves_over_years(years):
    """여러 해 온 손님의 나이가 한 살도 늘지 않았다. 한 해가 안 되는 표에서는 그대로여도 이상하지 않다."""
    r = rng()
    who = r.integers(0, 60, 1200)
    df = pd.DataFrame(
        {
            "손님": [f"P{w}" for w in who],
            "나이": r.integers(20, 90, 60)[who],
            "점수": r.integers(0, 40, 1200),
            "온날": pd.Timestamp("2022-01-01") + pd.to_timedelta(r.integers(0, 330 * years, 1200), unit="D"),
        }
    )
    found = column_relations.find_unchanged_for_years(df, ["나이", "점수"], ["손님"], "온날")
    assert [x["columns"] for x in found] == ([["나이"]] if years == 3 else [])
