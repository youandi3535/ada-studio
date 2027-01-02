"""열끼리·줄끼리 어긋난 곳을 찾는 계산. 문제가 있으면 찾고, 멀쩡한 표에서는 조용한지 함께 본다."""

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
from tools.table_combine import offers_for, worked_from
from tools.table_reader import read_table


def test_a_clean_table_has_nothing_to_tell():
    assert list_codes(orders()) == set()


def test_totals_that_do_not_add_up_are_counted():
    df = orders()
    df.loc[:29, "합계"] += 700
    (found,) = column_relations.find_broken_sums(df, ["재료비", "인건비", "합계"])
    assert (found["total"], found["rows"], set(found["parts"])) == ("합계", 30, {"재료비", "인건비"})


def test_a_total_of_many_parts_is_checked_too():
    r = np.random.default_rng(5)
    gases = {f"가스{i}": np.round(r.gamma(2, 10 * 3**i, 800), 1) for i in range(6)}
    df = pd.DataFrame({**gases, "온도": np.round(r.normal(60, 9, 800), 1)})
    df["전체"] = df[list(gases)].sum(axis=1).round(1)
    assert column_relations.find_broken_sums(df, list(df)) == []
    df.loc[:39, "전체"] *= 3
    df["가끔 재는 값"] = pd.Series(r.random(800)).where(r.random(800) < 0.1)
    (found,) = column_relations.find_broken_sums(df, list(df))
    assert (found["total"], found["rows"], set(found["parts"])) == ("전체", 40, set(gases))
    df["전체"] = r.gamma(2, 9000, 800).round(1)
    assert column_relations.find_broken_sums(df, list(df)) == []


def test_a_state_that_contradicts_its_date_is_counted():
    state = rng().choice(["완료", "진행중"], N)
    end = pd.Series(np.where(state == "완료", "2025-05-01", None), dtype=object)
    df = orders(상태=state, 완료일=end)
    assert "state" not in list_codes(df)
    df.loc[df.index[state == "완료"][:12], "완료일"] = None
    (found,) = [x for x in column_relations.find_state_breaks(df, list(df)) if x["column"] == "완료일"]
    assert (found["missing"], found["extra"], found["full"]) == (12, 0, ["완료"])


def test_another_unit_in_one_group_is_told_but_close_groups_are_not():
    df = orders()
    df["무게"] = rng().normal(60, 5, N)
    assert not column_relations.find_scale_by_kind(df, ["무게"], [])
    rooms = rng().integers(1, 9, N)  # 방이 많으면 넓은 것은 단위가 달라서가 아니다
    assert not column_relations.find_scale_by_kind(orders(방수=rooms, 넓이=rooms**2 * 9.5), ["방수", "넓이"], [])
    df.loc[df["지역"] == "부산", "무게"] *= 1000
    found = column_relations.find_scale_by_kind(df, ["무게"], [])
    assert found[0]["kind"] == "부산" and 900 < found[0]["times"] < 1100


def test_a_tick_column_keeps_its_place_and_its_blank_is_explained():
    df = orders(선물=pd.Series(np.where(rng().random(N) < 0.2, "V", None), dtype=object))
    (found,) = column_relations.find_tick_columns(df, list(df))
    assert found["column"] == "선물" and found["value"] == "V" and found["filled"] + found["blank"] == N
    assert not column_relations.find_tick_columns(df.assign(선물="V"), list(df))


def test_one_value_written_in_two_columns_is_told():
    left = rng().random(N) < 0.5
    v = rng().normal(50, 5, N)
    df = orders(옛무게=np.where(left, v, np.nan), 새무게=np.where(left, np.nan, v))
    assert [(x["a"], x["b"]) for x in column_relations.split_columns(df, list(df))] == [("옛무게", "새무게")]


def test_spellings_letters_and_piles():
    df = orders(지점=pd.Series([f"{i % 40 + 1:03d}" if i % 2 else f"{i % 37 + 1}" for i in range(N)], dtype=object))
    assert "spelling" in list_codes(df)
    df = orders()
    df["지역"] = df["지역"].astype(object)
    df.loc[:9, "지역"] = "¼\xad¿ï"
    assert "letters" in list_codes(df)
    joined = pd.Series(pd.Timestamp("2015-01-01") + pd.to_timedelta(rng().integers(0, 3500, N), "D"))
    assert not date_and_number_patterns.find_date_piles(orders(가입일=joined), ["가입일"])
    unknown = joined.where(rng().random(N) > 0.2, pd.to_datetime(joined.dt.year.astype(str) + "-01-01"))
    assert date_and_number_patterns.find_date_piles(orders(가입일=unknown), ["가입일"])[0]["value"] == "해마다 1월 1일"


def test_a_missing_month_is_told_but_weekly_holidays_are_not():
    days = pd.Series(pd.date_range("2025-01-01", periods=300))
    assert date_and_number_patterns.find_missing_days(days[days.dt.dayofweek != 6]) is None
    found = date_and_number_patterns.find_missing_days(days[(days < "2025-04-01") | (days > "2025-05-10")])
    assert (found["from"], found["to"], found["days"]) == ("2025-04-01", "2025-05-10", 40)


@pytest.mark.parametrize(
    "every, lost, said",
    [("MS", ["2024-07-01", "2024-08-01"], ["2024년 7월", "2024년 8월"]), ("QS", ["2024-04-01"], ["2024년 4월"]),
     ("YS", ["2024-01-01"], ["2024년"])],
)  # fmt: skip
def test_a_month_quarter_or_year_missing_for_everyone_is_named(every, lost, said):
    times = pd.Series(pd.date_range("2016-01-01", "2026-12-01", freq=every).repeat(20))
    assert date_and_number_patterns.find_missing_periods(times) is None
    left = times[~times.isin(pd.to_datetime(lost))]
    assert date_and_number_patterns.find_missing_periods(left)["names"] == said
    apart = pd.DataFrame({"연도": left.dt.year, "월": left.dt.month, "값": range(len(left))}).reset_index(drop=True)
    (told,) = [x for x in column_relations.write_relation_notes(apart, [], set()) if x["code"] == "gap"]
    assert told["warn"] and said[0] in told["text"]


def test_times_in_mixed_zones_do_not_stop_the_checks():
    mixed = pd.Series(["2025-03-01T09:00:00+09:00", "2025-03-01T00:00:00Z"] * (N // 2), dtype=object)
    assert isinstance(column_relations.write_relation_notes(orders(시각=mixed), ["주문일", "시각"], set()), list)


def test_a_meter_that_only_rises_and_a_repeated_total():
    df = orders(계량기=np.cumsum(rng().integers(1, 9, N)) + 1000.0)
    df = df.drop_duplicates("주문일")
    assert date_and_number_patterns.find_rising_columns(df, ["계량기", "재료비"], ["주문일"]) == ["계량기"]
    group = np.repeat(np.arange(N // 3), 3)
    df = orders(묶음=[f"G{g:04d}" for g in group], 묶음총액=(rng().integers(1, 900, N // 3) * 100)[group])
    assert column_relations.find_repeated_in_group(df, ["재료비", "묶음총액"], ["묶음"])[0]["columns"] == ["묶음총액"]


def test_blanks_that_follow_the_result():
    y = pd.Series(rng().choice(["예", "아니오"], N))
    hole = np.where(y == "예", rng().random(N) < 0.6, rng().random(N) < 0.05)
    df = orders(결과=y, 혈압=np.where(hole, np.nan, 120.0), 체온=np.where(rng().random(N) < 0.3, np.nan, 36.5))
    assert [x["column"] for x in column_relations.find_blanks_by_result(df, "결과", list(df))] == ["혈압"]


@pytest.mark.parametrize(
    ("texts", "read"),
    [(["△1,200", "300"], ["-1,200", "300"]), (["▲3", "▼5"], None), (["300", "5"], None), (["△ (주)한빛"], None)],
)
def test_a_triangle_is_a_minus_only_when_it_is_not_an_arrow(texts, read):
    assert triangles_first(texts) == read


def test_numbers_that_name_a_kind_and_names_that_lie():
    assert (
        is_category_number("'병동 코드'")
        and is_category_number("", "dept_cd")
        and not is_category_number("불만 점수", "x_cd")
    )
    amounts = pd.Series(rng().integers(30, 4000, N) * 50)
    assert is_not_a_date(amounts, "", "입금일") and is_not_a_date(amounts, "date", "paid")
    assert not is_not_a_date(pd.Series([20250101, 20250203]), "date", "입금일")
    assert not is_not_a_date(pd.Series([20, 22, 19]), "", "근무일") and not is_not_a_date(amounts, "amount", "입금액")


def test_rows_already_split_for_training_are_known_by_their_values():
    assert is_split_ready(pd.Series(["train", "valid", "Test", None])) and is_split_ready(
        pd.Series(["학습용", "평가용"])
    )
    assert not is_split_ready(pd.Series(["시험", "시험"])) and not is_split_ready(pd.Series(["평가", "승진"]))


# ---- 단계에서 ---------------------------------------------------------------
async def test_what_does_not_fit_reaches_the_verdict_and_stage_two(tmp_path):
    r = rng()
    df = repairs(할인=pd.Series(np.where(r.random(N) < 0.2, "V", None), dtype=object))
    df["부품비"], df["공임"] = r.integers(10, 90, N) * 100, r.integers(10, 90, N) * 100
    df["청구액"] = df["부품비"] + df["공임"]
    df.loc[:39, "청구액"] += 1000
    w = make_runner(df, tmp_path, NamedAI(target="고장여부"))
    await go(w)
    state = build_next_stage_input(w.now)["plan"]
    assert {"columns", "text", "warn"} <= set(state["relations"]["sums:청구액"])
    assert "하나뿐인 표시 열" in state["blank_why"]["할인"]["why"]
    assert any("청구액" in t for t in build_next_stage_input(w.now)["verdict"]["reasons"])


def test_files_zipped_together_are_offered_to_be_joined():
    """묶어 올린 파일도 따로 올린 파일처럼 이을 수 있는지 본다. 앞자리 0 을 잃은 번호도 짝을 찾는다."""
    r, body = rng(), io.BytesIO()
    main = repairs(기계번호=[f"{x:05d}" for x in r.integers(1, 80, N)])
    other = pd.DataFrame({"기계번호": range(1, 81), "제조사": r.choice(["가온", "나래"], 80)})
    with zipfile.ZipFile(body, "w") as z:
        z.writestr("수리.csv", main.to_csv(index=False))
        z.writestr("기계.csv", other.to_csv(index=False))
    df, info = read_table(body.getvalue(), "zip")
    offers = info["combine_offers"]
    assert "기계" in str(offers) and "제조사" not in df.columns and len(df) == N


async def test_a_schedule_of_coming_days_stops_in_the_first_step(tmp_path):
    df = repairs()
    df.insert(1, "경기일", (pd.Timestamp.now().normalize() + pd.to_timedelta(np.arange(N) % 90 + 3, "D")).astype(str))
    first = {"goal": "", "row": "경기 하나", "shape": "planned", "shape_why": "앞날의 경기"}
    w = make_runner(df, tmp_path, FakeAI(target="고장여부", first=first))
    await w.run_until_blocked()
    (a,) = w.asks
    assert a["id"] == "row_shape" and a["suggest"] == "planned" and "오늘보다 뒤" in a["why"]
    await w.accept_and_run("file", {"row_shape": {"how": "yes", "value": "planned"}})
    assert "계획표" in w.stopped and len(w.records.done) == 0


async def test_a_record_with_only_an_expiry_date_is_not_called_a_schedule(tmp_path):
    """날짜가 만기일뿐이면 날짜만으로는 알 수 없다. 묻되 어느 쪽도 권하지 않는다."""
    later = (pd.Timestamp.now().normalize() + pd.to_timedelta(np.arange(N) % 90 + 3, "D")).astype(str)
    w = make_runner(repairs(보증만기=later), tmp_path, FakeAI(target="고장여부"))
    await w.run_until_blocked()
    (a,) = w.asks
    assert a["id"] == "row_shape" and a["suggest"] is None and not a["guess"] and "만기일" in a["why"]


@pytest.mark.parametrize("past", ["03.12.2025", "202503", 202503, "20250312", "2025.03.12"])
async def test_a_past_date_written_any_way_shows_the_rows_already_happened(tmp_path, past):
    later = (pd.Timestamp.now().normalize() + pd.to_timedelta(np.arange(N) % 90 + 3, "D")).astype(str)
    df = repairs(보증만기=later, 가입일=[past] * N)
    assert {x["column"]: x["ahead"] for x in date_and_number_patterns.measure_future_share(df, "2026-12-28")}[
        "가입일"
    ] == 0
    few = pd.Series(later).where(np.arange(N) % 50 == 0)  # 거의 비어 있는 다음점검일은 근거가 되지 못한다
    w = make_runner(repairs(다음점검일=few), tmp_path, FakeAI(target="고장여부"))
    await w.run_until_blocked()
    assert not any(a["id"] == "row_shape" for a in w.asks)


def test_kinds_that_give_way_to_new_ones_on_a_day_are_found():
    df = watched()
    [x] = column_relations.find_changed_names(df, ["둘레", "밤수"], "날")
    assert x["gone"] == ["숲"] and set(x["new"]) == {"활엽수림", "침엽수림"}
    assert x["until"] < pd.Timestamp("2024-06-01") <= x["since"]


@pytest.mark.parametrize("kinds", ["steady", "season", "year", "rare"])
def test_kinds_that_only_follow_the_calendar_are_not_changed_names(kinds):
    df = watched()
    rng = np.random.default_rng(0)
    df["둘레"] = {
        "steady": rng.choice(["가", "나"], len(df)),
        "season": df["날"].dt.quarter.map({1: "겨울", 2: "봄", 3: "여름", 4: "가을"}),
        "year": df["날"].dt.year,
        "rare": np.where(np.arange(len(df)) == 5, "하나", "가"),
    }[kinds]
    assert column_relations.find_changed_names(df, ["둘레"], "날") == []


def test_a_count_that_grows_with_how_long_it_was_watched_is_found():
    df = watched()
    [x] = column_relations.find_proportional_amounts(df["횟수"], df, ["밤수", "높이"])
    assert x["column"] == "밤수" and x["high"][1] > 5 * x["low"][1]
    assert (
        column_relations.find_proportional_amounts(
            pd.Series(np.random.default_rng(0).poisson(9, len(df)), name="횟수"), df, ["밤수", "높이"]
        )
        == []
    )


async def test_a_changed_name_is_told_and_asked_only_when_the_meaning_is_unclear(tmp_path):
    df = watched()
    w = make_runner(df, tmp_path / "a", FakeAI("횟수", changed={"is": "same"}, over={"is": "over"}))
    seen = await go(w)
    notes = w.open_final_work().state["relations"]
    assert "숲" in notes["changed:둘레"]["text"] and notes["changed:둘레"]["same"] == "same"
    assert "changed:둘레" not in {q for _, q in seen}
    assert "밤수" in notes["over:횟수:밤수"]["text"] and w.open_final_work().state["target"] == "횟수"
    w = make_runner(df, tmp_path / "b", FakeAI("횟수", changed={"is": "unsure"}, over={"is": "cause"}))
    seen = await go(w, {"changed:둘레": {"how": "no", "value": "other"}})
    notes = w.open_final_work().state["relations"]
    assert "changed:둘레" in {q for _, q in seen} and notes["changed:둘레"]["same"] == "other"
    assert not any(k.startswith("over:횟수") for k in notes)


async def test_a_sheet_that_nothing_links_to_is_named_when_left_out(tmp_path):
    main = pd.DataFrame({"무게": rng().normal(20, 3, 300).round(2), "합격": rng().choice(["예", "아니오"], 300)})
    menu = pd.DataFrame({"점심": ["국수", "밥"] * 20, "저녁": ["떡", "죽"] * 20})
    out = io.BytesIO()
    with pd.ExcelWriter(out) as x:
        main.to_excel(x, sheet_name="검사", index=False)
        menu.to_excel(x, sheet_name="차림표", index=False)
    w = make_runner(out.getvalue(), tmp_path, FakeAI("합격"))
    w.fmt = "xlsx"
    await go(w)
    told = [c["text"] for e in w.records.done for c in e["body"]["checks"] if c["name"] == "쓰지 않는 표"]
    assert told and "차림표" in told[0]


def test_a_meter_that_piles_up_per_machine_and_starts_again():
    n, machines = 60, 12
    base = pd.DataFrame(
        {
            "시각": np.tile(pd.date_range("2025-01-01", periods=n, freq="4h"), machines),
            "기계": np.repeat([f"M{i:02d}" for i in range(machines)], n),
            "온도": rng().normal(20, 3, n * machines).round(2),
        }
    )
    use = rng().uniform(1, 9, (machines, n)).round(2)
    pile = use.cumsum(axis=1) + (np.arange(machines) * 700)[:, None]
    pile[3, 30:] = use[3, 30:].cumsum()
    df = base.assign(전력=pile.ravel().round(2)).sample(frac=1, random_state=1).reset_index(drop=True)
    (x,) = date_and_number_patterns.find_cumulative_columns(df, ["온도", "전력"], ["시각"], ["기계"])
    assert (x["column"], x["by"], x["again"]) == ("전력", "기계", ["M03"])
    (told,) = [x for x in column_relations.write_relation_notes(df, ["시각"], set()) if x["code"] == "rising"]
    assert told["warn"] and "M03" in told["text"] and "쌓" in told["text"]
    held = df.assign(전력=df["기계"].str[1:].astype(int) * 700.0 + rng().normal(0, 5, len(df)))
    assert date_and_number_patterns.find_cumulative_columns(held, ["온도", "전력"], ["시각"], ["기계"]) == []


def test_new_scale_from_a_day_is_found_but_seasons_are_not():
    df = _weekly()
    late = df["주"] >= "2024-10-07"
    assert date_and_number_patterns.find_level_shifts(df, ["점수", "기온", "팔린수"], "주") == []
    df.loc[late, "점수"] = df.loc[late, "점수"] * 20 - 3
    [x] = date_and_number_patterns.find_level_shifts(df, ["점수", "기온", "팔린수"], "주")
    assert (x["column"], str(x["from"])[:10], x["to"], x["rows"]) == ("점수", "2024-10-07", None, int(late.sum()))


def test_other_unit_only_in_the_middle_is_found():
    df = _weekly()
    span = df["주"].between("2024-06-03", "2024-08-26")
    df["무게"] = np.random.default_rng(1).normal(50, 5, len(df))
    df.loc[span, "무게"] *= 1000
    [x] = date_and_number_patterns.find_level_shifts(df, ["무게", "팔린수"], "주")
    assert (str(x["from"])[:10], str(x["to"])[:10], x["rows"]) == ("2024-06-03", "2024-08-26", int(span.sum()))


def test_slow_growth_is_not_a_new_scale():
    df = _weekly()
    week = df.groupby("기계").cumcount()
    df["값"] = 10 * 1.06**week * np.random.default_rng(2).normal(1, 0.05, len(df))
    assert date_and_number_patterns.find_level_shifts(df, ["값"], "주") == []


def _swapped(df):
    df = df.copy()
    now = (df["기계"] == "V007") & (df["주"] >= "2024-08-05")
    df.loc[now, ["자리", "모델", "놓은해"]] = ["새자리", "새모델", 2024]
    return df


def test_number_used_again_by_another_thing_is_found():
    df = _weekly()
    names = ["기계", "자리", "모델", "놓은해", "점수", "팔린수"]
    assert date_and_number_patterns.find_reused_numbers(df, names, "주") is None
    x = date_and_number_patterns.find_reused_numbers(_swapped(df), names, "주")
    assert x["by"] == "기계" and [f["who"] for f in x["found"]] == ["V007"]
    assert str(x["found"][0]["since"])[:10] == "2024-08-05" and len(x["found"][0]["columns"]) == 3
    moved = df.copy()  # 자리만 옮긴 기계는 다른 기계라고 의심하지 않는다
    moved.loc[(moved["기계"] == "V007") & (moved["주"] >= "2024-08-05"), "자리"] = "새자리"
    assert date_and_number_patterns.find_reused_numbers(moved, names, "주") is None


@pytest.mark.asyncio
def _why(change):
    df = _weekly()
    df["양"] = np.random.default_rng(6).normal(50, 8, len(df)).round(2)
    df["양"] = change(df["양"], df["주"])
    (x,) = date_and_number_patterns.find_level_shifts(df, ["양"], "주")
    return date_and_number_patterns.explain_level_shift(df["양"], df["주"], x)[0]


def test_why_a_number_moved_is_guessed_only_when_the_values_show_it():
    since = "2024-10-07"
    assert _why(lambda v, day: v.where(day < since, v * 100)) == "changed"
    assert _why(lambda v, day: v.where(day < since, 0)) == "not_yet"
    assert _why(lambda v, day: v.where(day < since, v * 7)) == ""  # 7배는 단위 바꿈이 아니다. 사람에게 까닭을 묻는다


async def test_rows_not_filled_in_yet_are_kept_apart(tmp_path):
    df = _weekly()
    df["팔린수"] = df["팔린수"].where(df["주"] < "2024-10-07", 0)
    w = make_runner(df, tmp_path, FakeAI(target="팔린수"))
    seen = {q for _, q in await go(w)}
    assert "level:팔린수" in seen
    assert w.open_final_work().state["not_yet"] == {"date": "주", "from": "2024-10-07"}
    # 그 줄의 0 을 두고 '기준이 바뀌었다'거나 '결과가 덜 정해졌다'고 또 말하지 않는다
    texts = [c["text"] for x in build_screen_view(w)["steps"] for c in x["checks"]]
    assert not any("옮겨 앉음" in t or "뚜렷이 낮" in t for t in texts)


def test_the_side_with_fewer_rows_is_the_one_that_changed():
    df = _weekly()
    df["양"] = np.where(df["주"] < "2024-10-07", 50.0, 5000.0) + np.random.default_rng(1).normal(0, 3, len(df))
    (x,) = date_and_number_patterns.find_level_shifts(df, ["양"], "주")
    early = {**x, "from": None, "to": pd.Timestamp("2024-09-30"), "rows": 1600, "before": 5000.0, "after": 50.0}
    turned = _pick_shorter_side(early, df["주"], df["양"])
    assert (str(turned["from"])[:10], turned["to"], turned["rows"], turned["after"]) == (
        "2024-10-07",
        None,
        800,
        5000.0,
    )
    assert _pick_shorter_side(x, df["주"], df["양"]) == x


def test_one_kind_on_another_scale_is_told_even_with_zeros():
    r = np.random.default_rng(4)
    df = pd.DataFrame({"지점": r.choice(list("가나다라"), N), "비율": (r.beta(2, 3, N) * 100).round(1)})
    df.loc[r.random(N) < 0.1, "비율"] = 0
    assert not column_relations.find_scale_by_kind(df, ["비율"], [])
    df.loc[df["지점"] == "나", "비율"] /= 100
    assert [(x["column"], x["kind"]) for x in column_relations.find_scale_by_kind(df, ["비율"], [])] == [("비율", "나")]


async def test_new_scale_and_passed_on_number_are_asked_and_kept(tmp_path):
    df = _swapped(_weekly())
    late = df["주"] >= "2024-10-07"
    df.loc[late, "점수"] = df.loc[late, "점수"] * 20 - 3
    ai = FakeAI(target="팔린수")
    w = make_runner(df, tmp_path, ai)
    seen = await go(w, {"passed_on:기계": {"how": "no", "value": "other"}})
    ids = {q for _, q in seen}
    assert {"level:점수", "passed_on:기계"} <= ids
    assert not any(
        q.startswith(("range:점수", "scale:점수")) for q in ids
    )  # 바뀐 기준을 잘못 적힌 값이냐고 묻지 않는다
    odd = next(x for x in build_screen_view(w)["steps"] if x["id"] == "odd")
    assert not any("동떨어진" in c["text"] and "점수" in c["text"] for c in odd["checks"])
    notes = w.open_final_work().state["relations"]
    # 20배는 흔한 단위 바꿈이 아니다 — 까닭을 권하지 않고, 답이 없으면 까닭을 모른다고 적는다
    assert notes["level:점수"]["same"] is None and "2024-10-07" in notes["level:점수"]["text"]
    assert notes["passed_on:기계"]["same"] == "other" and "V007" in notes["passed_on:기계"]["text"]


def test_blanks_only_before_a_day_are_told_with_the_day():
    df = _weekly()
    df["검사"] = np.random.default_rng(3).normal(9, 1, len(df)).round(1)
    assert date_and_number_patterns.find_blank_span(df, "검사", "주") is None
    df.loc[df["주"] < "2024-06-03", "검사"] = np.nan
    x = date_and_number_patterns.find_blank_span(df, "검사", "주")
    assert x["from"] is None and str(x["to"])[:10] == "2024-05-27"
    df["검사"] = np.where(np.random.default_rng(4).random(len(df)) < 0.4, np.nan, 5.0)
    assert date_and_number_patterns.find_blank_span(df, "검사", "주") is None


async def test_when_the_blanks_are_is_written_in_the_blank_step(tmp_path):
    df = _weekly()
    df["검사"] = np.random.default_rng(3).normal(9, 1, len(df)).round(1)
    df.loc[df["주"] < "2024-06-03", "검사"] = np.nan
    w = make_runner(df, tmp_path, FakeAI(target="팔린수"))
    await go(w)
    assert "2024-05-27 까지" in w.open_final_work().state["blank_why"]["검사"]["why"]


def test_two_seasons_are_not_a_changed_name():
    df = _weekly()
    df["계절"] = np.where(df["주"] < "2024-08-05", "봄", "가을")
    assert column_relations.find_changed_names(df, ["계절"], "주") == []


def test_running_total_is_found_by_whichever_day_orders_it():
    df = _weekly()
    df["쌓인양"] = np.random.default_rng(3).gamma(2, 5, len(df)).round(1)
    df["쌓인양"] = df.groupby("기계")["쌓인양"].cumsum()
    df["설치일"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(df["기계"].str[1:].astype(int), unit="D")
    [x] = date_and_number_patterns.find_cumulative_columns(
        df.sample(frac=1, random_state=1), ["쌓인양"], ["설치일", "주"], ["기계"]
    )
    assert (x["date"], x["by"]) == ("주", "기계")


@pytest.mark.parametrize("value", ["측정", "추정"])
async def test_filled_in_is_never_the_usual_value(tmp_path, value):
    df = _weekly()
    df["방법"] = np.where(np.arange(len(df)) % 10 == 0, "추정", "측정")
    w = make_runner(
        df, tmp_path, FakeAI(target="팔린수", filled={"found": {"column": "방법", "value": value}}), look_deep=True
    )
    await go(w)
    assert ("filled:방법" in (w.open_final_work().state.get("relations") or {})) == (value == "추정")


# ---------------------------------------------------------------------------
# 쉰 날의 몫, 결과를 말해 주는 값 하나, 예보와 나란한 실제 값, 통계 결과표
# ---------------------------------------------------------------------------
def _daily(piled=True, seed=5):
    r = np.random.default_rng(seed)
    days = pd.DataFrame({"날짜": pd.date_range("2023-01-02", periods=420, freq="D")})
    days = days[days["날짜"].dt.dayofweek < 5].reset_index(drop=True)
    monday = days["날짜"].dt.dayofweek == 0
    days["예보기온"] = (12 + 9 * np.sin(days.index / 40) + r.normal(0, 2, len(days))).round(1)
    days["실제기온"] = (days["예보기온"] + r.normal(0, 1, len(days))).round(1)
    days["접수건수"] = r.poisson(np.where(monday & piled, 90, 30))
    return days


def test_days_off_and_the_day_that_holds_their_share():
    found = date_and_number_patterns.find_weekdays_off(_daily(), "날짜", ["예보기온", "접수건수"])
    assert (found["off"], found["after"], [x["column"] for x in found["piled"]]) == (["토", "일"], "월", ["접수건수"])
    assert date_and_number_patterns.find_weekdays_off(_daily(piled=False), "날짜", ["접수건수"])["piled"] == []
    twice = pd.DataFrame({"날짜": pd.date_range("2023-01-02", periods=420)})  # 월·목에 쉬고 화요일에만 모아 적었다
    twice = twice[~twice["날짜"].dt.dayofweek.isin([0, 3])].reset_index(drop=True)
    twice["건수"] = np.random.default_rng(1).poisson(np.where(twice["날짜"].dt.dayofweek == 1, 60, 30))
    x = date_and_number_patterns.find_weekdays_off(twice, "날짜", ["건수"])
    assert (x["off"], x["before"], x["after"], len(x["piled"])) == (["월", "목"], ["월"], "화", 1)
    whole = pd.DataFrame({"날짜": pd.date_range("2023-01-02", periods=200), "값": range(200)})
    assert date_and_number_patterns.find_weekdays_off(whole, "날짜", ["값"]) is None
    weekly = pd.DataFrame({"날짜": pd.date_range("2023-01-02", periods=80, freq="7D"), "값": range(80)})
    assert (
        date_and_number_patterns.find_weekdays_off(weekly, "날짜", ["값"]) is None
    )  # 주마다 한 번 적은 표에는 쉰 요일이 없다


def test_actual_value_written_beside_its_forecast():
    assert date_and_number_patterns.find_actual_after_plan(_daily(), {}) == [
        {"column": "실제기온", "planned": "예보기온"}
    ]
    assert date_and_number_patterns.find_actual_after_plan(_daily().drop(columns="예보기온"), {}) == []
    before = _daily().rename(columns={"예보기온": "지난달목표", "실제기온": "지난달실적"})
    assert date_and_number_patterns.find_actual_after_plan(before, {}) == []  # 지난달 것은 이미 아는 값이다
    apart = _daily().assign(실제기온=np.random.default_rng(1).normal(12, 9, len(_daily())))
    assert date_and_number_patterns.find_actual_after_plan(apart, {}) == []  # 서로 다른 것을 잰 값이다


def _parcels(seed=8, n=1200):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"칸": r.choice(["A", "B", "C", "D"], n), "늦음": r.choice(["예", "아니요"], n, p=[0.3, 0.7])})
    late = df.index[df["늦음"] == "예"][:60]
    return df, late


def test_one_value_that_tells_the_result_is_found():
    df, late = _parcels()
    assert column_relations.find_revealing_values(df, "늦음", ["칸"]) == []
    df.loc[late, "칸"] = "추적중"
    [x] = column_relations.find_revealing_values(df, "늦음", ["칸"])
    assert (x["column"], x["value"], x["rows"], x["result"]) == ("칸", "추적중", 60, "예")


@pytest.mark.asyncio
async def test_days_off_and_telling_value_reach_stage_two(tmp_path):
    df, late = _parcels(n=len(_daily()))
    df = _daily().assign(칸=df["칸"], 늦음=df["늦음"], 무게=np.random.default_rng(2).normal(5, 1, len(df)).round(2))
    df.loc[late, "칸"] = "추적중"
    w = make_runner(df, tmp_path, FakeAI(target="늦음"))
    seen = await go(w, {})
    assert ("odd", "days_off:날짜") in seen
    state, note = w.open_final_work().state, w.open_final_work().state["relations"]["days_off:날짜"]
    assert note["same"] == "sum" and "접수건수" in note["text"]
    assert "추적중" in state["look_into"]["칸"] and state["look_when"]["칸"] != "before"
    assert "예보기온" in state["look_into"]["실제기온"]


@pytest.mark.parametrize("names", [("p값", "보정p값", "표준오차", "검정값"), ("pvalue", "padj", "lfcSE", "stat")])
def test_a_table_of_test_results_is_told_from_records(names):
    r = np.random.default_rng(4)
    df = pd.DataFrame({"이름": [f"G{i}" for i in range(300)], "길이": r.integers(100, 9000, 300)})
    assert find_test_results(df.assign(p값=r.random(300), 온도=1.5)) == {}  # p값 하나만으로는 말하지 않는다
    assert find_test_results(df.assign(t_score=r.normal(50, 9, 300), 점수=3, 통계점수=r.integers(0, 100, 300))) == {}
    for n in names:
        df[n] = r.random(300).round(4)
    assert set(find_test_results(df).values()) == set(names)


@pytest.mark.asyncio
async def test_a_table_of_test_results_is_asked_in_the_first_step(tmp_path):
    r = np.random.default_rng(4)
    df = pd.DataFrame({"유전자": [f"G{i}" for i in range(300)], "길이": r.integers(100, 9000, 300)})
    df = df.assign(표준오차=r.random(300).round(3), 검정값=r.normal(0, 1, 300).round(2), p값=r.random(300).round(4))
    w = make_runner(df, tmp_path, FakeAI(target="길이"))
    seen = await go(w)  # 까닭과 반대인 답을 권하지 않는다. '네' 면 여기서 끝난다
    assert seen == [("file", "row_shape")] and w.stopped


def test_values_kept_without_asking_are_not_called_a_problem():
    df = _daily().assign(넓이=np.random.default_rng(6).gamma(1.2, 4, len(_daily())).round(2))
    for high, level in ((6.0, "info"), (25.0, "caution")):  # 벗어난 줄이 많으면 AI 의 짐작이 틀린 것으로 본다
        said = [{"column": "넓이", "doubt": "range", "why": "", "low": 0.0, "high": high}]
        report = diagnose_table(df, {}, target="접수건수", extra_questions=said)
        levels = [f["level"] for f in report["findings"] if f["code"] == "impossible" and "넓이" in f["columns"]]
        assert levels == [level], (high, levels)


# ---------------------------------------------------------------------------
# 사실과 다른 말을 하지 않는다
# ---------------------------------------------------------------------------
def _harvest(seed=11, n=900):
    r = np.random.default_rng(seed)
    bed = r.integers(1, 31, n)
    df = pd.DataFrame({"밭번호": [f"S{b:02d}" for b in bed], "일한사람수": r.integers(1, 6, n)})
    return df.assign(거둔소금=(bed * 7 + r.normal(80, 20, n)).round(0), 등급=r.choice(["상", "중", "하"], n))


def test_a_file_that_already_holds_the_average_of_the_answer_is_named():
    df = _harvest()
    of = df.groupby("밭번호")
    means = of["거둔소금"].mean().round(1).rename("평균").reset_index()
    best = (df["등급"] == "상").groupby(df["밭번호"]).mean().round(3).rename("상등급률").reset_index()
    size = pd.DataFrame({"밭번호": means["밭번호"], "넓이": np.random.default_rng(1).integers(200, 900, len(means))})
    offers = offers_for(df, [("평균.csv", means), ("등급률.csv", best), ("목록.csv", size.merge(means))])
    assert [[(w["column"], w["of"], w["how"]) for w in o["worked"]] for o in offers] == [
        [("평균", "거둔소금", "평균 낸")],
        [("상등급률", "등급", "'상' 의 몫을 센")],
        [("평균", "거둔소금", "평균 낸")],
    ]
    assert [_guess_join_way(o)["value"] for o in offers] == ["skip", "skip", "link"]
    [plain] = offers_for(df, [("목록.csv", size)])
    assert plain["worked"] == [] and _guess_join_way(plain)["value"] == "join"


def test_a_price_or_a_set_point_is_not_called_an_average():
    r = np.random.default_rng(0)
    who, i = [f"P{k}" for k in range(40)], r.integers(0, 40, 2400)
    price, set_to = r.integers(10, 900, 40) * 100, r.integers(18, 27, 40)
    base = pd.DataFrame({"번호": [who[k] for k in i], "단가": price[i], "잰온도": set_to[i] + r.normal(0, 0.8, 2400)})
    lists = pd.DataFrame({"번호": who, "정가": price, "설정온도": set_to})
    assert worked_from(base, lists, "번호", "번호", ["정가", "설정온도"]) == []
    base["판매액"] = (base["단가"] * r.uniform(0.7, 1.0, 2400)).round(0)
    lists["평균판매액"] = base.groupby("번호")["판매액"].mean().round(0).reindex(who).to_numpy()
    [x] = worked_from(base, lists, "번호", "번호", ["정가", "설정온도", "평균판매액"])
    assert (x["column"], x["of"]) == ("평균판매액", "판매액")


def test_minutes_that_passed_midnight():
    r = np.random.default_rng(2)
    wait = r.integers(30, 330, 500).astype(float)
    assert explain_over_midnight(wait) is None
    assert explain_over_midnight([*wait, *(wait[:40] - 1440)]) == ("분", wait[:40].min(), wait[:40].max())
    assert explain_over_midnight([*wait, *r.integers(-20, 0, 40)]) is None  # 일찍 온 것은 자정과 관계없다
    sold = r.integers(100, 1400, 500).astype(float)
    assert explain_over_midnight([*sold, *-sold[sold > 800][:40]]) is None  # 되돌려 준 돈


def test_a_date_that_most_kinds_may_have_is_not_a_broken_promise():
    r = np.random.default_rng(3)
    df = pd.DataFrame({"칸": r.choice(["앞", "뒤", "추적중"], 900, p=[0.45, 0.45, 0.1]), "값": r.normal(size=900)})
    df["찾은날"] = np.where((r.random(900) < 0.12) | (df["칸"] == "추적중"), "2025-01-03", None)
    assert column_relations.find_state_breaks(df, ["칸", "찾은날"]) == []
    df["찾은날"] = np.where((r.random(900) < 0.01) | (df["칸"] == "추적중"), "2025-01-03", None)
    assert [x["by"] for x in column_relations.find_state_breaks(df, ["칸", "찾은날"])] == ["칸"]
    state = np.array(["완료"] * 950 + ["대기"] * 50)  # 기다리는 줄이 적어도 빠뜨린 완료일은 짚는다
    day = pd.Series(["2025-01-01"] * 1000).where((np.arange(1000) >= 100) & (state == "완료"))
    [x] = column_relations.find_state_breaks(pd.DataFrame({"상태": state, "완료일": day}), ["상태", "완료일"])
    assert (x["missing"], x["extra"]) == (100, 0)


def test_values_over_many_digits_are_not_another_unit():
    r = np.random.default_rng(4)
    p = 10 ** r.uniform(-9, 0, 900)
    df = pd.DataFrame({"p값": p, "차이": np.where(p < 0.01, "예", "아니요"), "무게": r.normal(50, 5, 900)})
    assert column_relations.find_scale_by_kind(df, ["p값", "무게"], []) == []
    df.loc[df["차이"] == "예", "무게"] *= 1000
    assert [x["column"] for x in column_relations.find_scale_by_kind(df, ["p값", "무게"], [])] == ["무게"]


def test_same_moment_of_two_things_that_look_alike_is_not_written_twice():
    df = pd.DataFrame({"밭": np.repeat([f"S{i:02d}" for i in range(30)], 30), "날": np.tile(range(30), 30)})
    df["날짜"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(df["날"] * 3, unit="D")
    df["넓이"] = np.repeat([300 + 10 * min(i, 27) for i in range(30)], 30)  # 두 밭의 넓이가 우연히 같다
    df = df.drop(columns="날").sample(frac=0.7, random_state=1).reset_index(drop=True)
    df["양"] = np.random.default_rng(1).normal(9, 1, len(df))
    columns = diagnose_table(df, {}, target="양")["columns"]
    assert find_same_moment(df, columns, "양", []) is None
    alone = df.drop(columns="밭")  # 어느 밭인지 적혀 있지 않으면 겹쳐 보인다는 사실을 말한다
    assert find_same_moment(alone, [c for c in columns if c["name"] != "밭"], "양", [])["columns"] == ["넓이", "날짜"]


@pytest.mark.asyncio
async def test_letters_among_numbers_are_not_called_blank(tmp_path):
    df = _harvest()
    df["자리"] = np.random.default_rng(5).integers(1, 23, len(df)).astype(str)
    df.loc[df.index[:30], "자리"] = "X"
    w = make_runner(df, tmp_path, FakeAI(target="거둔소금"))
    await go(w)
    checks = {c["name"]: c["text"] for x in build_screen_view(w)["steps"] if x["id"] == "blank" for c in x["checks"]}
    assert checks["정말 비어 있는 칸"].startswith("0칸") and "30칸" in checks["숫자 열에 글자가 적힌 칸"]
    assert "빈칸이 아니라 'X'" in checks["자리 의 빈칸 30줄"]


@pytest.mark.asyncio
async def test_minutes_that_passed_midnight_are_told_and_never_emptied(tmp_path):
    df = _harvest()
    df["기다린시간_분"] = np.random.default_rng(6).integers(30, 330, len(df))
    df.loc[df.index[:40], "기다린시간_분"] -= 1440
    w = make_runner(df, tmp_path, FakeAI(target="거둔소금"))
    seen = await go(w)
    assert not any(q.startswith("range:기다린시간_분") for _, q in seen)
    assert any(f["code"] == "over_midnight" for f in w.open_final_work().get_report()["findings"])
    assert "기다린시간_분" not in w.open_final_work().get_report()["plan"]["valid_range"]
