"""거의 늘 지켜지는 약속·줄의 차례·한 종류만 다름을 훑는 틀 — 심은 문제는 찾고, 닮았지만 정상인 것은 말하지 않는다."""

import numpy as np
import pandas as pd
import pytest

from pipelines.tabular_ml.diagnosis.column_checks import parse_dates
from pipelines.tabular_ml.diagnosis.column_pair_oddities import MOST_ROWS, find_pair_oddities
from pipelines.tabular_ml.diagnosis.impossible_pairs import FILLED, list_values_to_pair, read_pairs
from pipelines.tabular_ml.diagnosis.similar_labels import find_similar_labels
from pipelines.tabular_ml.diagnosis.time_oddities import find_copied_from_next
from pipelines.tabular_ml.diagnosis.value_part_oddities import (
    find_blank_targets,
    find_conflicting_results,
    find_filled_for_one_result,
    find_revealing_gaps,
    find_unsettled_results,
)

N = 900


def table():
    r = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "작업일": pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(N) // 3, "D"),
            "구역": r.choice(list("가나다라마"), N),
            "온도": r.normal(60, 5, N).round(1),
            "무게": r.normal(300, 40, N).round(1),
        }
    ), r


def some(r, k, among=None):
    out = np.zeros(N, bool)
    out[r.choice(N if among is None else np.flatnonzero(among), k, replace=False)] = True
    return out


def kinds(df):
    return {g["how"].partition(":")[0] for g in find_pair_oddities(df)}


def pair(d, r):
    d["본부"] = d["구역"].map(dict(zip("가나다라마", ["동", "동", "서", "서", "남"], strict=True)))
    m = some(r, 18)
    d.loc[m, "본부"] = d.loc[m, "본부"].map({"동": "서", "서": "남", "남": "동"})


def refund(d, r):
    d["낸돈_원"] = r.integers(20, 90, N) * 1000
    back = np.where(r.random(N) < 0.4, (d["낸돈_원"] * r.uniform(0.2, 0.9, N)).round(-2), 0)
    at = np.flatnonzero(back)[:12]
    back[at] = d["낸돈_원"].to_numpy()[at] + 7000
    d["돌려준돈_원"] = back


def sum_(d, r):
    a, b, c = r.integers(100, 400, N), r.integers(20, 90, N), r.integers(20, 90, N)
    d["처음"], d["들어옴"], d["나감"], d["남음"] = a, b, c, a + b - c + np.where(some(r, 30), 18, 0)


def span(d, r):
    start, took = r.integers(480, 900, N), r.integers(20, 180, N)
    d["시작"] = [f"{x // 60:02d}:{x % 60:02d}" for x in start]
    d["끝"] = [f"{x // 60:02d}:{x % 60:02d}" for x in start + took]
    d["걸린분"] = took + np.where(some(r, 25), 60, 0)


def only_one(d, r):
    card = r.random(N) < 0.6
    both, none = some(r, 20), some(r, 8)
    d["카드번호"] = np.where((card | both) & ~none, r.integers(10**7, 10**8, N).astype(float), np.nan)
    d["계좌번호"] = np.where((~card | both) & ~none, r.integers(10**7, 10**8, N).astype(float), np.nan)


def band(d, r):
    d["점수"] = r.integers(30, 101, N)
    grade = pd.cut(d["점수"], [0, 50, 70, 85, 101], right=False, labels=list("DCBA")).astype(str)
    m = some(r, 30)
    d["등급"] = np.where(m, grade.map({"A": "C", "B": "D", "C": "A", "D": "B"}), grade)


def line(d, r):
    d["잰값"] = (d["무게"] * 1.8 + 32 + r.normal(0, 0.5, N)).round(1)
    d.loc[some(r, 25), "잰값"] += 150


def restart(d, r):
    d["장부번호"] = np.r_[1:501, 1 : N - 499]


def gaps(d, r):
    step = np.ones(N, int)
    step[[100, 300, 500]] = 8
    d["장부번호"] = np.cumsum(step)


def year(d, r):
    m = some(r, 12)
    d.loc[m, "작업일"] -= pd.Timedelta(days=365)


def reset(d, r):
    d["쌓인시간"] = np.r_[np.cumsum(r.integers(1, 9, 500)) + 900, np.cumsum(r.integers(1, 9, N - 500))]


def chain(d, r):
    end = 1000 + np.cumsum(r.integers(5, 40, N))
    start = np.r_[1000, end[:-1]]
    jump = np.cumsum(some(r, 9) * 110)
    d["계기처음"], d["계기끝"] = start + jump, end + jump


def exact(d, r):
    d["습도"] = np.where(np.arange(N) < 540, d["무게"] / 5, (d["무게"] / 5).round(0)).round(1)


def copied(d, r):
    d.loc[600:669, ["온도", "무게"]] = d.loc[200:269, ["온도", "무게"]].to_numpy()


def long_after(d, r):
    d["적은날"] = d["작업일"] + pd.to_timedelta(np.where(some(r, 30), 90, r.integers(0, 3, N)), "D")


def turned(d, r):
    d["쓴전기"] = (np.where(d["구역"] == "라", 600 - d["무게"], d["무게"]) + r.normal(0, 12, N)).round(1)


def own_rule(d, r):
    d["정한값"] = r.integers(100, 900, N) * 100
    d["받은값"] = (d["정한값"] * np.where(d["구역"] == "라", 1.0, 1.1)).round(0)


def carried(d, r):
    d["손님번호"] = np.arange(N) % 60 + 1
    v = (r.normal(60, 8, 60)[np.arange(N) % 60] + r.normal(0, 1, N)).round(1)
    for i in np.flatnonzero(some(r, 300)):
        if i >= 60:
            v[i] = v[i - 60]
    d["몸무게"] = v


def holes(d, r):
    d["손님번호"], d["회차"] = np.arange(N) % 60 + 1, np.arange(N) // 60 + 1
    d.drop(index=np.flatnonzero((d["회차"] == 5) & (d["손님번호"] < 30)), inplace=True)


def after_end(d, r):
    d["손님번호"] = np.arange(N) % 60 + 1
    d["상태"] = np.where((d["손님번호"] < 15) & (np.arange(N) // 60 == 9), "해지", "정상")


def rounded(d, r):
    v = r.integers(60, 140, N)
    d["맥박"] = np.where(d["구역"] == "라", (v / 10).round() * 10, v)


def heaped(d, r):
    v = r.integers(6, 90, N)
    d["걸린시간"] = np.where(some(r, 700), (v / 5).round() * 5, v)


def just_below(d, r):
    v = r.integers(300, 1500, N) * 1000
    d["결재금액_원"] = np.where(some(r, 160), r.integers(951, 1000, N) * 1000, v)


def pieces(d, r):
    d["관리기호"] = [f"L{a}-{t:%y%m}-{i:04d}" for i, (a, t) in enumerate(zip(r.integers(1, 5, N), d["작업일"]))]  # noqa: B905


def same_here(d, r):
    d["짐작한값"] = (d["무게"] + r.normal(0, 20, N)).round(0)
    d["잰값"] = np.where(d["작업일"].dt.month == 4, d["짐작한값"], (d["무게"] + r.normal(0, 8, N)).round(0))


def cut(d, r):
    first = ["붉은", "큰", "작은 노란", "바다", "산속 깊은"]
    second = ["장미꽃", "소나무 묘목", "국화", "해바라기", "제비꽃 모종", "백합"]
    d["품목"] = [f"{r.choice(first)} {r.choice(second)}"[:8].strip() for _ in range(N)]


PLANTED = [same_here, cut,
           pair, sum_, span, only_one, band, line, restart, gaps, year, reset, chain, exact, copied, long_after,
           turned, own_rule, carried, holes, after_end, rounded, heaped, just_below, pieces]  # fmt: skip


@pytest.mark.parametrize("plant", PLANTED, ids=lambda f: f.__name__)
def test_a_planted_problem_is_found(plant):
    clean, r = table()
    assert not kinds(clean)
    plant(clean, r)
    assert plant.__name__.strip("_") in kinds(clean)


def test_money_given_back_that_is_more_than_was_paid():
    d, r = table()
    refund(d, r)
    assert "order" in kinds(d)


def test_things_that_only_look_like_a_problem_are_left_alone():
    d, r = table()
    d["끝난날"] = d["작업일"] + pd.to_timedelta(r.integers(0, 2, N), "D")  # 달이 넘어가며 달라지는 짝
    d["비_mm"] = np.where(r.random(N) < 0.7, 0, r.gamma(2, 4, N)).round(1)  # 0 은 어림한 값이 아니다
    d["수량"] = r.integers(1, 9, N)
    d["단가"] = r.integers(20, 90, N) * 100
    d["금액"] = d["단가"] * d["수량"]  # 하나만 산 줄에서 같은 것은 막힌 값이 아니다
    d["그해며칠째"], d["며칠"] = d["작업일"].dt.dayofyear, d["작업일"].dt.day
    d["이름"] = r.choice(["감", "사과", "바나나", "파인애플", "블랙베리잼", "딸기", "청포도주스", "귤", "망고"], N)
    d["키"] = r.normal(170, 6, N).round(1)
    d["옷크기"] = pd.cut(d["키"] + r.normal(0, 0.6, N), [0, 165, 175, 999], labels=["S", "M", "L"]).astype(str)
    d["위도"], d["경도"] = 37.5 + r.normal(0, 0.02, N).round(4), 127 + r.normal(0, 0.02, N).round(4)
    assert not kinds(d) - {"heaped"}, [g["text"] for g in find_pair_oddities(d)]


def test_the_same_by_rule_is_not_copied():
    d, r = table()
    d["신청액"] = r.integers(20, 90, N) * 100
    d["심사"] = r.choice(["승인", "거절", "보류"], N)
    d["받을돈"] = np.where(d["심사"] == "승인", d["신청액"], d["신청액"] // 3)  # 승인이면 늘 같은 것은 정해진 규칙이다
    assert "same_here" not in kinds(d)


def test_a_long_table_is_swept_on_picked_rows_and_says_so():
    r = np.random.default_rng(0)
    n = MOST_ROWS + 5000
    d = pd.DataFrame({"점수": r.integers(0, 100, n)})
    d["등급"] = np.where(d["점수"] >= 60, "합격", "불합격")
    wrong = r.choice(n, 900, replace=False)
    d.loc[wrong, "등급"] = d.loc[wrong, "등급"].map({"합격": "불합격", "불합격": "합격"})
    (g,) = [g for g in find_pair_oddities(d) if g["how"].startswith("band")]
    assert f"고른 {MOST_ROWS:,}줄" in g["text"] and len(g["mask"]) == n


def test_answers_that_cannot_be_learned_as_they_are():
    d, r = table()
    d["불량"] = np.where(r.random(N) < 0.3, "Y", "N")
    seen = list(d.columns)
    assert (
        not find_unsettled_results(d, "불량", seen)
        and not find_blank_targets(d, "불량", seen)
        and not find_conflicting_results(d, "불량", seen)
    )
    d["결과확정여부"] = np.where(some(r, 80), "N", "Y")
    assert "80줄" in find_unsettled_results(d, "불량", [*seen, "결과확정여부"])[0]["text"]
    only = d.assign(불량=d["불량"].mask((d["구역"] == "라") & (r.random(N) < 0.7)))
    assert find_blank_targets(only, "불량", seen)["column"] == "구역"
    d["접수번호"] = [f"A{i:04d}" for i in range(N)]
    again = d[:60].assign(불량=d["불량"][:60].map({"Y": "N", "N": "Y"}))
    assert find_conflicting_results(pd.concat([d, again]), "불량", ["접수번호"])[0]["rows"] == 60


def test_two_dates_that_only_together_give_the_answer():
    d, r = table()
    late = r.random(N) < 0.4
    d["지연"] = np.where(late, "Y", "N")
    d["약속일"] = d["작업일"] + pd.to_timedelta(r.integers(2, 9, N), "D")
    d["도착일"] = d["약속일"] + pd.to_timedelta(np.where(late, r.integers(1, 6, N), -r.integers(0, 3, N)), "D")
    assert {"약속일", "도착일"} in [set(x["columns"]) for x in find_revealing_gaps(d, "지연", list(d.columns))]
    assert not find_revealing_gaps(d.drop(columns="도착일"), "지연", list(d.columns))


def test_a_column_written_only_for_one_result():
    d, r = table()
    d["결과"] = r.choice(["무사", "병", "사라짐"], N, p=[0.7, 0.1, 0.2])
    gone = (d["결과"] == "사라짐").to_numpy()
    d["찾은시간"] = np.where(gone, r.uniform(2, 60, N), np.where(r.random(N) < 0.1, 1.5, 0)).round(1)
    d["비_mm"] = np.where(r.random(N) < 0.7, 0, r.gamma(2, 4, N)).round(1)
    (x,) = find_filled_for_one_result(d, "결과", list(d.columns))
    assert x["column"] == "찾은시간" and "사라짐" in x["text"]


def test_columns_seen_as_one_set():
    d, r = table()
    z = r.normal(0, 1, N)
    items = pd.DataFrame({f"만족{i}": np.clip((3 + z + r.normal(0, 0.8, N)).round(), 1, 5) for i in range(1, 7)})
    assert not kinds(pd.concat([d, items], axis=1)) & {"straight", "reversed", "gave_up"}
    flat, turned, left = items.copy(), items.copy(), items.copy()
    flat.loc[some(r, 90)] = 3
    turned["만족4"] = 6 - turned["만족4"]
    for i in np.flatnonzero(some(r, 80)):
        left.iloc[i, r.integers(2, 6) :] = np.nan
    assert "straight" in kinds(pd.concat([d, flat], axis=1))
    assert "reversed" in kinds(pd.concat([d, turned], axis=1))
    assert "gave_up" in kinds(pd.concat([d, left], axis=1))
    picks = np.array(["침", "약", "주사", "수술", "운동"])
    i = r.integers(0, 5, N)
    j = (i + r.integers(1, 5, N)) % 5
    d["1순위"], d["2순위"] = picks[i], picks[j]
    assert "same_pick" not in kinds(d)
    d["2순위"] = picks[np.where(some(r, 30), i, j)]
    assert "same_pick" in kinds(d)


def test_marks_verdicts_and_signs_that_contradict():
    d, r = table()
    marks = (r.random((N, 3)) < 0.22).astype(int)
    none = (marks.sum(axis=1) == 0).astype(int)
    d[["두통", "기침", "열"]] = marks
    d["증상없음"] = none
    low = r.choice([20, 35, 50], N)
    d["하한"], d["상한"] = low, low + 12
    d["잰값"] = (low + 12 * r.normal(0.5, 0.35, N)).round(1)
    inside = d["잰값"].between(d["하한"], d["상한"])
    d["판정"] = np.where(inside, "정상", "벗어남")
    d["거래"] = r.choice(["입금", "출금"], N)
    d["금액"] = r.integers(30, 900, N) * 100 * np.where(d["거래"] == "출금", -1, 1)
    assert not kinds(d) & {"none_too", "verdict", "signs"}
    d.loc[np.flatnonzero(none == 0)[:25], "증상없음"] = 1
    wrong = some(r, 24)
    d.loc[wrong, "판정"] = np.where(inside[wrong], "벗어남", "정상")
    out = np.flatnonzero(d["거래"] == "출금")[:200]
    d.loc[out, "금액"] = d.loc[out, "금액"].abs()
    assert {"none_too", "verdict", "signs"} <= kinds(d)


def test_wide_names_holding_narrow_ones():
    d, r = table()
    d["사는곳"] = r.choice(["서울", "부산", "서울 강남구", "서울 은평구", "부산 해운대구"], N)
    assert "levels" in kinds(d)
    assert not find_similar_labels(d["사는곳"])  # 안에 든 곳을 같은 이름이냐고 묻지 않는다
    d["사는곳"] = r.choice(["1년", "2년", "1년 1개월", "1년 2개월", "2년 3개월"], N)
    assert "levels" not in kinds(d)


def test_rows_that_hold_or_repeat_other_rows():
    d, r = table()
    d["번호"] = [f"A{i:04d}" for i in range(N)]
    d["윗번호"], d["금액"] = None, r.integers(40, 900, N) * 100
    top = d[:40]
    first = top["금액"] // 3
    parts = [top.assign(번호=[f"B{k}{i:03d}" for i in range(40)], 윗번호=top["번호"], 금액=v)
             for k, v in enumerate((first, top["금액"] - first))]  # fmt: skip
    (g,) = [g for g in find_pair_oddities(pd.concat([d, *parts], ignore_index=True)) if g["how"].startswith("part_of")]
    assert "두 번" in g["text"]


def test_values_that_only_differ_in_one_place():
    d, r = table()
    d["병동"] = r.choice(["1병동", "2병동", "3병동", "4병동"], N)
    d["습도"] = r.normal(48, 6, N).round(1)
    d["혈색소"] = r.normal(13.5, 1.2, N).round(1)
    d["찍힌시각"] = [f"{m // 60:02d}:{m % 60:02d}" for m in r.integers(540, 1080, N)]
    assert not kinds(d) & {"one_flat", "one_zero", "clock"}
    third = (d["병동"] == "3병동").to_numpy()
    d.loc[third, "습도"] = 50.0
    d.loc[np.flatnonzero(d["병동"] == "2병동")[:40], "혈색소"] = 0
    fourth = np.flatnonzero(d["병동"] == "4병동")
    d.loc[fourth, "찍힌시각"] = [f"{(m // 60 + 12) % 24:02d}:{m % 60:02d}" for m in r.integers(540, 1080, len(fourth))]
    assert {"one_flat", "one_zero", "clock"} <= kinds(d)


def test_two_numbers_that_belong_together():
    d, r = table()
    d["거리"] = r.gamma(4, 6, N).round(1) + 1
    d["걸린시간"] = (d["거리"] / 30 * 60 * r.normal(1, 0.08, N)).round(1)
    d["목표량"] = r.choice([500.0, 750.0, 1000.0], N)
    d["잰양"] = (d["목표량"] + r.normal(0, 4, N)).round(1)
    assert not kinds(d) & {"ratio", "same_as"}
    d.loc[some(r, 15, (d["거리"] > 15).to_numpy()), "걸린시간"] /= 4
    copied = some(r, 200)
    d.loc[copied, "잰양"] = d.loc[copied, "목표량"]
    assert {"ratio", "same_as"} <= kinds(d)


def test_records_read_in_the_order_of_time():
    d, r = table()
    d = d.sort_values("작업일", kind="stable").reset_index(drop=True)
    d["지시"] = r.integers(20, 200, N)
    d["기록"] = d["지시"]
    wave = np.sin(np.arange(N) / N * 4 * np.pi)
    d["온도"] = (20 + 5 * wave + r.normal(0, 0.1, N)).round(1)
    assert not kinds(d) & {"slipped", "jump", "step"}  # 물결처럼 오르내리는 값은 옮겨 앉은 것이 아니다
    d.loc[N // 2 :, "기록"] = d["지시"].shift(1)[N // 2 :]
    d.loc[np.flatnonzero(np.abs(wave) > 0.8)[::20], "온도"] = 20.3
    assert {"slipped", "jump"} <= kinds(d)
    d["다음체온"] = r.normal(36.5, 0.4, N).round(2)
    d["체온"] = d["다음체온"].shift(1).fillna(36.5)
    (x,) = find_copied_from_next(d, ["체온", "다음체온"])
    assert x["column"] == "다음체온"


def test_the_same_room_twice_at_once_and_a_changed_interval():
    r = np.random.default_rng(3)
    start = pd.Timestamp("2025-03-01") + pd.to_timedelta(np.repeat(np.arange(200) * 180, 4), "min")
    rooms = pd.DataFrame({"방": np.tile(["가", "나", "다", "라"], 200), "시작": start})
    rooms["끝"] = rooms["시작"] + pd.to_timedelta(r.integers(60, 170, 800), "min")
    assert "overlap" not in kinds(rooms)
    rooms.loc[r.choice(780, 20, replace=False), "끝"] += pd.Timedelta(minutes=150)
    assert "overlap" in kinds(rooms)
    hours = np.append(np.arange(500) * 2, 1000 + np.arange(200) * 12)
    log = pd.DataFrame({"때": pd.Timestamp("2025-01-01") + pd.to_timedelta(hours, "h"), "값": r.normal(5, 1, 700)})
    assert "steps_changed" in kinds(log) and "steps_changed" not in kinds(log[:500])


def test_numbers_that_are_not_what_they_look_like():
    d, r = table()
    d["풍향"] = r.integers(0, 360, N)
    v = r.gamma(4, 1, N)
    d["소득"] = ((v - v.mean()) / v.std()).round(4)
    d["송장"] = [str(x) for x in 88025010000000000 + np.cumsum(r.integers(3, 60, N)) * 100]
    d["맥박"], d["구분"] = r.normal(76, 9, N).round(), np.where(some(r, 80), "추정", "실측")
    assert {"turns", "standard", "lost_digits", "guessed"} <= kinds(d)


def test_pairs_that_cannot_be_on_one_row():
    d, r = table()
    d["성별"] = r.choice(["남", "여"], N)
    d["임신"] = np.where((d["성별"] == "여") & (r.random(N) < 0.2), "예", "아니오")
    d["배우자나이"] = np.where(r.random(N) < 0.5, r.integers(25, 70, N), np.nan)
    values = list_values_to_pair(d, list(d.columns))
    assert values["배우자나이"] == [FILLED] and set(values["성별"]) == {"남", "여"}
    said = [["성별", "남", "임신", "예"], ["성별", "남", "성별", "여"], ["성별", "여", "없는열", "1"], "깨짐"]
    show = lambda c, v: str(v)  # noqa: E731
    assert read_pairs(d, said, values, show) == []  # 그런 줄이 없으면 말할 것이 없다
    d.loc[np.flatnonzero(d["성별"] == "남")[:20], "임신"] = "예"
    (x,) = read_pairs(d, said, values, show)
    assert x["rows"] == 20 and x["columns"] == ["성별", "임신"]
    # 줄의 절반이 어기는 약속이면 AI 가 뜻을 잘못 안 것이다
    assert read_pairs(d, [["성별", "남", "임신", "아니오"]], values, show) == []


def test_dates_written_only_to_the_month():
    days = pd.Series(pd.date_range("2025-01-01", periods=300).strftime("%Y-%m-%d"))
    assert parse_dates(days)[1] is None
    days[::4] = days[::4].str[:7]
    read, issue = parse_dates(days)
    assert issue == "month_only" and read.notna().all()


def test_seasons_with_a_gap_between_are_not_a_new_standard():
    r = np.random.default_rng(5)
    day = [*pd.date_range("2025-03-01", periods=60), *pd.date_range("2025-10-01", periods=60)]
    d = pd.DataFrame({"날": np.repeat(day, 8), "기온": r.normal(8, 1, 960).round(1)})
    d.loc[480:, "기온"] += 6
    assert "step" not in kinds(d)
    d["날"] = np.repeat(pd.date_range("2025-03-01", periods=120), 8)
    assert "step" in kinds(d)
