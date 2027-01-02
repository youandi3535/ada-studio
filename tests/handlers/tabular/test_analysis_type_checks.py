"""한 행의 뜻과 분석 종류 — 맡을 수 없는 자료는 이유를 말하고 멈추고, 멀쩡한 자료에는 묻지 않는다."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.own_decisions import next_questions
from pipelines.tabular_ml.diagnosis.analysis_type_checks import find_wide_series, split_time_from_name
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.row_checks import find_unlabeled_totals
from tools.table_reader import read_table


def _run(df, target=None, answers=None, **kw):
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    return diagnose_table(table, info, target=target, answers=answers or {}, **kw)


def _blocking(r):
    return [q["id"] for q in r["questions"] if q["blocking"] and q["answer"] is None]


def _first(r, target_set=True):
    """조사하기 전에 가장 먼저 정할 질문."""
    return [q["id"] for q in next_questions(r, {}, before=True, target_set=target_set)]


def _codes(r):
    return {f["code"] for f in r["findings"]}


def _customers(n=1200, seed=0):
    g = np.random.default_rng(seed)
    a, b = g.normal(50, 8, n), g.gamma(3, 30, n)
    return pd.DataFrame({"tenure": a.round(1), "spend": b.round(2), "plan": g.choice(list("ABC"), n),
                         "churn": ((a - 50) / 8 + b / 60 + g.normal(0, 1, n) > 1.5).astype(int)})  # fmt: skip


def _stores(months=12, stores=30):
    g = np.random.default_rng(1)
    rows = [(f"S{s:02d}", m, g.integers(0, 2), round(g.normal(200 + 3 * s, 10), 1))
            for s in range(stores) for m in range(1, months + 1)]  # fmt: skip
    return pd.DataFrame(rows, columns=["매장", "월", "행사", "매출"])


@pytest.mark.parametrize("how", ["2024-03", "202403", "3월", "연월"])
def test_records_in_time_order_are_asked_once(how):
    df = _stores()
    if how == "연월":
        df.insert(1, "연도", 2024)
    else:
        df["월"] = [{"2024-03": f"2024-{m:02d}", "202403": f"2024{m:02d}", "3월": f"{m}월"}[how] for m in df["월"]]
    r = _run(df, "매출")
    # 매장마다 이어진 기록 — 처음 보는 매장을 맞히는지도 묻는다(말없이 '이미 아는 매장'으로 두지 않는다)
    assert _blocking(r) == ["row_time", "entity:매장"] and r["plan"]["group_column"] == "매장"
    assert _blocking(_run(df, "매출", {"row_time": "same_time", "entity:매장": "same"})) == []
    r = _run(df, "매출", {"row_time": "future"})
    assert r["stopped_by_answer"] and r["verdict"]["level"] == "hold"
    assert _run(df, "매출", {"row_time": "unknown", "entity:매장": "same"})["verdict"]["level"] != "hold"


def test_orders_with_dates_are_not_time_series():
    g = np.random.default_rng(0)
    df = _customers()
    df["signup"] = (pd.Timestamp("2024-01-01") + pd.to_timedelta(g.integers(0, 400, len(df)), "D")).strftime("%Y-%m-%d")
    assert _blocking(_run(df, "churn")) == []


def test_answer_fixed_per_patient_is_still_asked():
    g = np.random.default_rng(0)
    df = pd.DataFrame(
        {"환자번호": np.repeat([f"P{i}" for i in range(40)], 12),
        "검사월": [f"2024-{m:02d}" for m in range(1, 13)] * 40,
         "혈압": g.normal(120, 10, 480).round(), "당뇨여부": np.repeat(g.integers(0, 2, 40), 12)}
    )  # fmt: skip
    assert _blocking(_run(df, "당뇨여부")) == ["entity:환자번호"]
    # 환자 40명 — 50명보다 적어도 환자별로 나눠 평가할 수는 있다. 멈추지 않고 점수가 흔들린다고 알린다
    r = _run(df, "당뇨여부", {"entity:환자번호": "new"})
    assert r["verdict"]["level"] == "caution" and not r["stopped_by_answer"]
    assert any(f["code"] == "entity_few" and f["level"] == "caution" for f in r["findings"])
    # 환자가 나눌 조각 수(5)보다 적으면 나눠 평가할 수 없다 — 그때만 멈춘다
    few = df[df["환자번호"].isin([f"P{i}" for i in range(4)])].reset_index(drop=True)
    few = pd.concat([few] * 10, ignore_index=True)
    stopped = _run(few, "당뇨여부", {"entity:환자번호": "new"})
    assert stopped["verdict"]["level"] == "hold" or stopped["verdict"]["level"] == "reject"


def test_summary_table_of_three_items():
    g = np.random.default_rng(0)
    rows = [(a, b, c, round(g.gamma(3, 90), 1)) for a in "가나다라마" for b in range(20) for c in "남여"]
    df = pd.DataFrame(rows, columns=["지역", "제품", "성별", "매출"]).assign(제품=lambda d: "p" + d["제품"].astype(str))
    for table in (df, df.sample(frac=0.85, random_state=0)):  # 몇 칸 비어도 알아본다
        assert "grid" in _blocking(_run(table, "매출"))


def test_periods_written_as_columns():
    g = np.random.default_rng(0)
    df = pd.DataFrame(
        {"지점": [f"r{i}" for i in range(300)], **{f"매출_{y}": g.gamma(3, 50, 300) for y in range(2019, 2025)}}
    )
    df["우수"] = g.integers(0, 2, 300)
    r = _run(df, "우수")  # 정답이 밖에 있으면 알리기만 한다
    assert _blocking(r) == [] and "wide_series" in _codes(r)
    assert _blocking(_run(df, "매출_2022")) == ["wide_series"]
    r = _run(df, "매출_2022", {"wide_series": "keep"})
    assert {"매출_2023", "매출_2024"} <= set(r["plan"]["exclude"]) and "매출_2021" in r["inputs"]
    assert _run(df, "매출_2022", {"wide_series": "reshape"})["stopped_by_answer"]


@pytest.mark.parametrize(
    "names", [[f"q{i}" for i in range(1, 9)], [f"g{i}" for i in range(400)], [str(w) for w in range(400, 2500, 10)]]
)
def test_numbered_columns_are_not_periods(names):
    assert find_wide_series([{"name": n, "kind": "number", "role": "input"} for n in names]) == []


def test_reading_the_period_in_a_name():
    assert split_time_from_name("2021년 매출")[2] == (2021,) and split_time_from_name("sales_202103")[2] == (2021, 3)
    assert (
        split_time_from_name("3월")[2] == (3,)
        and split_time_from_name("Q2 2023")[2] == (2023, 2)
        and split_time_from_name("Mar")[2] == (3,)
    )
    assert split_time_from_name("나이") is None and split_time_from_name("marriage") is None


def test_survival_records():
    g = np.random.default_rng(0)
    df = (
        _customers()
        .drop(columns="churn")
        .assign(추적기간=g.exponential(300, 1200).round(1), 재발여부=g.integers(0, 2, 1200))
    )
    for target in ("재발여부", "추적기간"):
        assert "survival" in _blocking(_run(df, target))
        assert _run(df, target, {"survival": "censored"})["stopped_by_answer"]
    assert "survival" not in _blocking(_run(_customers(), "churn"))  # 가입 기간 + 해지 여부는 흔한 예측이다


def test_only_user_and_item_numbers():
    g = np.random.default_rng(0)
    df = pd.DataFrame({"userId": g.integers(1, 300, 4000), "movieId": g.integers(1, 400, 4000),
                       "rating": g.integers(1, 6, 4000)})  # fmt: skip
    assert _blocking(_run(df, "rating")) == ["only_ids"]
    assert _run(df, "rating", {"only_ids": "stop"})["stopped_by_answer"]


def test_written_purpose():
    df = _customers()
    r = _run(df, "churn", purpose="고객을 비슷한 그룹으로 세분화하고 싶다")
    assert _blocking(r) == ["purpose"]
    assert _run(df, "churn", {"purpose": "other"}, purpose="고객 군집")["stopped_by_answer"]
    assert _blocking(_run(df, "churn", purpose="앞으로 해지할 고객을 예측해 상품을 추천하고 싶다")) == []
    assert _blocking(_run(df, "churn", analysis="cluster")) == []  # 예측할 열을 사람이 정했다


def test_nothing_to_predict():
    r = _run(_customers(), answers={"target": "__none__"})
    assert r["stopped_by_answer"] and r["verdict"]["level"] == "hold" and r["plan"]["target"] is None


def test_texts_and_two_values_in_one_cell():
    g = np.random.default_rng(0)
    text = [f"이 상품은 {i}번째로 산 것인데 정말 마음에 들고 배송도 빨랐어요" for i in range(1200)]
    assert _run(pd.DataFrame({"후기": text, "긍정": g.integers(0, 2, 1200)}), "긍정")["verdict"]["level"] == "reject"
    df = _customers().assign(후기=text, 혈압=[f"{a}/{a - 40}" for a in g.integers(100, 160, 1200)])
    r = _run(df, "churn")
    assert {"text_columns", "two_in_one"} <= _codes(r) and _blocking(r) == []


def test_unmerged_cells_are_filled_only_when_the_person_says_so():
    g = np.random.default_rng(0)
    df = pd.DataFrame(
        {"묶음": [f"L{i // 5}" if i % 5 == 0 else "" for i in range(600)], "온도": g.normal(5, 1, 600).round(2),
         "압력": g.normal(3, 1, 600).round(2),
         "판정": [g.choice(["합격", "불합격"]) if i % 5 == 0 else "" for i in range(600)]}
    )  # fmt: skip
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    r = diagnose_table(table, info, target="판정")
    assert _first(r) == ["fill:묶음"]
    r = diagnose_table(table, info, target="판정", answers={"fill:묶음": "yes"})
    assert apply_plan(table, info, r["plan"])[["묶음", "판정"]].notna().all().all() and "entity:묶음" in _blocking(r)
    r = diagnose_table(table, info, target="판정", answers={"fill:묶음": "no"})
    assert r["plan"].get("fill_down") is None


def test_scattered_blanks_are_not_unmerged_cells():
    g = np.random.default_rng(0)
    df = _customers()
    df.insert(0, "비고", np.where(g.random(1200) < 0.7, "", g.choice(["가", "나", "다"], 1200)))
    assert not any(q.startswith("fill:") for q in _blocking(_run(df, "churn")))


def test_source_name_does_not_hide_copies():
    import io
    import zipfile

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for m in (1, 2, 3):
            z.writestr(f"{m}월말.csv", _customers().to_csv(index=False))
    table, info = read_table(out.getvalue(), "zip", sheet="모두 이어 붙인 표")
    answers = {"sheet": info["sheet"]}
    assert "copies" in _blocking(diagnose_table(table, info, target="churn", answers=answers))
    r = diagnose_table(table, info, target="churn", answers={**answers, "copies": "dedupe"})
    assert len(apply_plan(table, info, r["plan"])) == 1200


def test_questions_come_one_stage_at_a_time():
    df = _stores().assign(비고="")
    df["등급"] = np.where(df["매출"] > 250, "Y", "")
    r = _run(df.assign(월=[f"2024-{m:02d}" for m in df["월"]]), "등급")
    assert _first(r) == ["row_time", "entity:매장"]  # 같은 단계(S9 행 단위)의 질문
    monthly = df.assign(월=[f"2024-{m:02d}" for m in df["월"]])
    r = _run(monthly, "등급", {"row_time": "same_time", "entity:매장": "same"})
    assert _first(r) == ["target_blank"]
    assert _first(r, target_set=False) == ["target"]  # 예측할 열부터 정한다. 정답의 뜻은 그다음이다


def test_one_answer_per_batch_is_asked_however_the_batch_is_written():
    g = np.random.default_rng(0)
    df = pd.DataFrame({"묶음": np.repeat([f"L{i}" for i in range(120)], 5), "온도": g.normal(5, 1, 600).round(2),
                       "압력": g.normal(3, 1, 600).round(2),
                       "판정": np.repeat(g.choice(["합격", "불합격"], 120), 5)})  # fmt: skip
    assert _blocking(_run(df, "판정")) == ["entity:묶음"]
    # 정답이 묶음마다 하나가 아니어도, 번호가 되풀이되는 까닭은 사람만 안다
    assert _blocking(_run(df.assign(판정=g.choice(["합격", "불합격"], 600)), "판정")) == ["entity:묶음"]
    blank = df.assign(묶음=df["묶음"].where(~df["묶음"].duplicated(), ""), 판정=g.choice(["합격", "불합격"], 600))
    r = _run(blank, "판정", {"fill:묶음": "yes"})
    assert _blocking(r) == ["entity:묶음"]


def test_an_owner_called_a_group_is_not_kept_as_the_owner():
    df = _stores().assign(월=lambda d: [f"2024-{m:02d}" for m in d["월"]])
    df["등급"] = df["매장"].map(lambda s: "AB"[int(s[1:]) % 2])
    r = _run(df, "등급", {"entity:매장": "group"})
    assert not r["plan"].get("group_column") and r["plan"]["time_column"] == "월"


def test_sums_that_match_by_accident_are_not_total_rows():
    for seed in range(5):
        g = np.random.default_rng(seed)
        df = pd.DataFrame(g.normal(0, 1, (1500, 8)).round(2), columns=list("abcdefgh"))
        assert find_unlabeled_totals(df) == []


def test_small_total_rows_are_found_with_the_big_ones():
    g = np.random.default_rng(1)
    blocks, totals = [], []
    for b in range(40):
        part = g.gamma(2, 50 if b % 4 else 4, (5, 3)).round(1)  # 넷에 하나는 값이 작은 묶음이다
        totals.append(b * 6 + 5)
        blocks += [part, part.sum(axis=0, keepdims=True).round(1)]
    df = pd.DataFrame(np.vstack(blocks), columns=["매출", "비용", "수량"])
    assert find_unlabeled_totals(df) == totals


def test_unrelated_column_suspected_by_ai_does_not_interrupt():
    blocked = 0
    for seed in range(30):
        g = np.random.default_rng(seed + 1000)
        df = _customers(700, seed).assign(메모수=g.normal(0, 1, 700).round(3))
        doubt = {"column": "메모수", "doubt": "late", "why": "나중에 적는 값으로 보입니다"}
        r = _run(df, "churn", extra_questions=[doubt])
        q = next(q for q in r["questions"] if q["id"] == "leak:메모수")
        blocked += q["blocking"]
    assert blocked <= 1
    doubt = {"column": "tenure", "doubt": "late", "why": "나중에 적는 값으로 보입니다"}
    assert "leak:tenure" in _blocking(_run(_customers(700), "churn", extra_questions=[doubt]))


def test_numbered_columns_are_not_years():
    assert split_time_from_name("c1950") is None and split_time_from_name("x2001") is None
    assert split_time_from_name("y2024") and split_time_from_name("sales2019") and split_time_from_name("2024년")


def test_bare_time_and_status_columns_mean_survival_only_together():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {"time": rng.integers(1, 900, 300), "status": rng.integers(0, 2, 300), "age": rng.integers(30, 80, 300)}
    )
    assert "survival" in {q["id"] for q in _run(df, "status")["questions"]}
    assert "survival" not in {
        q["id"] for q in _run(df.drop(columns="status").assign(합격=df["status"]), "합격")["questions"]
    }


def test_records_without_an_answer_say_how_to_make_one():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"고객번호": rng.integers(1, 60, 900), "금액": rng.normal(50, 9, 900).round(1), "수량": rng.integers(1, 9, 900)}
    )
    report = diagnose_table(df, {}, answers={"target": "__none__"})
    assert report["beyond"] == (report["verdict"]["level"] == "hold")
    assert any("한 줄로 모으고 맞힐 값을 붙이면" in f["text"] for f in report["findings"])


def test_status_with_three_values_and_time_is_survival_too():
    """1 끝남 · 2 살아 있음 · 3 다른 까닭으로 끝남 처럼 상태가 세 가지여도 기간과 함께면 생존 자료다."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {"time": rng.integers(1, 900, 300), "status": rng.integers(0, 3, 300), "age": rng.integers(30, 80, 300)}
    )
    assert "survival" in {q["id"] for q in _run(df, "status")["questions"]}
