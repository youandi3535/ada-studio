"""이상한 값을 묻고 답대로 바꾸는지 — 정상 값을 지우지 않고, 진단이 본 표와 학습할 표가 같은지."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan, prepare_rows
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.diagnosis_format import Plan
from pipelines.tabular_ml.diagnosis.facts_from_diagnosis import facts_from_diagnosis
from tools.table_reader import read_table

N = 1000


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def table(rng, n=N, **extra):
    base = {
        "소득": rng.normal(300, 50, n).round(1),
        "지역": rng.choice(["서울", "부산", "대구"], n),
        "방문횟수": rng.poisson(6, n),
    }
    df = pd.DataFrame({**base, **extra})
    if "결과" not in df:
        df["결과"] = np.where(df["소득"] + rng.normal(0, 60, n) > 300, "예", "아니오")
    return df


def ids(r, blocking=None):
    return [q["id"] for q in r["questions"] if blocking is None or q["blocking"] == blocking]


def put(values, rows, value):
    values = np.array(values, dtype=float)
    values[rows] = value
    return values


# ---------------------------------------------------------------------------
# 정상 값을 지우지 않는다
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("calls_per_month", lambda g: np.minimum(g.poisson(7, N), 30)),
        ("battery_temp", lambda g: g.normal(12, 9, N).round(1)),
        ("wage_per_day", lambda g: g.integers(20_000, 58_000, N)),
        ("days_to_next_hour", lambda g: g.integers(0, 60, N)),
        ("이수학점", lambda g: g.integers(60, 140, N)),
    ],
)
def test_names_that_only_look_like_a_limit_do_not_blank_values(rng, name, make):
    df = table(rng, **{name: make(rng)})
    r = diagnose_table(df, {}, target="결과")
    after = apply_plan(df, {}, r["plan"])
    assert ids(r, blocking=True) == []
    assert after[name].isna().sum() == 0
    assert after[name].tolist() == df[name].tolist()


def test_clean_table_is_not_changed_without_asking(rng):
    df = table(rng, 나이=rng.integers(18, 80, N), 만족도=rng.integers(1, 6, N), 할인=rng.exponential(9, N).round(2))
    r = diagnose_table(df, {}, target="결과")
    assert ids(r, blocking=True) == []
    pd.testing.assert_frame_equal(apply_plan(df, {}, r["plan"]), df)


# ---------------------------------------------------------------------------
# 무응답 표시
# ---------------------------------------------------------------------------
def test_each_missing_mark_is_asked_and_blanked_by_its_own_answer(rng):
    stay = put(rng.integers(1, 30, N), slice(0, 60), 88)
    stay[60:110] = 99
    df = table(rng, 입원일수=stay)
    r = diagnose_table(df, {}, target="결과")
    assert {"code:입원일수=88", "code:입원일수=99"} <= set(ids(r, blocking=True))
    r = diagnose_table(df, {}, target="결과", answers={"code:입원일수=88": "real", "code:입원일수=99": "missing"})
    after = apply_plan(df, {}, r["plan"])["입원일수"]
    assert after.isna().sum() == 50
    assert (after == 88).sum() == 60


@pytest.mark.parametrize(("share", "blanked"), [(0.02, True), (0.4, False)])
def test_unknown_answer_never_erases_a_large_part_of_a_column(rng, share, blanked):
    marked = int(N * share)
    df = table(rng, 입원일수=put(rng.integers(1, 30, N), slice(0, marked), 99))
    r = diagnose_table(df, {}, target="결과", answers={"code:입원일수=99": "unknown"})
    assert apply_plan(df, {}, r["plan"])["입원일수"].isna().sum() == (marked if blanked else 0)


def test_long_marks_keep_their_own_question(rng):
    amount = put(rng.integers(100, 5000, N), slice(0, 20), 9_999_999)
    amount[20:40] = 9_999_998
    r = diagnose_table(table(rng, 잔여량=amount), {}, target="결과")
    asked = [q for q in ids(r) if q.startswith("code:잔여량")]
    assert len(asked) == len(set(asked))
    assert all("e+" not in q for q in asked)


# ---------------------------------------------------------------------------
# 정답 열의 이상한 값과 원래 빈칸은 뜻이 다르다
# ---------------------------------------------------------------------------
def test_blank_targets_are_still_asked_when_bad_values_are_removed(rng):
    amount = rng.gamma(3, 20_000, N).round()
    amount[:400] = np.nan
    amount[400:405] = [-5000, -3200, -410, -77, -12500]
    df = table(rng, 구매금액=amount).drop(columns="결과")
    answers = {"reversals": "wrong"}  # 음수는 취소·반품이 아니라 잘못 적은 값이다
    r = diagnose_table(df, {}, target="구매금액", answers=answers)
    assert "target_blank" in ids(r, blocking=True)
    r = diagnose_table(df, {}, target="구매금액", answers={**answers, "target_blank": "zero"})
    after = apply_plan(df, {}, r["plan"])
    assert len(after) == N - 5  # 음수만 빠지고, 빈칸은 0 으로 배운다
    assert (after["구매금액"] == 0).sum() == 400


def test_presence_target_survives_unreadable_dates(rng):
    days = (pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 300, N), "D")).strftime("%Y-%m-%d").to_numpy()
    closed = pd.Series(days, dtype=object)
    closed[300:] = None
    closed[300:302] = "미정"
    df = table(rng, 해지일=closed).drop(columns="결과")
    r = diagnose_table(df, {}, target="해지일")
    assert "target_blank" in ids(r, blocking=True)
    r = diagnose_table(df, {}, target="해지일", answers={"target_blank": "no"})
    assert r["verdict"]["level"] in ("pass", "caution"), r["verdict"]
    after = apply_plan(df, {}, r["plan"])["해지일"]
    assert after.value_counts().to_dict() == {"비어 있음": 698, "적혀 있음": 300}


# ---------------------------------------------------------------------------
# 같은 값을 두 번 묻지 않는다
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("answer", ["real", "unknown", "convert"])
def test_other_unit_is_not_asked_again_as_impossible(rng, answer):
    body = rng.normal(36.6, 0.4, N).round(1)
    body[:30] = (body[:30] * 1.8 + 32).round(1)
    df = table(rng, 체온=body)
    r = diagnose_table(df, {}, target="결과", answers={"scale:체온": answer})
    assert "scale:체온" in ids(r, blocking=True)
    assert not [q for q in ids(r) if q.startswith("range:체온")]
    after = apply_plan(df, {}, r["plan"])["체온"]
    assert after.isna().sum() == 0
    assert (after > 50).sum() == (0 if answer == "convert" else 30)


def test_value_the_agent_points_at_is_not_asked_twice(rng):
    df = table(rng, 입원일수=put(rng.integers(1, 30, N), slice(0, 50), 999))
    doubt = {"column": "입원일수", "doubt": "wrong", "why": "999 는 이상합니다", "values": [999]}
    r = diagnose_table(df, {}, target="결과", extra_questions=[doubt])
    assert [q for q in ids(r) if "입원일수" in q] == ["code:입원일수=999"]
    assert "입원일수" not in r["plan"]["exclude"]


def test_far_value_already_asked_is_not_asked_again_for_the_agent(rng):
    calls = put(rng.poisson(6, N), [10], 560)
    doubt = {"column": "연락횟수", "doubt": "wrong", "why": "지나치게 많습니다", "values": [560]}
    r = diagnose_table(table(rng, 연락횟수=calls), {}, target="결과", extra_questions=[doubt])
    assert [q for q in ids(r) if "연락횟수" in q] == ["range:연락횟수=far"]


def test_agent_values_are_matched_in_the_converted_table(rng):
    weight = rng.normal(65, 9, N).round(1)
    weight[:200] = (weight[:200] * 1000).round()
    df = table(rng, 무게=weight)
    odd = float(round(weight[0] / 1000, 4))
    doubt = {"column": "무게", "doubt": "wrong", "why": "이상합니다", "values": [odd]}
    r = diagnose_table(
        df, {}, target="결과", extra_questions=[doubt], answers={"scale:무게": "convert", "agent:무게": "missing"}
    )
    after = apply_plan(df, {}, r["plan"])["무게"]
    assert r["plan"]["unit_scale"]
    assert 1 <= after.isna().sum() <= 20
    assert np.isnan(after.iloc[0])


def test_unreadable_number_dates_are_blanked(rng):
    days = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 600, N), "D")
    joined = pd.Series(days.strftime("%Y%m%d").astype(int).to_numpy())
    joined[:4] = 20231301
    df = table(rng, 가입일=joined)
    r = diagnose_table(df, {}, target="결과")
    after = prepare_rows(df, {}, r["plan"])["가입일"]
    assert any(f["code"] == "unread_date" for f in r["findings"])
    assert after.isna().sum() == 4


# ---------------------------------------------------------------------------
# 진단이 본 표 = 학습할 표
# ---------------------------------------------------------------------------
def test_last_diagnosed_table_equals_the_table_for_training(rng, monkeypatch):
    """여러 문제가 겹쳐도, 질문에 답한 뒤 진단이 마지막으로 본 표와 plan 을 적용한 표가 같다."""
    from pipelines.tabular_ml.diagnosis import diagnose_table as diagnose_module

    weight = rng.normal(65, 9, N).round(1)
    weight[:150] = (weight[:150] * 1000).round()
    weight[150:170] = -999
    when = (pd.Timestamp("2021-03-01") + pd.to_timedelta(rng.integers(0, 900, N), "D")).strftime("%Y-%m-%d").to_numpy()
    when = pd.Series(when, dtype=object)
    when[200:230] = "1900-01-01"
    when[230:233] = "미정"
    size = pd.Series(rng.normal(10, 2, N).round(2).astype(str), dtype=object)
    size[300:310] = "측정불가"
    age = put(rng.integers(20, 70, N), slice(400, 405), 455)
    df = table(rng, 고객번호=np.arange(N) + 5000, 무게=weight, 가입일=when, 크기=size, 나이=age)
    copies = df.iloc[500:580].assign(고객번호=np.arange(80) + 90_000)
    df = pd.concat([df.iloc[:550], copies, df.iloc[550:]], ignore_index=True)

    seen = []

    class Spy(diagnose_module.WorkingTable):
        def __init__(self, *a):
            super().__init__(*a)
            seen.append(self)

    monkeypatch.setattr(diagnose_module, "WorkingTable", Spy)
    answers = {"target": "결과"}
    for _ in range(6):  # 사람이 하나씩 답해 나가는 것처럼, 새로 나온 질문에 이어서 답한다
        r = diagnose_table(df, {}, target="결과", answers=answers)
        waiting = [q for q in r["questions"] if q["blocking"] and q["answer"] is None]
        kept = {q["id"]: q["answer"] for q in r["questions"] if q["answer"] is not None}
        assert {k: v for k, v in answers.items() if k in ids(r)} == kept  # 준 답은 사라지지 않는다
        if not waiting:
            break
        for q in waiting:
            options = [o["value"] for o in q["options"]]
            answers[q["id"]] = next(v for v in ("missing", "convert", "dedupe", "keep", *options) if v in options)
    assert not waiting, (answers, r["plan"])
    plan = r["plan"]
    assert plan["missing_codes"]
    assert plan["unit_scale"], (answers, [f["text"] for f in r["findings"]])
    assert plan["dedupe"]
    table_now = prepare_rows(df, {}, plan)
    pd.testing.assert_frame_equal(seen[-1].table, table_now)
    work, _ = describe_columns(table_now, {}, plan["date_order"])
    pd.testing.assert_frame_equal(seen[-1].work, work)
    assert set(plan) <= set(Plan.__annotations__)


def test_plan_saved_before_the_change_still_works(rng):
    df = table(rng, 번호=np.arange(N), 금액=rng.permutation(N))
    df = pd.concat([df, df.iloc[:40].assign(번호=np.arange(40) + 5000)], ignore_index=True)
    old = {"sheet": None, "source_column": None, "drop_totals": True, "date_order": {}, "id_columns": ["번호"],
           "dedupe": True, "exclude": [], "target": "결과", "target_rule": None, "group_column": None}  # fmt: skip
    assert len(apply_plan(df, {}, old)) == N


def test_group_check_uses_the_right_answers_while_copies_are_unanswered(rng):
    """복사된 행이 표 가운데 있어도, 대상마다 정답이 하나인지 볼 때 다른 행의 정답을 붙이지 않는다."""
    lots = np.repeat([f"L{i:04d}" for i in range(300)], 4)
    n = len(lots)
    bad = np.repeat(rng.choice(["정상", "불량"], 300), 4)
    df = pd.DataFrame({"로트": lots, "온도": rng.normal(200, 9, n).round(2), "압력": rng.normal(5, 1, n).round(3)})
    df["결과"] = bad
    df = pd.concat([df.iloc[:400], df.iloc[300:330], df.iloc[400:]], ignore_index=True)
    r = diagnose_table(df, {}, target="결과", answers={"copies": "unknown"})
    assert "entity:로트" in ids(r)


@pytest.mark.parametrize(("answer", "numeric"), [(None, True), ("number", True), ("text", False), ("unknown", True)])
def test_number_column_with_some_words_is_asked(rng, answer, numeric):
    size = pd.Series(rng.normal(10, 2, N).round(2).astype(str), dtype=object)
    size[:100] = rng.choice(["중간", "아주 큼", "작은 편", "표 참고"], 100)
    df, info = read_table(table(rng, 크기=size).to_csv(index=False).encode(), "csv")
    r = diagnose_table(df, info, target="결과", answers={"number:크기": answer} if answer else {})
    asked = next(q for q in r["questions"] if q["id"] == "number:크기")
    assert asked["blocking"] and asked["default"] == "number"
    after = apply_plan(df, info, r["plan"])["크기"]
    assert pd.api.types.is_numeric_dtype(after) is numeric
    assert after.isna().sum() == (100 if numeric else 0)


def test_later_summary_copies_the_confirmed_facts(rng):
    """요약은 진단이 정한 분류/회귀·번호 열·시간 열을 그대로 옮긴다."""
    df = table(rng, 고객번호=np.arange(N) + 5000, 가입일=pd.date_range("2022-01-01", periods=N).strftime("%Y-%m-%d"))
    r = diagnose_table(df, {}, target="결과")
    state = SimpleNamespace(target_column="결과", task=None, category_extras={"tabular": {"diagnosis": r}})
    told = facts_from_diagnosis(apply_plan(df, {}, r["plan"]), state)
    assert told == {"task": "classification", "ids": ["고객번호"], "leaks": [], "times": ["가입일"]}
    alone = facts_from_diagnosis(df, SimpleNamespace(target_column="결과", task=None, category_extras={}))
    assert (alone["task"], alone["ids"], alone["times"]) == (told["task"], told["ids"], told["times"])


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("연체일수", lambda g: g.normal(12, 15, N).round()),
        ("목표대비건수", lambda g: g.normal(15, 15, N).round()),
        ("heart_rate_variability", lambda g: (g.gamma(2.5, 14, N) + 2).round(1)),
        ("spread_bp", lambda g: g.gamma(2, 60, N).round(1)),
        ("company_age", lambda g: g.gamma(2, 18, N).round()),
    ],
)
def test_values_that_run_on_past_the_limit_are_kept(rng, name, make):
    """범위를 벗어나도 나머지와 이어지는 값이면 묻지 않고 지우지 않는다. 예측할 열이어도 막지 않는다."""
    df = table(rng, **{name: make(rng)})
    r = diagnose_table(df, {}, target="결과")
    assert ids(r, blocking=True) == []
    assert apply_plan(df, {}, r["plan"])[name].isna().sum() == 0
    assert not [q for q in ids(diagnose_table(df, {}, target=name), blocking=True) if q.startswith(f"range:{name}")]


def test_impossible_values_far_from_the_rest_are_blanked_and_told(rng):
    df = table(rng, 나이=put(rng.integers(20, 70, N), [1, 2, 3], [455, 210, -3]))
    r = diagnose_table(df, {}, target="결과")
    assert any(f["code"] == "impossible" for f in r["findings"])
    # 아무도 답하지 않으면 값을 바꾸지 않고 묻는다 — 빈 값으로 두는 것은 사람(또는 받침 있는 AI)이 정한다
    asked = [q for q in r["questions"] if q["id"].startswith("range:나이")]
    assert asked and all(q["blocking"] and q["backed"] for q in asked)
    assert apply_plan(df, {}, r["plan"])["나이"].isna().sum() == 0
    r = diagnose_table(df, {}, answers={q["id"]: "missing" for q in asked}, target="결과")
    assert apply_plan(df, {}, r["plan"])["나이"].isna().sum() == 3


def test_places_on_a_map_are_not_stopped_as_a_summary_table(rng):
    side = 30
    df = pd.DataFrame([(x, y) for x in range(side) for y in range(side)], columns=["x", "y"])
    df["습윤"] = rng.normal(0, 1, len(df)).round(2)
    df["결과"] = np.where(df["습윤"] + rng.normal(0, 1, len(df)) > 0, "예", "아니오")
    assert "grid" not in ids(diagnose_table(df, {}, target="결과"), blocking=True)


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (lambda n: ["예"] * n, "한 종류"),
        (lambda n: ["예"] * 10 + [None] * (n - 10), "10개뿐"),
        (lambda n: ["예"] * 3 + ["아니오"] * (n - 3), "20건 이상"),
        (lambda n: [f"K{i:05d}" for i in range(n)], "번호"),
    ],
)
def test_person_is_told_why_a_column_cannot_be_predicted(rng, make, reason):
    r = diagnose_table(table(rng, 결과=make(N)), {}, target="결과")
    asked = next(q for q in r["questions"] if q["id"] == "target")
    assert asked["blocking"]
    assert reason in asked["why"]


def test_a_wrong_guess_of_the_meaning_does_not_erase_good_values():
    """뜻을 잘못 짐작하면 멀쩡한 값이 여러 가지로 범위를 벗어난다. 0 같은 표시 하나만 벗어나면 그대로 묻는다."""
    rng = np.random.default_rng(1)
    weight = np.where(rng.random(400) < 0.4, rng.integers(100, 250, 400), rng.integers(20, 60, 400))
    marked = np.where(rng.random(400) < 0.4, 0, rng.integers(60, 180, 400))
    df = pd.DataFrame({"lwt": weight, "glu": marked, "y": rng.integers(0, 2, 400)})
    doubts = [{"doubt": "range", "why": "", "column": "lwt", "low": 10, "high": 60},
              {"doubt": "range", "why": "", "column": "glu", "low": 30, "high": 500}]  # fmt: skip
    r = diagnose_table(df, {}, target="y", extra_questions=doubts)
    asked = {q["column"]: q for q in r["questions"] if q["group"] == "range"}
    assert not asked["lwt"]["blocking"] and asked["lwt"]["default"] == "real"
    assert "lwt" not in r["plan"]["valid_range"]
    assert any(q["id"].startswith("code:glu") and q["blocking"] for q in r["questions"])
