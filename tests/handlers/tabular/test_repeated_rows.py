"""복사된 행·번호 없이 되풀이되는 대상·같은 때 두 번·시간에 따른 변화를 찾는지, 깨끗한 표는 건드리지 않는지."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.copy_checks import find_copies, find_same_columns
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.drift_checks import find_drift


def _houses(g, n=1000):
    return pd.DataFrame(
        {
            "면적": g.gamma(4, 20, n).round(2),
            "가격": g.gamma(3, 900, n).round(1),
            "방": g.integers(1, 6, n),
            "층": g.integers(1, 30, n),
            "구": g.choice(list("가나다라마"), n),
            "팔림": g.integers(0, 2, n),
        }
    )


def _codes(r):
    return {f["code"] for f in r["findings"]}


def _ask(r, qid):
    return next((q for q in r["questions"] if q["id"] == qid), None)


# ---------------------------------------------------------------------------
# 복사된 행
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("share", "must"), [(0.005, False), (0.02, True), (0.2, True)])
def test_copied_rows_are_asked_and_only_removed_when_told(share, must):
    g = np.random.default_rng(0)
    d = _houses(g)
    extra = int(len(d) * share)
    df = pd.concat([d, d.iloc[:extra]], ignore_index=True).assign(번호=lambda x: np.arange(len(x)) + 100)
    r = diagnose_table(df, {}, target="팔림")
    assert _ask(r, "copies")["blocking"] is must
    assert len(apply_plan(df, {}, r["plan"])) == len(df)
    r = diagnose_table(df, {}, target="팔림", answers={"copies": "dedupe"})
    assert len(apply_plan(df, {}, r["plan"])) == len(d)


def test_copies_with_a_little_noise_are_found():
    g = np.random.default_rng(1)
    d = _houses(g, 2000)
    noisy = d.iloc[:300].copy()
    for c in ("면적", "가격"):
        noisy[c] *= 1 + g.normal(0, 0.001, len(noisy))
    found = find_copies(pd.concat([d, noisy], ignore_index=True), [])
    assert 280 <= len(found["rows"]) <= 330
    assert found["near"] > found["same"]


@pytest.mark.parametrize("seed", range(4))
def test_rows_that_meet_by_chance_are_not_copies(seed):
    g = np.random.default_rng(seed)
    few = pd.DataFrame({f"문항{i}": g.integers(1, 4, 1500) for i in range(5)}).assign(y=g.integers(0, 2, 1500))
    found = find_copies(few, [])
    assert found is None or not len(found["rows"])
    assert find_copies(_houses(g), []) is None
    assert "copies" not in _codes(diagnose_table(few, {}, target="y"))


def test_same_columns_under_other_names_are_named():
    d = _houses(np.random.default_rng(2))
    df = d.assign(면적_제곱피트=(d["면적"] * 10.7639), 구코드=d["구"].map({k: i for i, k in enumerate("가나다라마")}))
    groups = [set(group) for group in find_same_columns(df, list(df.columns))]
    assert {"면적", "면적_제곱피트"} in groups
    assert {"구", "구코드"} in groups
    assert len(groups) == 2


# ---------------------------------------------------------------------------
# 번호가 없는 대상
# ---------------------------------------------------------------------------
def _visits(seed, people=200, n=1200):
    g = np.random.default_rng(seed)
    who = pd.DataFrame(
        {
            "나이": g.integers(20, 80, people),
            "성별": g.choice(["남", "여"], people),
            "키": g.normal(168, 8, people).round(1),
            "혈액형": g.choice(["A", "B", "O", "AB"], people),
        }
    )
    d = who.iloc[g.integers(0, people, n)].reset_index(drop=True)
    return d.assign(혈당=g.normal(100, 15, n).round(), 맥박=g.integers(55, 100, n), 재입원=g.integers(0, 2, n))


@pytest.mark.parametrize("seed", range(3))
def test_people_without_a_number_are_noticed(seed):
    assert _ask(diagnose_table(_visits(seed), {}, target="재입원"), "hidden_entity")


@pytest.mark.parametrize("seed", range(3))
def test_unrelated_people_are_not_called_repeated(seed):
    g, n = np.random.default_rng(seed), 1200
    d = pd.DataFrame(
        {
            "나이": g.integers(20, 60, n),
            "성별": g.choice(["남", "여"], n),
            "지역": g.choice(["서울", "부산", "대구"], n),
            "자녀수": g.integers(0, 4, n),
            "방문": g.poisson(3, n),
            "이탈": g.integers(0, 2, n),
        }
    )
    assert not {"hidden_entity", "entity", "copies"} & _codes(diagnose_table(d, {}, target="이탈"))


def test_numbered_recordings_of_one_person_are_one_entity():
    """녹음 이름이 S01_1, S01_2 … 이면 사람은 S01 하나다."""
    g = np.random.default_rng(3)
    names = [f"S{i:02d}_{k}" for i in range(1, 41) for k in range(1, 7)]
    sick = np.repeat(g.integers(0, 2, 40), 6)
    d = pd.DataFrame({"name": names, "jitter": g.normal(1, 0.2, 240).round(4), "shimmer": g.normal(3, 1, 240).round(4)})
    r = diagnose_table(d.assign(status=sick), {}, target="status")
    assert any("entity" in f["code"] for f in r["findings"])


# ---------------------------------------------------------------------------
# 시간
# ---------------------------------------------------------------------------
def _shop_days(g, n_days=200):
    days = pd.date_range("2024-01-01", periods=n_days)
    d = pd.DataFrame([(s, t) for s in ("A01", "B02", "C03", "D04", "E05") for t in days], columns=["지점", "일자"])
    return d.assign(온도=g.normal(20, 8, len(d)).round(1), 손님=g.poisson(80, len(d)), 품절=g.integers(0, 2, len(d)))


def test_same_shop_and_day_twice_is_noticed():
    g = np.random.default_rng(4)
    d = _shop_days(g)
    again = d.sample(30, random_state=1).assign(온도=g.normal(20, 8, 30).round(1), 손님=g.poisson(80, 30))
    assert "time_twice" in _codes(diagnose_table(pd.concat([d, again], ignore_index=True), {}, target="품절"))
    assert "time_twice" not in _codes(diagnose_table(d, {}, target="품절"))


def test_many_orders_on_one_day_are_ordinary():
    g, n = np.random.default_rng(5), 2000
    d = pd.DataFrame(
        {
            "주문일": pd.Timestamp("2023-01-01") + pd.to_timedelta(g.integers(0, 700, n), "D"),
            "지점": g.choice(list("ABCDEFGH"), n),
            "금액": g.gamma(2, 50, n).round(1),
            "반품": g.integers(0, 2, n),
        }
    )
    assert "time_twice" not in _codes(diagnose_table(d, {}, target="반품"))


def test_drift_names_the_moved_column_and_not_the_season():
    g, n = np.random.default_rng(6), 3000
    day = pd.Series(pd.date_range("2021-01-01", periods=n, freq="8h"))
    turn = np.arange(n) / n
    d = pd.DataFrame(
        {
            "금리": g.normal(2, 0.4, n) + 2 * (turn > 0.5),
            "기온": 12 + 12 * np.sin(2 * np.pi * day.dt.dayofyear / 365) + g.normal(0, 2, n),
            "나이": g.normal(45, 9, n),
        }
    )
    moved = {e["column"]: e["repeats"] for e in find_drift(d, day, list(d))}
    assert moved["금리"] is False
    assert moved.get("기온", True) is True
    assert "나이" not in moved


def test_the_number_of_a_new_subject_is_not_an_input():
    """처음 보는 대상을 예측한다고 답하면, 대상 번호는 배운 적 없는 값이라 입력에서 뺀다. 이미 아는 대상이면 둔다."""
    rng = np.random.default_rng(1)
    pid = np.repeat(np.arange(300), 2)
    df = pd.DataFrame(
        {"patient_id": pid, "age": np.repeat(rng.integers(30, 80, 300), 2), "dose": rng.normal(5, 1, 600).round(2),
         "y": rng.integers(0, 2, 600)}
    )  # fmt: skip
    new = diagnose_table(df, {}, target="y", answers={"entity:patient_id": "new"})
    same = diagnose_table(df, {}, target="y", answers={"entity:patient_id": "same"})
    assert "patient_id" in new["plan"]["exclude"] and "patient_id" not in same["plan"]["exclude"]
    assert "patient_id" not in new["inputs"] and "patient_id" in same["inputs"]
