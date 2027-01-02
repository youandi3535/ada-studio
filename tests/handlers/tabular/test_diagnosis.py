"""pipelines.tabular_ml.diagnosis — 1단계 진단의 계산과 판정 기준."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table


def _table(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + 0.8 * x[:, 1] + rng.normal(0, 1.2, n) > 0).astype(int)
    return pd.DataFrame(
        {"age": (40 + 10 * x[:, 0]).round(1), "score": (50 + 9 * x[:, 1]).round(2),
         "visits": (x[:, 2] * 5 + 20).round(), "city": rng.choice(["서울", "부산", "대구"], n), "churn": y}
    )  # fmt: skip


def _codes(r):
    return {f["code"] for f in r["findings"]}


def _answer_all(r):
    """막고 있는 질문에 첫 번째(모름이 아닌) 답을 고른다."""
    return {
        q["id"]: next(o["value"] for o in q["options"] if o["value"] != "unknown")
        for q in r["questions"]
        if q["blocking"] and q["answer"] is None
    }


def test_good_table_passes():
    df = _table()
    r = diagnose_table(df, {}, target="churn")
    assert r["verdict"]["level"] in ("pass", "caution"), r["verdict"]
    assert r["target"]["name"] == "churn" and r["target"]["type"] == "classification"
    assert set(r["inputs"]) == {"age", "score", "visits", "city"}


def test_too_few_rows_is_rejected():
    assert diagnose_table(_table(49), {}, target="churn")["verdict"]["level"] == "reject"
    assert diagnose_table(_table(80), {}, target="churn")["verdict"]["level"] != "reject", (
        "적어도 나눠서 확인할 수 있다"
    )


def test_no_usable_target_is_rejected():
    df = pd.DataFrame({"a": ["x"] * 300, "b": [1] * 300})
    assert diagnose_table(df, {})["verdict"]["level"] == "reject"


def test_target_with_one_rare_class_cannot_be_used():
    df = _table()
    df["churn"] = [1] * 10 + [0] * (len(df) - 10)
    r = diagnose_table(df, {}, target="churn")
    assert r["verdict"]["level"] in ("hold", "reject")


@pytest.mark.parametrize("answer", ["later", "unknown"])
def test_leaking_column_must_be_answered_then_is_removed(answer):
    df = _table()
    df["해지처리코드"] = df["churn"].map({0: "N", 1: "Y"})
    r = diagnose_table(df, {}, target="churn")
    assert r["verdict"]["level"] == "hold"
    r2 = diagnose_table(df, {}, target="churn", answers={"leak:해지처리코드": answer})
    assert r2["verdict"]["level"] in ("pass", "caution"), r2["verdict"]
    assert "해지처리코드" in r2["plan"]["exclude"]
    assert "해지처리코드" not in apply_plan(df, {}, r2["plan"]).columns


def test_keeping_a_leaking_column_is_never_a_clean_pass():
    df = _table()
    df["leak"] = df["churn"] * 7
    r = diagnose_table(df, {}, target="churn", answers={"leak:leak": "known"})
    assert r["verdict"]["level"] == "caution" and "leak" in r["inputs"]


def test_not_knowing_the_date_order_keeps_it_on_hold():
    df = _table()
    df["가입일"] = [f"{i % 12 + 1:02d}/{i % 11 + 1:02d}/2025" for i in range(len(df))]  # 월/일 인지 일/월 인지 모른다
    r = diagnose_table(df, {}, target="churn", answers={"dateorder:가입일": "unknown"})
    assert "dateorder:가입일" in {q["id"] for q in r["questions"]}
    assert r["verdict"]["level"] == "hold"


def test_personal_columns_never_reach_training():
    df = _table()
    df["연락처"] = [f"010-{i:04d}-0000" for i in range(len(df))]
    r = diagnose_table(df, {}, target="churn", pii={"연락처": "전화번호"})
    assert "연락처" in r["plan"]["exclude"] and "연락처" not in r["inputs"]
    assert "010-" not in str(r)


def test_agent_notes_can_only_make_it_stricter():
    df = _table()
    base = diagnose_table(df, {}, target="churn")["verdict"]["level"]
    r = diagnose_table(
        df,
        {},
        target="churn",
        extra_cautions=[{"text": "단위가 바뀐 것 같음", "columns": ["score"], "level": "caution"}],
    )
    assert base in ("pass", "caution") and r["verdict"]["level"] == "caution"
    short = diagnose_table(
        _table(49), {}, target="churn", extra_cautions=[{"text": "괜찮음", "columns": [], "level": "info"}]
    )
    assert short["verdict"]["level"] == "reject"


@pytest.mark.parametrize("seed", range(3))
def test_random_noise_target_is_flagged(seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd")).assign(label=rng.integers(0, 2, 600))
    r = diagnose_table(df, {}, target="label")
    assert r["verdict"]["level"] != "pass"


def test_rejudging_with_answers_settles(titanic_df):
    df = pd.concat([_table(), _table().head(40)], ignore_index=True)  # 똑같은 행 40개
    r = diagnose_table(df, {}, target="churn")
    for _ in range(4):
        more = _answer_all(r)
        if not more:
            break
        r = diagnose_table(df, {}, target="churn", answers={**r["answers"], **more})
    assert r["verdict"]["level"] in ("pass", "caution"), r["verdict"]
    clean = apply_plan(df, {}, r["plan"])
    assert r["plan"]["target"] in clean.columns and clean["churn"].notna().all()


# ---------------------------------------------------------------------------
# 공개 자료에서 실제로 나왔던 잘못된 경보 — 멀쩡한 자료를 막지 않는다
# ---------------------------------------------------------------------------
def _read(df: pd.DataFrame):
    from tools.table_reader import read_table

    return read_table(df.to_csv(index=False).encode(), "csv")


def test_plus_minus_answers_are_not_missing_values():
    df = _table()
    df["churn"] = df["churn"].map({0: "-", 1: "+"})
    got, info = _read(df)
    assert sorted(got["churn"].unique()) == ["+", "-"]
    assert diagnose_table(got, info, target="churn")["target"]["type"] == "classification"


def test_all_combinations_table_is_not_repeated_records():
    import itertools

    rows = list(itertools.product(range(1, 6), repeat=4))
    df = pd.DataFrame(rows, columns=["left_w", "left_d", "right_w", "right_d"])
    df["side"] = np.where(df.left_w * df.left_d > df.right_w * df.right_d, "L", "R")
    assert "hidden_entity" not in {q["id"] for q in diagnose_table(df, {}, target="side")["questions"]}


def test_derived_fee_column_is_not_an_entity():
    df = _table()
    df["minutes"] = np.random.default_rng(0).integers(0, 150, len(df)) / 10
    df["charge"] = (df["minutes"] * 0.27).round(2)
    assert "entity:minutes" not in {q["id"] for q in diagnose_table(df, {}, target="churn")["questions"]}


def test_small_numbers_adding_up_by_chance_are_not_totals():
    rng = np.random.default_rng(0)
    df = _table(700)
    df["a"], df["b"] = rng.geometric(0.15, 700), rng.geometric(0.12, 700)
    df["c"] = df["a"] * 250
    assert "hidden_totals" not in {q["id"] for q in diagnose_table(df, {}, target="churn")["questions"]}


def test_mostly_zero_columns_are_not_repeated_records():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({"area": rng.normal(100, 20, n).round(1)})
    for name, rate in (("waterfront", 0.01), ("view", 0.08), ("renovated", 0.04)):
        df[name] = np.where(rng.random(n) < rate, rng.integers(1, 5, n), 0)
    df["price"] = (df["area"] * 3 + rng.normal(0, 10, n)).round(1)
    assert "hidden_entity" not in {q["id"] for q in diagnose_table(df, {}, target="price")["questions"]}


def test_repeated_people_are_found_even_when_the_name_is_masked():
    rng = np.random.default_rng(0)
    people = pd.DataFrame(
        {
            "sex": rng.choice(["M", "F"], 200, p=[0.6, 0.4]),
            "age": rng.integers(20, 90, 200),
            "height": rng.integers(150, 190, 200),
        }
    )
    df = people.loc[np.repeat(np.arange(200), 20)].reset_index(drop=True)
    df["pressure"] = rng.normal(120, 10, len(df)).round(1)
    df["visit_again"] = rng.integers(0, 2, len(df))
    assert "hidden_entity" in {q["id"] for q in diagnose_table(df, {}, target="visit_again")["questions"]}


@pytest.mark.parametrize("k", [3, 6, 10, 18])
def test_copied_answer_is_found_however_many_classes(k):
    rng = np.random.default_rng(0)
    y = rng.integers(0, k, 2000)
    df = pd.DataFrame(
        {"grade": [f"g{v}" for v in y], "a": rng.normal(size=2000), "text": [f"n{v}" for v in y], "code": y * 3 + 1}
    )
    asked = {q["id"] for q in diagnose_table(df, {}, target="grade")["questions"] if q["blocking"]}
    assert {"leak:text", "leak:code"} <= asked


def test_every_rare_class_is_dropped_not_just_the_listed_ones():
    from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan

    rng = np.random.default_rng(0)
    labels = ["A"] * 400 + ["B"] * 400 + [f"드문{i}" + "가" * 70 for i in range(30) for _ in range(1 + i % 3)]
    df = pd.DataFrame({"x": rng.normal(size=len(labels)), "z": rng.normal(size=len(labels)), "label": labels})
    d = diagnose_table(df, {}, target="label")  # 종류 32가지 — 많은 것만 남기고 묶을지 묻는다
    assert "target_many" in {q["id"] for q in d["questions"] if q["blocking"]}
    d = diagnose_table(df, {}, target="label", answers={"target_many": "top"})
    assert set(apply_plan(df, {}, d["plan"])["label"]) == {"A", "B", "기타"}
    few = df[df["label"].isin(["A", "B", *(f"드문{i}" + "가" * 70 for i in range(12))])]
    d = diagnose_table(few.reset_index(drop=True), {}, target="label", answers={"rare": "drop"})
    assert set(apply_plan(few, {}, d["plan"])["label"]) == {"A", "B"}


def test_same_missing_code_in_many_columns_is_asked_on_one_page():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"q{i}": np.where(rng.random(800) < 0.05, 99, rng.integers(1, 6, 800)) for i in range(12)})
    df["churn"] = rng.integers(0, 2, 800)
    codes = [q for q in diagnose_table(df, {}, target="churn")["questions"] if q["id"].startswith("code")]
    assert [q["id"] for q in codes] == [f"code:q{i}=99" for i in range(12)]
    assert {q["group"] for q in codes} == {"code"}  # 화면이 한 쪽에 모아 보인다
    d = diagnose_table(df, {}, target="churn", answers={q["id"]: "missing" for q in codes} | {"code:q3=99": "real"})
    assert d["plan"]["missing_codes"] == {f"q{i}": [99] for i in range(12) if i != 3}


def test_one_value_deciding_the_answer_is_measured_on_the_real_mix():
    rng = np.random.default_rng(0)
    n = 60_000
    y = (rng.random(n) < 0.01).astype(int)
    flag = np.where(y == 1, rng.random(n) < 0.6, rng.random(n) < 0.012)  # 실제 정밀도 약 34%
    df = pd.DataFrame({"x": rng.normal(size=n), "flag": np.where(flag, "Y", "N"), "churn": y})
    assert not any(
        f["code"] == "leak_check" and "거의 정해집니다" in f["text"]
        for f in diagnose_table(df, {}, target="churn")["findings"]
    )


def test_person_can_bring_back_a_column_mistaken_for_names():
    df = _table()
    df["담당"] = [["강남점", "서초점", "송파점", "마포점"][i % 4] for i in range(len(df))]
    found = {"담당": "이름"}
    r = diagnose_table(df, {}, target="이탈" if "이탈" in df else None, pii=found)
    q = next(q for q in r["questions"] if q["id"] == "pii:담당")
    assert q["safe"] == "personal" and r["pii"] == found and "담당" in r["plan"]["exclude"]
    r = diagnose_table(df, {}, target=r["plan"]["target"], pii=found, answers={"pii:담당": "keep"})
    assert r["pii"] == {} and "담당" not in r["plan"]["exclude"] and r["answers"]["pii:담당"] == "keep"


def test_names_mixed_with_numbers_cannot_be_brought_back():
    df = _table()
    df["성명"] = [["이영희 800101-2000007", "김민수", "박지호 010-1234-5678"][i % 3] for i in range(len(df))]
    r = diagnose_table(df, {}, target="churn", pii={"성명": "이름"}, answers={"pii:성명": "keep"})
    assert r["pii"] == {"성명": "이름"} and "성명" in r["plan"]["exclude"]
    assert not any(q["id"] == "pii:성명" for q in r["questions"])


def test_integer_codes_guessed_as_amounts_can_be_called_kinds():
    rng = np.random.default_rng(0)
    df = _table(900)
    df["grade"] = (df["age"] * 0.3 + rng.integers(0, 12, 900)).round().astype(int) % 25  # 0~24 정수 등급 25가지
    r = diagnose_table(df, {}, target="grade")
    q = next(q for q in r["questions"] if q["id"] == "target_kind")
    assert q["default"] == "regression" and r["target"]["type"] == "regression"
    r = diagnose_table(df, {}, target="grade", answers={"target_kind": "classification"})
    assert r["target"]["type"] == "classification"


def test_first_row_that_may_be_titles_is_shown_to_the_person():
    """숫자 제목인지 자료인지 모를 첫 줄은 어느 쪽으로 읽든 사람에게 알린다."""
    from tools.table_reader import read_table

    rng = np.random.default_rng(5)
    for top, code in (("1.0,1.1,1.3,lab", "header_maybe"), ("400,410,420,lab", "header_guess")):
        rows = [top] + [
            f"{a:.2f},{b:.2f},{c:.2f},{k}"
            for a, b, c, k in zip(*rng.normal(size=(3, 300)), rng.choice(["a", "b"], 300), strict=True)
        ]
        df, info = read_table("\n".join(rows).encode(), "csv")
        assert code in _codes(diagnose_table(df, info))


# ---------------------------------------------------------------------------
# 거절은 무슨 답을 해도 안 되는 자료에만 한다
# ---------------------------------------------------------------------------
def _copied(times=5):
    g = np.random.default_rng(0)
    one = pd.DataFrame({"나이": g.integers(20, 70, 40), "금액": g.normal(50, 9, 40), "해지": g.integers(0, 2, 40)})
    return pd.concat([one] * times, ignore_index=True)


def test_answer_that_leaves_too_few_rows_can_be_changed():
    r = diagnose_table(_copied(), {}, target="해지", answers={"copies": "dedupe"})
    assert r["verdict"]["level"] == "hold" and r["stopped_by_answer"] and "40개뿐" in r["verdict"]["reasons"][0]
    assert not [f for f in r["findings"] if f["level"] == "reject"]
    assert not diagnose_table(_copied(), {}, target="해지", answers={"copies": "keep"})["stopped_by_answer"]


def test_answer_that_drops_every_column_can_be_changed():
    g = np.random.default_rng(0)
    y = g.integers(0, 2, 400)
    df = pd.DataFrame({"점수": y + g.normal(0, 0.05, 400), "y": y})
    r = diagnose_table(df, {}, target="y", answers={"leak:점수": "later"})
    assert r["verdict"]["level"] == "hold" and r["stopped_by_answer"]


def test_table_no_answer_can_save_is_refused_even_with_answers():
    assert diagnose_table(_copied(1), {}, target="해지")["verdict"]["level"] == "reject"
    only_id = pd.DataFrame({"id": [f"K{i:05d}" for i in range(400)], "y": [0, 1] * 200})
    for given in ({"target": "y"}, {"answers": {"target": "y"}}):
        assert diagnose_table(only_id, {}, **given)["verdict"]["level"] == "reject"


def test_last_question_shows_strong_columns_first():
    g = np.random.default_rng(0)
    y = g.integers(0, 2, 600)
    df = pd.DataFrame({"약함": g.normal(size=600), "걸린시간": y * 1.2 + g.normal(size=600), "y": y})
    q = next(q for q in diagnose_table(df, {}, target="y")["questions"] if q["id"] == "future_cols")
    assert q["options"][1]["value"] == "걸린시간" and "맞힌 정도" in q["options"][1]["label"]
    assert q["options"][2] == {"value": "약함", "label": "약함"}


def test_column_mistaken_for_names_is_asked_before_refusing():
    df = pd.DataFrame({"담당자명": ["김민수", "이서연", "박지훈", "최유진"] * 100, "재구매": [0, 1, 1, 0, 1] * 80})
    given = {"target": "재구매", "pii": {"담당자명": "이름"}}
    r = diagnose_table(df, {}, **given)
    assert r["verdict"]["level"] == "hold" and not r["stopped_by_answer"]
    assert [q["id"] for q in r["questions"] if q["blocking"]] == ["pii:담당자명"]
    assert diagnose_table(df, {}, **given, answers={"pii:담당자명": "keep"})["verdict"]["level"] in ("pass", "caution")
    assert diagnose_table(df, {}, **given, answers={"pii:담당자명": "personal"})["stopped_by_answer"]


def test_question_that_cannot_help_does_not_delay_the_refusal():
    df = pd.DataFrame({"id": [f"K{i:05d}" for i in range(400)], "상수": "x", "y": ["Y", None] * 200})
    assert diagnose_table(df, {}, target="y")["verdict"]["level"] == "reject"


def test_two_answers_that_block_together_can_be_changed():
    g = np.random.default_rng(0)
    y = g.integers(0, 2, 80)
    df = pd.concat([pd.DataFrame({"점수": y + g.normal(0, 0.05, 80), "y": y})] * 5, ignore_index=True)
    both = {"copies": "dedupe", "leak:점수": "later"}  # 하나만 바꿔서는 살아나지 않는다
    r = diagnose_table(df, {}, target="y", answers=both)
    assert r["verdict"]["level"] == "hold" and r["stopped_by_answer"], r["verdict"]
    for one in both:
        kept = {k: v for k, v in both.items() if k == one}
        assert diagnose_table(df, {}, target="y", answers=kept)["verdict"]["level"] != "reject"


def test_refusal_does_not_try_answers_without_end(monkeypatch):
    """모호한 날짜 열이 많은 표 — 답을 바꿔 보는 횟수에 끝이 있고, 다 못 해 봤으면 거절하지 않고 묻는다."""
    from pipelines.tabular_ml.diagnosis import diagnose_table, unusable_table_checks

    g, n = np.random.default_rng(0), 400
    days = {f"d{i}": [f"{a:02d}/{b:02d}/2024" for a, b in g.integers(1, 13, (n, 2))] for i in range(12)}
    df, calls, real = pd.DataFrame(days), [], diagnose_table.diagnose_table
    monkeypatch.setattr(diagnose_table, "diagnose_table", lambda *a, **k: calls.append(1) or real(*a, **k))
    r = real(df, {})
    assert len(calls) <= unusable_table_checks.MAX_RETRIES + 1 and r["verdict"]["level"] == "hold"


def test_safe_answer_must_be_one_of_the_choices():
    from pipelines.tabular_ml.diagnosis.diagnosis_report import DiagnosisReport

    with pytest.raises(ValueError, match="안전한 답"):
        DiagnosisReport({}).ask_question("x", "x", "x", [("a", "A")], blocking=True, safe="b")
