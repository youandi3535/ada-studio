"""애매한 것은 사람에게 묻고 답대로 하는지 — 뜻 없는 이름, 나중에 적는 열, 이상한 날짜, 파일을 읽은 방법."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import find_pii_columns
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns
from pipelines.tabular_ml.diagnosis.column_names import clean_meaning, find_nameless, get_display_name, use_meanings
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.row_checks import find_entities
from tools.table_reader import read_table

N = 600
NONE = ["__none__"]


@pytest.fixture
def df():
    """x0 은 나이(300 이 셋), x1 은 요금, x2 는 고객 이름, x3 은 해지가 정해진 뒤 적는 통화 시간."""
    rng = np.random.default_rng(5)
    age = rng.integers(19, 80, N).astype(float)
    age[[3, 70, 400]] = 300
    fee = rng.normal(50, 10, N).round(2)
    out = np.where(fee + rng.normal(0, 8, N) > 50, "예", "아니오")
    late = np.where(out == "예", rng.normal(300, 120, N), rng.normal(220, 120, N)).round(1)
    return pd.DataFrame(
        {"x0": age, "x1": fee, "x2": rng.choice(["김민수", "이영희", "박철수", "최지은"], N), "x3": late, "해지": out}
    )


def run(df, answers=None, info=None, **kw):
    kw.setdefault("target", "해지")
    return diagnose_table(df, info or {}, answers=answers or {}, pii=find_pii_columns(df), **kw)


def ask(r, qid):
    return next((q for q in r["questions"] if q["id"] == qid), None)


def meanings(r):
    return [q["column"] for q in r["questions"] if q["group"] == "meaning"]


# ---------------------------------------------------------------------------
# 이름만으로 뜻을 알 수 없는 열
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("names", "nameless"),
    [
        (["x0", "x1", "y"], ["x0", "x1"]),
        (["V1", "V2", "Amount", "Class"], ["V1", "V2"]),
        (["col_3", "Unnamed: 2", "feature12", "열3", "항목 4"], ["col_3", "Unnamed: 2", "feature12", "열3", "항목 4"]),
        (["3", "17.5", "a", "B"], ["3", "17.5", "a", "B"]),
        (["x", "y", "z", "품질"], ["x", "y", "z"]),  # 세 방향의 크기 — 맞힐 값 y 가 아니다
        (["2019", "2020", "나이", "월", "키", "co2", "pm10", "id", "Q4", "value", "data"], []),
    ],
)
def test_names_without_meaning_are_found(names, nameless):
    assert find_nameless(names) == nameless


def test_meaning_is_asked_before_anything_else_and_blank_goes_on(df):
    r = run(df)
    assert meanings(r) == ["x0", "x1", "x2", "x3"] or meanings(r) == ["x0", "x1", "x3"]
    q = ask(r, "meaning:x0")
    assert q["blocking"] and q["kind"] == "text" and "300" in q["reason"]
    assert not ask(r, "range:x0") or "나이" not in ask(r, "range:x0")["title"]
    r = run(df, {f"meaning:{c}": "unknown" for c in ("x0", "x1", "x2", "x3")} | {"pii:x2": "keep"})
    assert r["verdict"]["level"] != "hold" and "x0" in r["inputs"]
    assert any("뜻을 모르는 열" in a for a in r["assumptions"])


def test_meaning_is_used_like_a_name_but_never_renames(df):
    """'나이 (세)' 라고 적으면 300 을 잡아내고, 열 이름과 계획은 그대로 x0 이다."""
    r = run(df, {"meaning:x0": "고객의 나이 (세)"})
    q = ask(r, "range:x0")
    assert q and "300" in q["why"] and "나이" in q["title"]
    assert q["blocking"] and r["plan"]["valid_range"].get("x0") is None  # 확실해도 누군가 판정하기 전에는 그대로 둔다
    r = run(df, {"meaning:x0": "고객의 나이 (세)", "range:x0": "missing"})
    assert "x0" in r["inputs"] and r["plan"]["valid_range"]["x0"][1] < 300
    assert r["plan"]["meanings"] == {"x0": "고객의 나이 (세)"}
    cleaned = apply_plan(df, {}, r["plan"])
    assert "x0" in cleaned and cleaned["x0"].max() < 100 and cleaned["x0"].isna().sum() == 3


def test_meaning_gives_the_same_diagnosis_as_a_good_name(df):
    """좋은 이름을 지우고 그 이름을 뜻으로 적어 주면 원래 이름일 때와 같은 것을 묻고 찾는다."""
    good = {"x0": "나이", "x1": "월요금", "x2": "고객이름", "x3": "통화시간"}
    named, coded = run(df.rename(columns=good)), run(df, {f"meaning:{c}": m for c, m in good.items()})
    back = {m: c for c, m in good.items()}

    def seen(r, names):
        ids = {
            ":".join([q["id"].split(":")[0], *(names.get(x, x) for x in q["id"].split(":")[1:])])
            for q in r["questions"]
        }
        return {i for i in ids if not i.startswith("meaning:")}, {
            (f["code"], *(names.get(c, c) for c in f["columns"])) for f in r["findings"]
        }  # fmt: skip

    assert seen(named, back) == seen(coded, {})


def test_personal_data_is_added_by_meaning_and_never_removed(df):
    r = run(df, {"meaning:x2": "고객 이름"})
    assert "x2" in r["pii"] and "x2" not in r["inputs"]
    named = df.rename(columns={"x1": "이메일"}).assign(이메일=[f"a{i}@b.co" for i in range(N)])
    r = run(named, {"meaning:이메일": "상품 이름"})
    assert "이메일" in r["pii"]


@pytest.mark.parametrize(
    "text",
    [
        "고객 이름",
        "환자의 이름",
        "담당 의사 이름",
        "성명",
        "customer name",
        "name of the patient",
        "선생님 이름",
        "학부모 이름",
        "이름과 성",
        "고객 이름을 적은 열",
        "환자 이름 열",
        "고객명",
        "patient names",
        "customer_name",
        "first name",
    ],
)
def test_person_name_by_meaning_is_hidden_whatever_the_values_look_like(df, text):
    """값이 'John'처럼 이름 티가 나지 않아도, 사람이 이름이라고 했으면 분석에서 빼고 보기도 지운다."""
    df = df.assign(x2=np.random.default_rng(0).choice(["John", "Mary", "Tom", "Ann"], N))
    assert "x2" not in run(df)["pii"]
    r = run(df, {"meaning:x2": text})
    assert "x2" in r["pii"] and "x2" not in r["inputs"]
    assert "John" not in ask(r, "meaning:x2")["reason"]


@pytest.mark.parametrize(
    "text",
    [
        "이름",
        "name",
        "이름입니다",
        "별 이름",
        "새 담당 이름",
        "지점 총괄 이름",
        "은행 창구 이름",
        "고객 등급표 이름",
        "사용 물감 이름",
        "담당자",
        "닉네임",
        "nurse in charge",
        "누구인지",
        "보호자",
        "담당 의사",
        "수취명",
        "성",
        "customer",
        "account manager",
    ],
)
def test_unclear_name_stays_hidden_until_the_person_says_otherwise(df, text):
    """누구의, 무엇의 이름인지 모르면 — 사람이 아니라고 할 때까지 가려 두고 되돌릴 수 있게 보인다."""
    df = df.assign(x2=np.random.default_rng(0).choice(["John", "Mary", "Tom", "Ann"], N))
    r = run(df, {"meaning:x2": text})
    assert ask(r, "pii:x2")["safe"] == "personal" and "x2" in r["pii"]
    assert "John" not in ask(r, "meaning:x2")["reason"]
    assert "x2" not in run(df, {"meaning:x2": text, "pii:x2": "keep"})["pii"]


@pytest.mark.parametrize("name, values, asked", [
    ("담당자", ["김철", "이영", "박준", "최민"], True), ("manager", ["John", "Mary", "Tom", "Ann"], True),
    ("teacher", ["math_1", "math_2", "art_1", "art_2"], False), ("보호자", ["유", "무", "유", "무"], False),
    ("회사명", ["가나", "다라", "마바", "사아"], False),
])  # fmt: skip
def test_column_called_after_a_person_is_asked_when_values_look_like_names(df, name, values, asked):
    df[name] = np.random.default_rng(0).choice(values, N)
    assert bool(ask(run(df, KNOWN), f"pii:{name}")) == asked


def test_meaning_that_is_a_person_but_values_are_yes_or_no_is_not_a_name(df):
    df = df.assign(x2=np.random.default_rng(0).choice(["yes", "no"], N))
    assert "x2" not in run(df, {"meaning:x2": "학생"})["pii"]


def test_product_name_is_not_personal(df):
    df = df.assign(x2=np.random.default_rng(0).choice(["bolt", "nut", "pipe", "wire"], N))
    for text in (
        "상품 이름",
        "name of product",
        "설비명",
        "상품 이름을 적은 열",
        "product_name",
        "약 이름",
        "고객사 이름",
        "이용 요금제 이름",
        "팀 이름",
        "고객 등급",
        "상담 종류",
        "제품 설명",
        "구매 방법",
    ):
        assert "x2" not in run(df, {"meaning:x2": text})["pii"]


def test_name_column_with_many_values_is_asked_not_dropped_silently(df):
    df = df.assign(name=[f"item {chr(97 + i % 26)}{chr(97 + i % 23)} bar" for i in range(N)])
    q = ask(run(df, KNOWN), "pii:name")
    assert q["blocking"] and "bar" not in q["why"] + q["reason"]
    assert "name" in run(df, {**KNOWN, "pii:name": "personal"})["pii"]
    assert "name" not in run(df, {**KNOWN, "pii:name": "keep"})["pii"]


def test_wrong_meaning_that_leaves_nothing_can_be_corrected():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x0": rng.permutation(90_000)[:N] + 10_000, "x1": rng.permutation(90_000)[:N] + 10_000})
    df["결과"] = np.where(df["x0"] + rng.normal(0, 20_000, N) > 55_000, "예", "아니오")
    r = run(df, {"meaning:x0": "고객 번호", "meaning:x1": "회원 번호"}, target="결과")
    if not r["inputs"]:
        assert r["verdict"]["level"] == "hold" and any("뜻" in x for x in r["verdict"]["reasons"])


def test_unsure_columns_do_not_come_back_twelve_at_a_time(df):
    rng = np.random.default_rng(8)
    many = {f"q{chr(97 + i // 26)}{chr(97 + i % 26)}z": rng.normal(size=N) for i in range(30)}
    df = pd.DataFrame({**many, "해지": df["해지"]})
    first = meanings(run(df, unsure=list(many)))
    assert len(first) == 12
    again = run(df, {f"meaning:{c}": "unknown" for c in first}, unsure=list(many))
    assert [q for q in again["questions"] if q["group"] == "meaning" and q["answer"] is None] == []


def test_what_the_person_wrote_is_cleaned():
    assert clean_meaning("  나이\n(세)\x00 ") == "나이 (세)"
    assert clean_meaning("모름") is None and clean_meaning(" ? ") is None and clean_meaning(None) is None
    assert len(clean_meaning("가" * 500)) == 60
    assert "010-1234-5678" not in clean_meaning("담당자 010-1234-5678")
    with use_meanings({"x0": "나이"}):
        assert get_display_name("x0") == "x0(나이)"
    assert get_display_name("x0") == "x0"


def test_changing_one_meaning_keeps_the_other_answers(df):
    answers = {"meaning:x0": "나이", "meaning:x1": "요금", "meaning:x2": "unknown", "meaning:x3": "통화 시간"}
    r = run(df, {**answers, "range:x0": "real"})
    assert ask(r, "range:x0")["answer"] == "real"
    r = run(df, {**answers, "range:x0": "real", "meaning:x1": "월 요금"})
    assert ask(r, "range:x0")["answer"] == "real" and ask(r, "meaning:x1")["answer"] == "월 요금"


def test_too_many_nameless_columns_are_asked_once():
    rng = np.random.default_rng(1)
    wide = pd.DataFrame(rng.normal(size=(N, 40)), columns=[f"f{i}" for i in range(40)])
    wide["결과"] = np.where(wide["f0"] + rng.normal(size=N) > 0, "예", "아니오")
    r = run(wide, target="결과")
    assert not meanings(r) and ask(r, "nameless")["blocking"]
    assert run(wide, {"nameless": "keep"}, target="결과")["verdict"]["level"] != "hold"
    assert run(wide, {"nameless": "fix"}, target="결과")["verdict"]["level"] == "hold"


def test_column_the_ai_could_not_read_is_asked_and_kept_when_unknown(df):
    df = df.rename(columns={"x0": "나이", "x1": "요금", "x2": "담당", "x3": "qrz"})
    assert "qrz" not in meanings(run(df))
    assert "AI" in ask(run(df, unsure=["qrz"]), "meaning:qrz")["reason"]
    r = run(df, {"meaning:qrz": "unknown"}, unsure=["qrz"])
    assert "qrz" in r["inputs"]


# ---------------------------------------------------------------------------
# 예측하는 시점에는 아직 모르는 열 — 숫자만 보아서는 알 수 없다
# ---------------------------------------------------------------------------
KNOWN = {"meaning:x0": "나이", "meaning:x1": "요금", "meaning:x2": "고객 이름", "meaning:x3": "통화 시간"}
KNOWN["pii:x2"] = "personal"
KNOWN["range:x0"] = "missing"  # 나이 300 — 있을 수 없는 값을 판정해 넘긴다


def test_late_columns_are_always_confirmed_after_the_investigation(df):
    assert not ask(run(df, KNOWN), "future_cols")["blocking"]
    r = run(df, KNOWN, ask_when=True, guesses={"x1": "월 요금"})
    q = ask(r, "future_cols")
    assert q["blocking"] and r["verdict"]["level"] == "hold" and q["options"][0]["value"] == "__none__"
    assert any("통화 시간" in o["label"] for o in q["options"])


def test_empty_choice_is_not_an_answer_but_none_is(df):
    assert run(df, {**KNOWN, "future_cols": []}, ask_when=True)["verdict"]["level"] == "hold"
    assert run(df, {**KNOWN, "future_cols": ["이제 없는 열"]}, ask_when=True)["verdict"]["level"] == "hold"
    r = run(df, {**KNOWN, "future_cols": NONE}, ask_when=True)
    assert r["verdict"]["level"] != "hold" and "x3" in r["inputs"]
    r = run(df, {**KNOWN, "future_cols": ["x3"]}, ask_when=True)
    assert r["verdict"]["level"] != "hold" and "x3" in r["plan"]["exclude"] and "x3" not in r["inputs"]


def test_possible_range_from_the_ai_is_asked_not_applied_silently(df):
    """AI 가 뜻을 보고 말한 '있을 수 있는 범위'는 사람에게 묻는 근거일 뿐이다."""
    doubt = [{"column": "x1", "doubt": "range", "why": "요금은 70을 넘지 않는다", "low": 0, "high": 70}]
    r = run(df, KNOWN, extra_questions=doubt)
    q = ask(r, "range:x1=meaning")
    if q is None:
        pytest.fail("AI 가 말한 범위를 묻지 않았다")
    assert q["blocking"] and "x1" not in r["plan"]["valid_range"]


@pytest.mark.parametrize("far, asked", [(0.1, True), (0.35, True), (0.8, True), (0.97, False)])
def test_ai_range_missed_by_many_values_is_never_silent(df, far, asked):
    """많이 벗어나도 묻고, 거의 다 벗어나면 AI 가 뜻을 잘못 짐작했다고 알린다."""
    g = np.random.default_rng(2)
    df["압력"] = np.where(g.random(N) < far, g.normal(90, 3, N), g.normal(60, 5, N)).round(1)
    r = run(df, KNOWN, extra_questions=[{"column": "압력", "doubt": "range", "why": "", "low": 0, "high": 79.5}])
    assert bool(ask(r, "range:압력=meaning")) == asked
    assert ("meaning_mismatch" in {f["code"] for f in r["findings"]}) != asked


def test_two_kinds_of_odd_values_in_one_column_are_asked_apart(df):
    """수량에 -5 도 있고 1,000,000 도 있으면 따로 묻고, 답한 쪽만 빈 값이 된다."""
    df["수량"] = np.random.default_rng(3).integers(1, 51, N)
    df.loc[[5, 6, 7], "수량"], df.loc[[8, 9], "수량"] = -5, 1_000_000
    r = run(df, KNOWN)
    assert ask(r, "range:수량")["blocking"] and ask(r, "range:수량=far")["blocking"]
    one = run(df, {**KNOWN, "range:수량": "real", "range:수량=far": "missing"})["plan"]["valid_range"]["수량"]
    assert one[0] is None and one[1] >= 50
    both = run(df, {**KNOWN, "range:수량": "missing", "range:수량=far": "missing"})["plan"]["valid_range"]["수량"]
    assert both[0] == 0 and both[1] < 1_000_000


@pytest.mark.parametrize("first", ["real", "missing"])
@pytest.mark.parametrize("then", ["real", "missing"])
def test_each_kind_of_odd_value_follows_its_own_answer(df, first, then):
    """환불(-5)은 실제 값, 1,000 이 넘는 금액만 잘못이라고 하면 환불은 그대로 남는다. 같은 쪽에 있어도 그렇다."""
    from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan

    df["금액"] = np.random.default_rng(6).integers(20, 900, N).astype(float)
    df.loc[[1, 2, 3], "금액"], df.loc[[4, 5], "금액"], df.loc[[6, 7], "금액"] = -5, 1_100, 5
    doubt = [{"column": "금액", "doubt": "range", "why": "", "low": 10, "high": 1_000}]
    r = run(df, {**KNOWN, "range:금액": first, "range:금액=meaning": then}, extra_questions=doubt)
    left = apply_plan(df, {}, r["plan"])["금액"]
    assert (left == -5).sum() == (3 if first == "real" else 0)
    assert (left == 1_100).sum() == (left == 5).sum() == (2 if then == "real" else 0)


@pytest.mark.parametrize("target, blanks", [(None, 0), ("금액", 0), ("금액", 20)])
def test_only_values_answered_as_wrong_are_blanked_in_every_combination(df, target, blanks):
    """세 종류 × (실제 값·빈 값·모름·아직) 모든 조합에서, 지워진 값 = 빈 값으로 두라고 한 질문의 값."""
    from itertools import product

    from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import clean_values

    df = df.iloc[:300].copy()
    df["금액"] = np.random.default_rng(7).integers(1_000, 9_000, 300).astype(float)
    kinds = {"range:금액": [-50.0, -80.0], "range:금액=far": [5e6, 5.1e6], "range:금액=meaning": [11_000.0, 12_000.0]}
    for i, v in enumerate(v for values in kinds.values() for v in values):
        df.loc[df.index[i], "금액"] = v
    df.loc[df.index[100 : 100 + blanks], "금액"] = np.nan
    doubt = [{"column": "금액", "doubt": "range", "why": "", "low": 0, "high": 10_000}]
    for said in product(["real", "missing", "unknown", None], repeat=3):
        answers = {**KNOWN, **{k: v for k, v in zip(kinds, said, strict=True) if v}}
        r = diagnose_table(df, {}, target=target, answers=answers, pii=find_pii_columns(df), extra_questions=doubt)
        assert [q["id"] for q in r["questions"] if q["id"].startswith("range:금액")] == list(kinds)
        plan = r["plan"]
        wanted = {v for (k, values), a in zip(kinds.items(), said, strict=True) if a == "missing" for v in values}
        seen = set(df.loc[clean_values(df[["금액"]], {}, plan)["금액"].isna() & df["금액"].notna(), "금액"])
        unknown = plan["target_unknown"]  # 원래 빈칸이 있는 정답은 따로 적는다
        if unknown:
            low, high = unknown["range"] or (None, None)
            seen |= {v for v in df["금액"] if low is not None and v < low or high is not None and v > high}
            seen |= {v for v in df["금액"] if v in unknown["codes"]}
        assert seen == wanted, said


@pytest.mark.parametrize("target", [None, "키"])
def test_value_answered_as_wrong_is_blanked_even_after_matching_units(df, target):
    """미터로 적은 2.05 를 205cm 로 맞춘 뒤 '205 는 잘못'이라고 하면 그 행도 빈 값이 된다."""
    from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import clean_values

    g = np.random.default_rng(8)
    tall = g.normal(170, 8, N).clip(150, 195).round(1)
    tall[:60] = (tall[:60] / 100).round(3)
    tall[[0, 1, 2]], tall[200:203], tall[300:306] = [2.03, 2.05, 2.061], 900, [203, 204, 205, 206, 207, 208]
    df = df.assign(키=tall)
    said = {"scale:키": "convert", "range:키=far": "real", "range:키=meaning": "missing"}
    doubt = [{"column": "키", "doubt": "range", "why": "", "low": 120, "high": 202}]
    r = diagnose_table(
        df, {}, target=target, answers={**KNOWN, **said}, pii=find_pii_columns(df), extra_questions=doubt
    )
    assert {"scale:키", "range:키=far", "range:키=meaning"} <= {q["id"] for q in r["questions"]}
    left = clean_values(df[["키"]], {}, r["plan"])["키"]
    assert set(np.flatnonzero(left.isna())) == {0, 1, 2, *range(300, 306)}


def test_answer_does_not_move_to_another_question_when_the_meaning_is_given(df):
    df["amt2"] = np.random.default_rng(3).integers(1, 51, N)
    df.loc[[5, 6, 7], "amt2"], df.loc[[8, 9], "amt2"] = -5, 1_000_000
    before = {**KNOWN, "range:amt2=far": "missing"}
    assert ask(run(df, before), "range:amt2=far")["answer"] == "missing"
    r = run(df, {**before, "meaning:amt2": "수량"})
    assert ask(r, "range:amt2")["answer"] is None and ask(r, "range:amt2=far")["answer"] == "missing"


def test_ai_range_is_also_used_on_a_column_already_asked(df):
    """나이의 -3 을 규칙으로 물었어도, AI 가 말한 범위 밖의 다른 값까지 묻는다."""
    df["교육시간"] = np.random.default_rng(3).normal(40, 6, N).round()
    df.loc[[1, 2], "교육시간"], df.loc[[3, 4, 5], "교육시간"] = -900, 66
    r = run(df, KNOWN, extra_questions=[{"column": "교육시간", "doubt": "range", "why": "", "low": 0, "high": 60}])
    ids = [q["id"] for q in r["questions"] if q["id"].startswith("range:교육시간")]
    assert ids == ["range:교육시간=far", "range:교육시간=meaning"]


@pytest.mark.parametrize("share", [0.02, 0.08, 0.3])
def test_impossible_age_is_asked_however_many(df, share):
    g = np.random.default_rng(4)
    df["age"] = np.where(g.random(N) < share, 300, g.integers(20, 81, N))
    q = ask(run(df, KNOWN), "range:age")
    assert q and (q["blocking"] or share < 0.05)


@pytest.mark.parametrize("share", [0.01, 0.35, 0.7])
def test_discharge_before_admission_is_asked_however_many(df, share):
    g = np.random.default_rng(5)
    start = pd.Timestamp("2024-01-01") + pd.to_timedelta(g.integers(0, 300, N), "D")
    days = np.where(g.random(N) < share, -1, 1) * g.integers(1, 9, N)
    df = df.assign(입원일=start, 퇴원일=start + pd.to_timedelta(days, "D"))
    assert ask(run(df, KNOWN), "reversed:입원일|퇴원일")["blocking"]


def test_saved_range_without_an_end_does_not_crash(df):
    """무한대가 저장을 거치면 None 이 된다 — 그 범위는 쓰지 않는다."""
    r = run(df, KNOWN, extra_questions=[{"column": "x1", "doubt": "range", "why": "", "low": 0.0, "high": None}])
    assert not [q for q in r["questions"] if q["id"].startswith("range:x1")]


# ---------------------------------------------------------------------------
# 날짜
# ---------------------------------------------------------------------------
def test_reversed_and_future_dates_are_asked_and_applied(df):
    start = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(N) % 300, "D")
    end = start + pd.to_timedelta(3 + np.arange(N) % 9, "D")
    end = end.where(~np.isin(np.arange(N), [10, 20, 30]), start - pd.Timedelta(days=40))
    end = end.where(np.arange(N) != 50, pd.Timestamp("2031-05-05"))
    df = df.assign(입고일=start.strftime("%Y-%m-%d"), 출고일=end.strftime("%Y-%m-%d"))
    r = run(df, KNOWN, today="2026-12-20")
    q = ask(r, "reversed:입고일|출고일")
    assert q["blocking"] and "3" in q["why"] and ask(r, "future:출고일")["blocking"]
    wrong = {q["id"]: "missing", "future:출고일": "missing"}
    cleaned = apply_plan(df, {}, run(df, {**KNOWN, **wrong}, today="2026-12-20")["plan"])
    assert cleaned["입고일"].isna().sum() == 3 and cleaned["출고일"].isna().sum() == 4
    kept = apply_plan(df, {}, run(df, {**KNOWN, **dict.fromkeys(wrong, "real")}, today="2026-12-20")["plan"])
    assert kept["출고일"].isna().sum() == 0


def test_excel_dates_follow_the_answer_too(df):
    """엑셀의 날짜 칸은 글자가 아니라 날짜로 읽힌다 — 그때도 잘못 적은 날짜를 비운다."""
    start = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(N) % 300, "D")
    end = (start + pd.Timedelta(days=5)).where(np.arange(N) >= 3, start - pd.Timedelta(days=40))
    end = end.where(np.arange(N) != 50, pd.Timestamp("2031-05-05"))
    df = df.assign(입고일=start, 출고일=end)
    answers = {**KNOWN, "reversed:입고일|출고일": "missing", "future:출고일": "missing"}
    cleaned = apply_plan(df, {}, run(df, answers, today="2026-12-20")["plan"])
    assert cleaned["입고일"].isna().sum() == 3 and cleaned["출고일"].isna().sum() == 4


def test_many_odd_values_are_not_passed_over_in_silence(df):
    """벗어난 값이 많아도 조용히 지나가지 않는다 — 이름을 잘못 읽은 것인지도 사람이 안다."""
    rng = np.random.default_rng(6)
    count = np.where(rng.random(N) < 0.35, -500 - rng.integers(0, 9, N), rng.integers(1, 40, N))
    day = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        np.where(np.arange(N) % 4 == 0, 3000, 0) + np.arange(N) % 90, "D"
    )
    r = run(df.assign(수량=count, 검사일=day), KNOWN, today="2026-12-20")
    assert ask(r, "range:수량") and ask(r, "future:검사일")["blocking"]


def test_unknown_word_in_the_answer_column_is_asked(df):
    """정답에 적힌 '모름' 을 한 종류로 배울지, 모르는 값으로 뺄지는 사람이 정한다."""
    text = df.assign(해지=df["해지"].where(np.arange(N) % 9 != 0, "모름"))
    table, info = read_table(text.to_csv(index=False).encode(), "csv")
    q = ask(run(table, KNOWN, info), "code:해지=모름")
    assert q["blocking"]
    r = run(table, {**KNOWN, "code:해지=모름": "missing"}, info)
    assert apply_plan(table, info, r["plan"])["해지"].nunique() == 2


def test_the_same_column_is_not_asked_twice(df):
    """AI 가 의심한 열은 '나중에 적는 열' 한 쪽에서만 묻는다."""
    late = [{"column": "x3", "doubt": "late", "why": "해지가 정해진 뒤 적는다"}]
    r = run(df, KNOWN, ask_when=True, extra_questions=late)
    options = {o["value"]: o["label"] for o in ask(r, "future_cols")["options"]}
    assert ("x3" in options) != (ask(r, "leak:x3") is not None)
    assert "x3" not in options or "의심" in options["x3"]
    r = run(df, {**KNOWN, "leak:x3": "known"}, ask_when=True, extra_questions=late)
    assert "x3" not in {o["value"] for o in ask(r, "future_cols")["options"]}


def test_numbers_that_may_be_dates_are_asked(df):
    """1700000000 은 금액일 수도 2023년 11월일 수도 있다. 이름이 날짜라고 말하면 막지 않는다."""
    df = df.assign(기록=1_700_000_000 + np.arange(N) * 7919)
    assert ask(run(df, KNOWN), "datenumber:기록")["blocking"]
    named = ask(run(df.rename(columns={"기록": "등록일시"}), KNOWN), "datenumber:등록일시")
    assert named is None or not named["blocking"]


# ---------------------------------------------------------------------------
# 파일을 두 가지로 읽을 수 있을 때, 되풀이되는 대상
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("info", "qid"),
    [
        ({"header_guess": "1, 2, 3"}, "first_row"),
        ({"header_maybe": "400, 410"}, "first_row"),
        ({"side_by_side": True}, "side_by_side"),
        ({"long_table": True}, "long_table"),
        ({"merged_numbers": 3}, "merged_numbers"),
    ],
)
def test_two_ways_to_read_a_file_are_asked(df, info, qid):
    assert ask(run(df, KNOWN, info), qid)["blocking"]
    assert run(df, {**KNOWN, qid: "right"}, info)["verdict"]["level"] != "hold"
    r = run(df, {**KNOWN, qid: "wrong"}, info)
    assert r["verdict"]["level"] == "hold" and any("다시 올려" in x for x in r["verdict"]["reasons"])


def test_ids_with_an_unfamiliar_name_are_asked():
    """'손님코드'처럼 낯선 이름이어도 'C0178' 같은 번호가 되풀이되면 묻고, 딸린 속성보다 번호를 묻는다."""
    rng = np.random.default_rng(2)
    who = rng.integers(0, 90, N)
    df = pd.DataFrame({"키우는곳": [f"{w}번지 마을" for w in who], "손님코드": [f"C{w:04d}" for w in who]})
    df["잰값"] = rng.normal(size=N).round(3)
    assert [e["column"] for e in find_entities(df, describe_columns(df, {}, {})[1], None)] == ["손님코드"]
    plain = pd.DataFrame({"색": rng.choice(["빨강", "파랑"], N), "잰값": rng.normal(size=N)})
    assert not find_entities(plain, describe_columns(plain, {}, {})[1], None)
