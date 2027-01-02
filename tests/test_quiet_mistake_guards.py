"""틀린 채 조용히 넘어가지 않기 — 이름·번호 열, 짐작한 뜻, 이름에 적힌 때, AI 혼자 열을 빼는 일."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker
from agents.data_diagnosis.ai_report import id_like_columns
from agents.data_diagnosis.column_meanings import _is_short_english_word, _is_told_by_person
from agents.data_diagnosis.own_decisions import decide_questions
from agents.data_diagnosis.topic_choice import find_named_columns, make_choice_topics, read_picked_topic, read_topic
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.meaning_questions import _is_maybe_names
from tools.person_notes import PersonNotes


def _ai(answer):
    """질문마다 answer 라는 말이 든 보기를 고르는 가짜 AI."""

    async def ask(rules, text, limit):
        out = {}
        for n, part in enumerate(text.split("[질문 ")[1:], 1):
            line = next(x for x in part.splitlines() if ") " in x[:6] and answer in x)
            out[f"질문 {n}"] = {"why": "x", "answer": line.strip().split(")")[0]}
        return out

    return ask


def _question(report, qid):
    return next(q for q in report["questions"] if q["id"] == qid)


# 이름·번호 열 ---------------------------------------------------------------------------------------------------


def test_a_column_named_as_a_persons_name_is_a_name_even_in_small_letters():
    names = ["james", "mary", "robert", "linda", "michael", "susan"]
    assert _is_maybe_names("first_name", names, by_person=False)
    assert not _is_maybe_names("clinic_name", ["north", "south", "east", "west"], by_person=False)


def test_the_ai_marks_numbers_and_names_by_their_kind_or_meaning():
    known = {
        "district": {"meaning": "학군 번호", "type": "code"},
        "school": {"meaning": "학교", "type": "name"},
        "score": {"meaning": "시험 점수", "type": "amount"},
    }
    assert id_like_columns({"columns": known}) == ["district", "school"]


def _schools(n=400):
    """학군 번호와 학교 이름 — 값의 모양만으로는 번호로 보이지 않는다(차례로 늘지 않고, 이름에 숫자가 섞였다)."""
    rng = np.random.default_rng(2)
    towns = rng.choice(["Oak", "Pine", "Lake", "Hill", "River", "Park"], n)
    numbers = rng.choice(np.arange(1, 5000), n, replace=False)
    return pd.DataFrame(
        {
            "district": rng.choice(np.arange(10000, 99999), n, replace=False),
            "school": [f"{t} {k}" for t, k in zip(towns, numbers, strict=True)],
            "size": rng.integers(100, 900, n),
            "score": rng.normal(60, 10, n).round(1),
        }
    )


def test_a_number_the_ai_calls_an_id_is_left_out_unless_a_person_keeps_it():
    df = _schools()
    assert not diagnose_table(df, {}, target="score")["plan"]["exclude"]  # AI 가 짚지 않으면 계산만으로는 모른다
    out = diagnose_table(df, {}, target="score", id_like=["district", "school", "size"])
    assert {"district", "school"} <= set(out["plan"]["exclude"]) and "size" not in out["plan"]["exclude"]
    q = _question(out, "id_like:school")
    assert not q["blocking"] and q["default"] == "exclude"
    kept = diagnose_table(df, {}, target="score", id_like=["school"], answers={"id_like:school": "keep"})
    assert "school" not in kept["plan"]["exclude"]


# 짐작한 뜻 ------------------------------------------------------------------------------------------------------


def test_one_shared_word_does_not_mean_a_person_told_the_meaning():
    notes = PersonNotes(about="직원 참여율을 알고 싶어요. 회사마다 전체 직원 수가 다릅니다.")
    assert not _is_told_by_person("totelg", "자격 직원", notes, clear=True)  # '직원' 하나만 겹친다
    assert _is_told_by_person("totemp", "전체 직원 수", notes, clear=True)  # 낱말 둘이 한 문장 안에 있다
    scattered = PersonNotes(about="매출이 늘었습니다. 금액은 원 단위입니다.")
    assert not _is_told_by_person("amt", "매출 금액", scattered, clear=True)  # 다른 문장에 흩어져 있다


def test_a_short_english_word_is_only_a_guess():
    assert _is_short_english_word("prio") and _is_short_english_word("educ") and _is_short_english_word("fee")
    assert (
        not _is_short_english_word("age")
        and not _is_short_english_word("total_sales")
        and not _is_short_english_word("직원수")
    )


# 대부분 한 번만 나오는 대상 -------------------------------------------------------------------------------------


def _visits(n=600, twice=200):
    """사람 번호의 절반은 한 번만, 나머지 절반은 두 번 나온다."""
    rng = np.random.default_rng(5)
    once = n - 2 * twice
    ids = [f"S{i:04d}" for i in range(once + twice)] + [f"S{i:04d}" for i in range(once, once + twice)]
    rng.shuffle(ids)
    return pd.DataFrame(
        {
            "subject_id": ids,
            "dose": rng.normal(size=n),
            "visit_day": rng.integers(1, 30, n),
            "result": rng.integers(0, 2, n),
        }
    )


def test_an_entity_seen_mostly_once_is_not_taken_as_already_known_on_the_ai_word():
    df = _visits()
    assert "entity:subject_id" in [q["id"] for q in diagnose_table(df, {}, target="result")["questions"]]
    said = {"entity:subject_id": {"value": "same", "why": "이미 아는 사람"}}
    by_ai = diagnose_table(df, {}, target="result", decided=said)  # AI 의 답은 모순 — 처음 보는 대상으로 고쳐 본다
    assert by_ai["plan"]["group_purpose"] == "new" and "subject_id" in by_ai["plan"]["exclude"]
    assert any(f["code"] == "entity_once" for f in by_ai["findings"]) and by_ai["verdict"]["level"] != "hold"
    by_person = diagnose_table(
        df, {}, target="result", answers={"entity:subject_id": "same"}
    )  # 사람이 고른 것은 따른다
    assert by_person["plan"]["group_purpose"] == "same" and "subject_id" not in by_person["plan"]["exclude"]
    assert any(f["code"] == "entity_once" and f["level"] == "caution" for f in by_person["findings"])


# 이름에 적힌 때 -------------------------------------------------------------------------------------------------


def _store(n=500):
    rng = np.random.default_rng(7)
    sales = rng.normal(100, 20, n)
    nxt = sales * 0.3 + rng.normal(0, 3, n)
    return pd.DataFrame(
        {
            "업종": rng.choice(["음식", "소매", "서비스"], n),
            "카드매출_202412": sales.round(1),
            "익년매출": (nxt * 3 + rng.normal(0, 5, n)).round(1),
            "익년영업이익": nxt.round(2),
        }
    )


def test_a_column_of_the_same_future_time_as_the_target_is_always_asked():
    out = diagnose_table(_store(), {}, target="익년영업이익", ask_when=True)
    q = _question(out, "leak:익년매출")
    assert q["blocking"] and "익년매출" in out["target"]["firm"]
    assert out["target"]["periods"]["카드매출_202412"] == "before"


async def test_the_ai_cannot_let_go_of_a_same_time_column_but_may_drop_it():
    report = diagnose_table(_store(), {}, target="익년영업이익", ask_when=True)
    q = _question(report, "leak:익년매출")
    kept = await decide_questions(_ai("미리"), report, [q], Masker({}), "")
    dropped = await decide_questions(_ai("나중에"), report, [q], Masker({}), "")
    assert kept["leak:익년매출"]["value"] is None and dropped["leak:익년매출"]["value"] == "later"


async def test_the_ai_alone_does_not_drop_a_column_whose_name_says_it_comes_first():
    report = diagnose_table(_store(), {}, target="익년영업이익", ask_when=True)
    report["plan"]["meanings"] = {"카드매출_202412": "2024년 12월 카드 매출", "익년매출": "다음 해 매출"}
    q = _question(report, "future_cols")
    assert "카드매출_202412" in [o["value"] for o in q["options"]]  # 계산이 정답을 많이 맞힌다고 본 열이다

    async def ask(rules, text, limit):
        return {str(i): {"fixed": "해가 끝난 뒤", "when": "after"} for i in range(1, 9)}

    out = await decide_questions(ask, report, [q], Masker({}), "")
    assert "leak:카드매출_202412" not in out and out["future_cols"]["value"] is None
    assert "카드매출_202412" in out["future_cols"]["seen"]


# AI 혼자 열을 빼는 일 -------------------------------------------------------------------------------------------


async def test_a_column_the_ai_flagged_is_not_dropped_on_its_word_alone():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"avrain": rng.normal(size=300), "temp": rng.normal(size=300), "yield": rng.normal(size=300)})
    flagged = [{"column": "avrain", "doubt": "wrong", "why": "값이 이상하다"}]
    report = diagnose_table(df, {}, target="yield", extra_questions=flagged)
    q = _question(report, "agent:avrain")
    out = await decide_questions(_ai("빼고"), report, [q], Masker({}), "")
    assert out["agent:avrain"]["value"] is None and "사람" in out["agent:avrain"]["why"]
    kept = await decide_questions(_ai("그대로"), report, [q], Masker({}), "")
    assert kept["agent:avrain"]["value"] == "keep"


async def test_columns_that_give_the_answer_away_but_have_no_readable_name_go_to_a_person():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 600)
    df = pd.DataFrame({f"emp{i}": y + rng.normal(0, 0.3, 600) for i in range(1, 6)})
    df["age"], df["arrested"] = rng.integers(18, 60, 600), y
    report = diagnose_table(df, {}, target="arrested", ask_when=True)
    q = next((q for q in report["questions"] if q["id"] == "future_cols"), None)
    assert q is not None
    asked = []

    async def ask(rules, text, limit):
        asked.append(text)
        return {str(i): {"fixed": "처음부터", "when": "before"} for i in range(1, 9)}

    out = await decide_questions(ask, report, [q], Masker({}), "")
    assert out["future_cols"]["value"] is None and set(out["future_cols"]["seen"]) & {"emp1", "emp2"}


# 직접 적은 주제 -------------------------------------------------------------------------------------------------


def test_column_names_written_in_a_topic_are_found_with_their_particles():
    options = ["totpart", "prate", "매출", "매출액"]
    assert find_named_columns("prate 값을 미리 알아내기", options) == ["prate"]
    assert find_named_columns("totpart로 prate 맞히기", options) == ["totpart", "prate"]
    assert find_named_columns("매출액을 예측", options) == ["매출액"] and find_named_columns(
        "매출이 얼마일지", options
    ) == ["매출"]
    assert find_named_columns("매출이익을 예측", options) == [] and find_named_columns("rate 보기", options) == []


async def test_a_topic_whose_written_column_and_ai_reading_differ_is_asked_again(monkeypatch):
    """주제가 적은 열이 맞힐 값인지 조건인지는 코드가 모른다 — AI 와 어긋나면 혼자 정하지 않고 다시 묻는다."""
    import agents.data_diagnosis.topic_choice as topic

    monkeypatch.setattr(topic, "describe_table", lambda report, masker, asked: "[표]")
    monkeypatch.setattr(topic, "write_column_list", lambda options, report: ", ".join(options))
    report = {"plan": {"target": "totpart"}, "target_options": ["totpart", "prate", "age", "churn"]}

    def says(column):
        async def ask(rules, text, limit):
            return {"target": column, "why": "x"}

        return ask

    async def read(title, column):
        return await read_topic(says(column), report, Masker({}), PersonNotes(), title)

    torn = await read("prate 값을 미리 알아내기", "totpart")
    assert torn["target"] is None and "prate" in torn["why"] and "totpart" in torn["why"]
    assert torn["choices"] == ["prate", "totpart"]  # 글을 다시 적게 하지 않고 두 열을 보기로 낸다
    assert (await read("prate 값을 미리 알아내기", "prate"))["target"] == "prate"
    assert (await read("age별 이탈 여부 예측", "churn"))["target"] is None  # 조건 열을 맞힐 값으로 정하지도 않는다
    assert (await read("이탈할 고객 미리 알기", "churn"))["target"] == "churn"  # 열 이름이 없으면 AI 를 따른다


def test_the_two_columns_become_topics_to_pick_and_a_pick_settles_the_target():
    offered = [{"title": "참여율 미리 알기", "target": "totpart", "why": "", "by": "ai"},
               {"title": "나이별 비교", "target": "age", "why": "", "by": "ai"},
               {"title": "이탈 요인", "target": "churn", "why": "", "by": "ai"}]  # fmt: skip
    topics = make_choice_topics("prate 값을 미리 알아내기", ["prate", "totpart"], offered)
    assert [t["target"] for t in topics] == ["prate", "totpart", "age"]
    assert topics[0]["title"] == topics[1]["title"] == "prate 값을 미리 알아내기"
    picked = read_picked_topic({"topic": {"pick": 1}}, {"topics": topics})  # 번호로 고르면 맞힐 열이 정해져 돌아온다
    assert picked["target"] == "prate" and picked["by"] == "person"
