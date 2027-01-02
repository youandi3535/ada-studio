"""도메인 파악 — 모든 열의 뜻을 빠짐없이, 지어내지 않고 적는지."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import Masker, find_pii_columns
from agents.data_diagnosis import column_meanings
from agents.data_diagnosis.ai_report import meanings_of, unknown_columns
from agents.data_diagnosis.column_meanings import (
    ABOUT_TASK,
    COLUMNS_TASK,
    DOMAIN_FIRST,
    MAX_ITEMS,
    ONLY_BRIEFLY,
    REVISE_TASK,
    SHORT_TASK,
    apply_corrections,
    find_column_meanings,
    fits_values,
    is_complete,
    revise_and_ask_unknown,
    revise_by_person_note,
)
from pipelines.tabular_ml.diagnosis.column_names import group_alike
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from tools.person_notes import PersonNotes

NO_NOTES = PersonNotes()


def _table(n=300, **more):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "grade": rng.choice(["A", "B", "C"], n),
            "x7": rng.normal(size=n).round(2),
            "name": [f"김{'가나다라마바사'[i % 7]}{'수호민지'[i % 4]}" for i in range(n)],
            "churn": rng.integers(0, 2, n),
            **more,
        }
    )


def _report(df):
    pii = find_pii_columns(df)
    return diagnose_table(df, {}, pii=pii), Masker(pii)


def _ai(columns, about=None, broken_after=None):
    """columns: {열: 답}. 답이 없는 열은 빠뜨린다. broken_after: 이만큼 답한 뒤 연결이 끊긴다."""
    asked: list[str] = []

    async def ask(rules, text, limit):
        if broken_after is not None and len(asked) >= broken_after:
            raise ConnectionError("끊김")
        asked.append(text)
        if ABOUT_TASK in text:
            return about or {"domain": "통신", "what": "고객 기록", "row": "고객 한 명", "who": "null"}
        if REVISE_TASK in text:
            return columns
        items = re.findall(r"^(\d+)\) '(.+?)'", text.split("\n[열]\n")[-1], re.M)
        return {i: columns[c] for i, c in items if c in columns}

    ask.texts = asked
    return ask


def _say(meaning, kind="amount", source="name", **more):
    return {"meaning": meaning, "type": kind, "from": source, "unit": None, **more}


async def test_confirmed_only_when_the_name_or_the_note_really_says_so():
    """낱말 하나가 겹친다고 사람이 알려 준 뜻이 되지 않는다. 줄임말은 이름만으로 확인했다고 하지 않는다."""
    report, masker = _report(_table(cp=np.arange(300) % 4))
    notes = PersonNotes("통신사 고객 자료예요. grade는 요금제 등급", "", 1)
    said = {"x7": _say("고객 만족도", source="person"), "grade": _say("요금제 종류", "category", "person"),
            "cp": _say("가슴 통증", "category"), "age": _say("나이")}  # fmt: skip
    known = (await find_column_meanings(_ai(said), report, masker, lambda: notes))["columns"]
    got = {c: (known[c]["state"], known[c]["basis"]) for c in said}
    assert got["grade"] == ("sure", "notes") and got["age"] == ("sure", "name")
    assert got["x7"] == got["cp"] == ("guess", "guess")


async def test_a_name_that_only_passes_by_is_not_an_explanation():
    report, masker = _report(_table(상태=np.arange(300) % 4))
    notes = PersonNotes("", "고객 상태를 알고 싶어요", 1)
    said = {"상태": _say("배송 진행 단계", "category", "person")}
    known = (await find_column_meanings(_ai(said), report, masker, lambda: notes))["columns"]
    assert (known["상태"]["state"], known["상태"]["basis"]) == ("guess", "guess")


async def test_every_column_gets_an_entry_and_missed_ones_are_asked_once_more():
    report, masker = _report(_table())
    ask = _ai({"age": _say("나이", unit="살"), "grade": _say("등급", "category"), "churn": _say(None)})
    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert list(known["columns"]) and set(known["columns"]) == {c["name"] for c in report["columns"]}
    assert is_complete(known, [c["name"] for c in report["columns"]])
    assert len(ask.texts) == 4 and ABOUT_TASK in ask.texts[2]  # 모든 열 · 빠뜨린 열 · 자료 · 아직 모르는 열
    again = ask.texts[1].split("\n[열]\n")[-1]
    assert "'x7'" in again and "'name'" in again and "'age'" not in again and "'churn'" not in again
    assert known["columns"]["age"] | {"meaning": "나이", "unit": "살", "state": "sure"} == known["columns"]["age"]
    assert set(unknown_columns(known)) == {"x7", "name", "churn"}
    assert known["about"]["who"] == "" and meanings_of(known) == {"age": "나이 (살)", "grade": "등급"}


async def test_claims_of_the_ai_are_checked_against_the_data():
    """AI 가 이름이 말해 준다고 해도, 이름에 뜻이 없거나 값과 어긋나면 확인됨이 아니다."""
    report, masker = _report(_table())
    ask = _ai(
        {
            "x7": _say("체온"),
            "grade": _say("구매 금액"),
            "age": _say("나이", source="guess"),
            "churn": _say("해지 여부", "yesno"),
            "name": _say("고객 이름", "name"),
        }
    )
    columns = (await find_column_meanings(ask, report, masker, lambda: NO_NOTES))["columns"]
    assert {c: v["state"] for c, v in columns.items()} == {
        "x7": "guess", "grade": "guess", "age": "guess", "churn": "sure", "name": "sure",
    }  # fmt: skip
    assert "모양이 다릅니다" in columns["grade"]["why"]


async def test_person_is_quoted_only_when_the_note_really_says_so():
    report, masker = _report(_table())
    notes = PersonNotes(about="통신사 고객이고 x7 은 체감 만족도예요", version=3)
    ask = _ai(
        {"x7": _say("체감 만족도", source="person"), "age": _say("보험 나이", source="person"), "grade": _say("등급"),
         "name": _say("이름"), "churn": _say("해지")}
    )  # fmt: skip
    known = await find_column_meanings(ask, report, masker, lambda: notes)
    assert "체감 만족도" in ask.texts[0] and known["notes"] == 3
    assert known["columns"]["x7"]["basis"] == "notes" and known["columns"]["x7"]["state"] == "sure"
    assert known["columns"]["age"]["state"] == "guess"


async def test_columns_that_differ_only_by_number_are_asked_together_but_listed_one_by_one():
    many = {f"pixel{i}": np.arange(300) % 17 + i for i in range(1, 29)}
    report, masker = _report(_table(**many))
    ask = _ai({"pixel1": _say("화소 밝기")})
    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert "28개가 번호만 다름" in ask.texts[0] and "'pixel9'" not in ask.texts[0].split("\n[열]\n")[-1]
    assert [known["columns"][f"pixel{i}"]["meaning"] for i in (1, 28)] == ["화소 밝기 — 1번", "화소 밝기 — 28번"]
    assert known["columns"]["pixel3"]["state"] == "guess"

    def groups(names):
        return [len(g) for g in group_alike(names, {c: {"kind": "number"} for c in names})]

    assert groups(["a1", "a2", "b"]) == [1, 1, 1]
    assert groups([f"Q{i}_{j}" for i in (1, 2) for j in range(5)]) == [10]  # 가운데 번호가 달라도 한 묶음
    assert groups([f"열{i}" for i in range(28)]) == [1] * 28  # 이름이 번호뿐이면 저마다 다른 값일 수 있다
    assert groups([f"V{i}" for i in range(60)]) == [60]


async def test_wide_tables_end_in_a_few_calls_and_say_what_was_left_out():
    words = [f"{a}{b}{c}" for a in "가나다라마바사아" for b in "거너더러머버서어" for c in "고노도로모보소오"][
        : MAX_ITEMS + 20
    ]
    df = pd.DataFrame({w: np.arange(150) % 13 for w in words})
    report, masker = _report(df)

    asked = []

    async def ask(rules, text, limit):
        asked.append(text)
        if ABOUT_TASK in text:
            return {"what": "넓은 표"}
        items = re.findall(r"^(\d+)\) '", text.split("\n[열]\n")[-1], re.M)
        return dict.fromkeys(items, "뜻") if SHORT_TASK in text else {i: _say("뜻") for i in items}

    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert len(asked) <= 20 and set(known["columns"]) == set(words)
    left = [c for c in words if "너무 많아" in known["columns"][c]["why"]]
    assert len(left) == 20
    briefly = {v["why"] for v in known["columns"].values() if v["meaning"] and not v["type"]}
    assert briefly == {ONLY_BRIEFLY}  # 견주어 보지 않은 것을 '값과 다르다'고 말하지 않는다


async def test_personal_values_are_never_shown_to_the_ai():
    df = _table(phone=[f"010-1234-{i:04d}" for i in range(300)])
    report, masker = _report(df)
    ask = _ai({"name": _say("이름", "name", codes={"김가수": "사장"})})
    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    sent = "\n".join(ask.texts)
    assert "김가수" not in sent and "010-1234" not in sent and known["columns"]["name"]["codes"] == {}


async def test_lost_connection_keeps_what_was_learned_and_goes_on_later():
    report, masker = _report(_table(**{f"열{w}": np.arange(300) % 9 for w in "가나다라마바사아자"}))
    names = [c["name"] for c in report["columns"]]
    every = {c: _say("뜻") for c in names}
    seen = []
    half = await find_column_meanings(
        _ai(every, broken_after=1), report, masker, lambda: NO_NOTES, None, lambda k: seen.append(1)
    )
    assert half["error"] and not is_complete(half, names) and len(half["columns"]) == 10 and len(seen) == 1
    ask = _ai(every)
    whole = await find_column_meanings(ask, report, masker, lambda: NO_NOTES, half)
    assert is_complete(whole, names) and len(ask.texts) == 2 and whole["about"]["what"]
    assert "'age'" not in ask.texts[0].split("\n[열]\n")[-1]  # 이미 안 열은 다시 묻지 않는다


async def test_new_note_changes_only_what_it_says():
    report, masker = _report(_table())
    every = {"age": _say("나이"), "grade": _say("등급", "category"), "x7": _say("온도", source="guess"),
             "name": _say("이름", "name"), "churn": _say("해지", "yesno")}  # fmt: skip
    known = await find_column_meanings(_ai(every), report, masker, lambda: NO_NOTES)
    said = {"about": {"what": "헬스장 회원 기록", "row": None},
            "columns": {"x7": {"meaning": "체감 만족도"}, "없는열": {"meaning": "?"}}}  # fmt: skip
    notes = PersonNotes(about="헬스장 회원이고 x7 은 체감 만족도", version=9)
    new = await revise_by_person_note(_ai(said), report, masker, notes, known)
    assert new["about"]["what"] == "헬스장 회원 기록" and new["about"]["row"] == "고객 한 명" and new["notes"] == 9
    assert new["columns"]["x7"]["state"] == "sure" and "없는열" not in new["columns"]
    assert {c: v for c, v in new["columns"].items() if c != "x7"} == {
        c: v for c, v in known["columns"].items() if c != "x7"
    }
    # 조사하며 본 값으로는 사람이 알려 준 뜻을 바꾸지 못한다
    fixed = apply_corrections(new, {"x7": "압력", "grade": "좌석 등급", "없는열": "?", "age": 3.5})
    assert fixed["columns"]["x7"]["meaning"] == "체감 만족도" and fixed["columns"]["grade"]["meaning"] == "좌석 등급"
    assert set(fixed["columns"]) == set(new["columns"]) and apply_corrections(new, ["grade"]) == new


async def test_none_for_both_questions_asks_nothing_again():
    report, masker = _report(_table())

    async def never(*_):
        pytest.fail("물을 것이 없다")

    known = {"about": {}, "columns": {"age": {"meaning": "나이"}}, "notes": 0}
    assert (await revise_by_person_note(never, report, masker, PersonNotes(version=5), known))["notes"] == 5


async def test_odd_answers_do_not_break_it():
    report, masker = _report(_table())
    ask = _ai({"age": 3, "grade": {"meaning": ["x"]}, "x7": "온도", "churn": {"meaning": "모름"}, "name": None},
              about={"what": ["목록"], "row": 7})  # fmt: skip
    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert is_complete(known, [c["name"] for c in report["columns"]]) and known["about"]["what"] == ""
    assert known["columns"]["x7"]["meaning"] == "온도"
    assert known["columns"]["churn"]["state"] == "unknown"


@pytest.mark.parametrize(
    ("kind", "fact", "ok"),
    [
        ("count", {"kind": "number", "n_unique": 9, "stats": {"min": -1}}, False),
        ("amount", {"kind": "category", "n_unique": 9}, False),
        ("yesno", {"kind": "number", "n_unique": 2}, True),
        ("yesno", {"kind": "number", "n_unique": 40}, False),
        ("date", {"kind": "category", "n_unique": 300}, False),
        ("text", {"kind": "text", "n_unique": 300}, True),
        ("뭐지", {"kind": "number", "n_unique": 300}, False),
    ],
)
def test_type_the_ai_claims_must_fit_the_values(kind, fact, ok):
    assert fits_values(kind, fact) is ok


async def test_what_the_table_is_comes_from_what_the_columns_mean():
    """열의 뜻을 먼저 알고 나서 무슨 자료인지 묻는다. 알고 난 뒤에 모르는 열을 한 번 더 묻는다."""
    report, masker = _report(_table())
    every = {"age": _say("나이"), "grade": _say("등급", "category"), "name": _say("이름", "name"),
             "churn": _say("해지 여부", "yesno"), "x7": _say(None)}  # fmt: skip
    ask = _ai(every)
    await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    about = next(x for x in ask.texts if ABOUT_TASK in x)
    assert "churn = 해지 여부" in about and "무슨 자료: 고객 기록" in ask.texts[-1]
    assert re.findall(r"^\d+\) '(.+?)'", ask.texts[-1].split("\n[열]\n")[-1], re.M) == ["x7"]


async def test_an_answer_that_was_cut_is_asked_again_in_halves():
    report, masker = _report(_table())
    every, sizes = _ai({c["name"]: _say("뜻") for c in report["columns"]}), []

    async def ask(rules, text, limit):
        n = len(re.findall(r"^\d+\) '", text.split("\n[열]\n")[-1], re.M)) if ABOUT_TASK not in text else 0
        sizes.append(n)
        return {} if n > 3 else await every(rules, text, limit)

    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert sizes == [5, 2, 3, 0] and not unknown_columns(known)


async def test_a_piece_of_a_cut_answer_is_not_taken_for_the_whole():
    """잘린 답에서 안쪽 조각 하나만 읽혔으면 답이 없는 것과 같다."""
    report, masker = _report(_table())
    every, pieces = _ai({c["name"]: _say("뜻") for c in report["columns"]}), []

    async def ask(rules, text, limit):
        n = len(re.findall(r"^\d+\) '", text.split("\n[열]\n")[-1], re.M)) if ABOUT_TASK not in text else 0
        pieces.append(n)
        return _say("나이") if n > 3 else await every(rules, text, limit)

    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert pieces == [5, 2, 3, 0] and not unknown_columns(known)


async def test_the_field_the_short_names_belong_to_helps_the_rest():
    """줄임말들이 함께 쓰이는 곳을 알아내면 무슨 자료인지 정할 때 알려 준다. 열 이름으로 답해도 읽는다."""
    report, masker = _report(_table())
    asked = []

    async def ask(rules, text, limit):
        asked.append(text)
        if ABOUT_TASK in text:
            return {"domain": "환경", "what": "산불 기록", "row": "한 번"}
        return {"set": "산불 위험 지수", **{c["name"]: _say("뜻") for c in report["columns"]}}

    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert len(asked) == 2 and "산불 위험 지수" in asked[1] and not unknown_columns(known)


async def test_names_with_short_forms_and_copied_names_are_not_called_confirmed():
    report, masker = _report(_table(**{"F.Undergrad": np.arange(300), "Grad.Rate": np.arange(300) % 99}))
    said = {"F.Undergrad": _say("학부생 수", "count"), "Grad.Rate": _say("Grad Rate", "rate")}
    known = (await find_column_meanings(_ai(said), report, masker, lambda: NO_NOTES))["columns"]
    assert {known[c]["state"] for c in said} == {"guess"}


async def test_units_that_do_not_fit_the_values_are_left_out():
    report, masker = _report(_table(death_rate=np.arange(300) + 400.0, years=np.arange(300) - 20))
    said = {
        "death_rate": _say("사망률", "rate", unit="%"),
        "years": _say("나이", unit="세"),
        "age": _say("나이", unit="세"),
    }
    known = (await find_column_meanings(_ai(said), report, masker, lambda: NO_NOTES))["columns"]
    assert [known[c]["unit"] for c in said] == ["", "", "세"]


async def test_looking_at_the_values_can_mend_what_the_table_is():
    report, masker = _report(_table())
    known = await find_column_meanings(_ai({}), report, masker, lambda: NO_NOTES)
    mended = apply_corrections(known, None, {"what": "환자 검사 기록", "row": ""})
    assert mended["about"]["what"] == "환자 검사 기록" and mended["about"]["row"] == "고객 한 명"
    assert apply_corrections(known, None, {"what": "환자 검사 기록"}, told=True)["about"] == known["about"]


async def test_a_meaning_that_only_names_the_kind_of_value_is_no_meaning():
    report, masker = _report(_table(X=np.arange(300) % 9))
    said = {"X": _say("분류 또는 등급을 나타내는 지표"), "grade": _say("등급", "category")}
    known = (await find_column_meanings(_ai(said), report, masker, lambda: NO_NOTES))["columns"]
    assert known["X"]["state"] == "unknown" and known["grade"]["meaning"] == "등급"


async def test_one_readable_column_is_not_enough_to_say_what_the_data_is():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 4)).round(2), columns=["V1", "V2", "V3", "V4"])
    report, masker = _report(df.assign(Class=rng.integers(1, 3, 300)))
    ask = _ai({"Class": _say("종류", "category"), "V1": _say("혈압")})
    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert not known["about"] and known["columns"]["V1"]["state"] == "unknown" and not known.get("error")
    told = await find_column_meanings(ask, report, masker, lambda: PersonNotes("헌혈 기록이에요", "", 1))
    assert told["about"] and told["columns"]["V1"]["meaning"] == "혈압"


async def test_number_of_the_first_column_is_not_given_to_the_whole_family():
    more = {f"TMP_{i:02d}_AVG": np.arange(300) * 0.1 + i for i in range(1, 9)}
    report, masker = _report(_table(**more))
    ask = _ai(
        {c["name"]: _say("1번 센서의 평균 온도") for c in report["columns"]}
        | {"TMP_##_AVG": _say("1번 센서의 평균 온도")}
    )
    known = (await find_column_meanings(ask, report, masker, lambda: NO_NOTES))["columns"]
    assert known["TMP_03_AVG"]["meaning"].startswith("센서의 평균 온도") and "03" in known["TMP_03_AVG"]["meaning"]


async def test_a_yes_or_no_column_is_never_called_a_length():
    """0과 1뿐인 'ht' 를 키라고 하면 버리고, 무슨 자료인지 안 뒤에 한 번 더 묻는다."""
    df = _table()
    df["ht"] = (df["x7"] > 0).astype(int)
    report, masker = _report(df)
    first = {c: _say(c + " 뜻") for c in df} | {"ht": _say("키", source="guess", unit="m")}
    ask = _ai(first)
    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert known["columns"]["ht"]["state"] == "unknown" and not known["columns"]["ht"]["meaning"]
    assert "ht" in ask.texts[-1].split("\n[열]\n")[-1]
    assert "0과 1뿐" in ask.texts[-1]
    ask = _ai(first | {"ht": _say("고혈압 여부", "yesno", "guess")})
    known = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert known["columns"]["ht"]["meaning"] == "고혈압 여부"


async def test_korean_short_forms_and_vague_single_words_are_not_called_confirmed():
    """'확인됨'은 AI 가 '이름이 말해 준다'고 한 말이 아니라 이름의 모양으로 가린다.

    한글 이름은 뜻에 그 이름이 그대로 있어야 하고(연체일수 → 연체 일수), 줄임말을 풀어 쓴 뜻은 짐작이다.
    무엇의 값인지 말하지 않는 낱말 하나(status · 결과)도 짐작이다.
    """
    n = np.arange(300)
    report, masker = _report(_table(수신평잔=n * 1.5, 연체일수=n % 30, 당월이탈=n % 2, status=n % 3, trestbps=n % 90))
    said = {"수신평잔": _say("평균 수신 잔액"), "연체일수": _say("연체 일수", "count"),
            "당월이탈": _say("이번 달 이탈 여부", "yesno"), "status": _say("계정 상태", "category"),
            "trestbps": _say("안정 시 혈압")}  # fmt: skip
    known = (await find_column_meanings(_ai(said), report, masker, lambda: NO_NOTES))["columns"]
    assert {c: known[c]["state"] for c in said} == {
        "수신평잔": "guess", "연체일수": "sure", "당월이탈": "guess", "status": "guess", "trestbps": "guess"
    }  # fmt: skip


async def test_a_late_note_fills_the_columns_that_had_no_clue():
    """실마리가 없어 묻지 않은 열도, 무슨 자료인지 적어 주면 그 글과 함께 다시 묻는다. 아는 열은 다시 묻지 않는다."""
    report, masker = _report(_table())
    said = {
        "age": _say("나이"),
        "grade": _say("등급", "category"),
        "churn": _say("해지", "yesno"),
        "name": _say("이름", "name"),
    }
    known = await find_column_meanings(_ai(said), report, masker, lambda: NO_NOTES)
    assert known["columns"]["x7"]["state"] == "unknown"
    notes = PersonNotes(about="헬스장 회원 기록", version=9)
    ai = _ai({**said, "x7": _say("체감 만족도", source="values")})
    new = await revise_and_ask_unknown(ai, report, masker, lambda: notes, known)
    assert new["columns"]["x7"]["meaning"] == "체감 만족도" and new["notes"] == 9
    assert all("x7" in t for t in ai.texts if "[열]" in t)  # 뜻을 아는 열은 다시 묻지 않는다
    assert {c: new["columns"][c] for c in said} == {c: known["columns"][c] for c in said}


def _short_names(n=300):
    """lfp · k5 처럼 줄임말뿐인 표 — 이름만으로는 무슨 자료인지 알 수 없다."""
    rng = np.random.default_rng(4)
    return pd.DataFrame({"lfp": rng.integers(0, 2, n), "k5": rng.integers(0, 3, n), "k618": rng.integers(0, 5, n),
                         "age": rng.integers(30, 60, n), "wc": rng.integers(0, 2, n), "lwg": rng.normal(1, 0.5, n),
                         "inc": rng.normal(20, 9, n)})  # fmt: skip


async def test_a_field_guessed_from_short_names_is_offered_to_the_person():
    """줄임말뿐인 표는 무슨 자료인지부터 짐작해 그 분야의 말로 열을 읽고, 짐작한 자료들을 사람에게 보기로 보인다."""
    report, masker = _report(_short_names())
    about = {"domain": "의료", "what": "유전자 임상 자료", "row": "환자", "who": None, "other": "기혼 여성 노동 조사"}
    said = {c: _say(f"{c} 값", source="guess") for c in _short_names().columns}
    ai = _ai(said, about)
    out = await find_column_meanings(ai, report, masker, lambda: NO_NOTES)
    assert ABOUT_TASK in ai.texts[0], "열을 읽기 전에 무슨 자료인지부터 짐작한다"
    assert DOMAIN_FIRST.format("유전자 임상 자료") in ai.texts[1]
    assert out["guessed"] == ["유전자 임상 자료", "기혼 여성 노동 조사"]

    report, masker = _report(_table())  # 이름이 무슨 자료인지 말해 주면 묻지 않는다
    ai = _ai({c: _say(c) for c in _table().columns})
    out = await find_column_meanings(ai, report, masker, lambda: NO_NOTES)
    assert ABOUT_TASK not in ai.texts[0] and out["guessed"] == []
    notes = PersonNotes("기혼 여성 노동 조사예요", "", 1)  # 사람이 적어 주었으면 짐작이 아니다
    out = await find_column_meanings(_ai(said, about), *_report(_short_names()), lambda: notes)
    assert out["guessed"] == []


def test_the_guessed_fields_are_choices_and_the_answer_is_kept():
    df = _short_names()
    report = diagnose_table(df, {}, unclear=["유전자 임상 자료", "기혼 여성 노동 조사"])
    q = next(q for q in report["questions"] if q["id"] == "about_data")
    assert q["blocking"] and q["answer"] is None and "분명하지 않은" in q["why"]
    assert [o["value"] for o in q["options"]] == ["유전자 임상 자료", "기혼 여성 노동 조사"]
    told = diagnose_table(df, {}, unclear=["유전자 임상 자료"], answers={"about_data": "기혼 여성 노동 조사"})
    q = next(q for q in told["questions"] if q["id"] == "about_data")
    assert q["answer"] == "기혼 여성 노동 조사"  # 답은 남고 다시 묻지 않는다


def test_answers_written_in_order_are_read_the_same_as_named_ones():
    named = {"col": "TL_KL", "full": "Traglastklasse", "meaning": "버틸 수 있는 무게 등급", "unit": None,
             "type": "category", "from": "values", "codes": {"1": "가벼움"}}  # fmt: skip
    parts = list(named.values())
    got = column_meanings._named_parts({"set": "다리", "1": parts, "2": parts[:6], "3": named})
    assert got["set"] == "다리" and got["1"] == got["3"] == named
    assert got["2"] == {k: v for k, v in named.items() if k != "codes"}


async def test_an_answer_cut_short_is_asked_again_in_halves():
    asked = []

    async def ask(rules, text, limit):
        if COLUMNS_TASK not in text:
            return {"what": "진료 기록"}
        names = [c for c in ("키", "몸무게") if re.search(rf"^\d+\W+{c}\b", text, re.MULTILINE)]
        asked.append(names)
        # 두 열을 한꺼번에 물으면 답이 잘려, 안쪽의 값 뜻만 남는다
        if len(names) == 2:
            return {"1": "남", "2": "여"}
        return {"1": [names[0], None, f"{names[0]} 값", None, "amount", "name"]}

    df = pd.DataFrame({"키": np.arange(300) % 50 + 150.5, "몸무게": np.arange(300) % 40 + 50.5})
    report, masker = _report(df)
    out = await find_column_meanings(ask, report, masker, lambda: NO_NOTES)
    assert {c: k["meaning"] for c, k in out["columns"].items()} == {"키": "키 값", "몸무게": "몸무게 값"}, asked
