"""도메인 파악 — 모든 열의 뜻을 빠짐없이, 지어내지 않고 적는지."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import Masker, find_pii_columns
from agents.data_diagnosis.ai_report import meanings_of, unknown_columns
from agents.data_diagnosis.column_meanings import (
    ABOUT_TASK,
    MAX_ITEMS,
    ONLY_BRIEFLY,
    REVISE_TASK,
    SHORT_TASK,
    correct,
    fits_values,
    group_alike,
    is_complete,
    revise,
    understand,
)
from agents.data_diagnosis.time_plan import MEANINGS_BRIEFLY, MEANINGS_STOP, OUT_OF_TIME
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose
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
    return diagnose(df, {}, pii=pii), Masker(pii)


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
    known = (await understand(_ai(said), report, masker, lambda: notes))["columns"]
    got = {c: (known[c]["state"], known[c]["basis"]) for c in said}
    assert got["grade"] == ("sure", "notes") and got["age"] == ("sure", "name")
    assert got["x7"] == got["cp"] == ("guess", "guess")


async def test_a_name_that_only_passes_by_is_not_an_explanation():
    report, masker = _report(_table(상태=np.arange(300) % 4))
    notes = PersonNotes("", "고객 상태를 알고 싶어요", 1)
    said = {"상태": _say("배송 진행 단계", "category", "person")}
    known = (await understand(_ai(said), report, masker, lambda: notes))["columns"]
    assert (known["상태"]["state"], known["상태"]["basis"]) == ("guess", "guess")


async def test_every_column_gets_an_entry_and_missed_ones_are_asked_once_more():
    report, masker = _report(_table())
    ask = _ai({"age": _say("나이", unit="살"), "grade": _say("등급", "category"), "churn": _say(None)})
    known = await understand(ask, report, masker, lambda: NO_NOTES)
    assert list(known["columns"]) and set(known["columns"]) == {c["name"] for c in report["columns"]}
    assert is_complete(known, [c["name"] for c in report["columns"]])
    assert len(ask.texts) == 3  # 자료 · 모든 열 · 빠뜨린 열
    again = ask.texts[-1].split("\n[열]\n")[-1]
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
    columns = (await understand(ask, report, masker, lambda: NO_NOTES))["columns"]
    assert {c: v["state"] for c, v in columns.items()} == {
        "x7": "guess", "grade": "guess", "age": "guess", "churn": "sure", "name": "sure",
    }  # fmt: skip
    assert "모양이 조금 다릅니다" in columns["grade"]["why"]


async def test_person_is_quoted_only_when_the_note_really_says_so():
    report, masker = _report(_table())
    notes = PersonNotes(about="통신사 고객이고 x7 은 체감 만족도예요", version=3)
    ask = _ai(
        {"x7": _say("체감 만족도", source="person"), "age": _say("보험 나이", source="person"), "grade": _say("등급"),
         "name": _say("이름"), "churn": _say("해지")}
    )  # fmt: skip
    known = await understand(ask, report, masker, lambda: notes)
    assert "체감 만족도" in ask.texts[0] and known["notes"] == 3
    assert known["columns"]["x7"]["basis"] == "notes" and known["columns"]["x7"]["state"] == "sure"
    assert known["columns"]["age"]["state"] == "guess"


async def test_columns_that_differ_only_by_number_are_asked_together_but_listed_one_by_one():
    many = {f"px{i}": np.arange(300) % 17 + i for i in range(1, 29)}
    report, masker = _report(_table(**many))
    ask = _ai({"px1": _say("화소 밝기")})
    known = await understand(ask, report, masker, lambda: NO_NOTES)
    assert "28개가 번호만 다름" in ask.texts[1] and "'px9'" not in ask.texts[1].split("\n[열]\n")[-1]
    assert [known["columns"][f"px{i}"]["meaning"] for i in (1, 28)] == ["화소 밝기 — 1번", "화소 밝기 — 28번"]
    assert known["columns"]["px3"]["state"] == "guess"
    few = group_alike(["a1", "a2", "b"], {c: {"kind": "number"} for c in ("a1", "a2", "b")})
    assert few == [["a1"], ["a2"], ["b"]]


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

    known = await understand(ask, report, masker, lambda: NO_NOTES)
    assert len(asked) <= 20 and set(known["columns"]) == set(words)
    left = [c for c in words if "너무 많아" in known["columns"][c]["why"]]
    assert len(left) == 20
    briefly = {v["why"] for v in known["columns"].values() if v["meaning"] and not v["type"]}
    assert briefly == {ONLY_BRIEFLY}  # 견주어 보지 않은 것을 '값과 다르다'고 말하지 않는다


async def test_personal_values_are_never_shown_to_the_ai():
    df = _table(phone=[f"010-1234-{i:04d}" for i in range(300)])
    report, masker = _report(df)
    ask = _ai({"name": _say("이름", "name", codes={"김가수": "사장"})})
    known = await understand(ask, report, masker, lambda: NO_NOTES)
    sent = "\n".join(ask.texts)
    assert "김가수" not in sent and "010-1234" not in sent and known["columns"]["name"]["codes"] == {}


async def test_lost_connection_keeps_what_was_learned_and_goes_on_later():
    report, masker = _report(_table(**{f"열{w}": np.arange(300) % 9 for w in "가나다라마바사아자"}))
    names = [c["name"] for c in report["columns"]]
    every = {c: _say("뜻") for c in names}
    seen = []
    half = await understand(
        _ai(every, broken_after=2), report, masker, lambda: NO_NOTES, None, lambda k: seen.append(1)
    )
    assert half["error"] and not is_complete(half, names) and len(half["columns"]) == 10 and len(seen) == 2
    ask = _ai(every)
    whole = await understand(ask, report, masker, lambda: NO_NOTES, half)
    assert is_complete(whole, names) and len(ask.texts) == 1
    assert "'age'" not in ask.texts[0].split("\n[열]\n")[-1]  # 이미 안 열은 다시 묻지 않는다


async def test_new_note_changes_only_what_it_says():
    report, masker = _report(_table())
    every = {"age": _say("나이"), "grade": _say("등급", "category"), "x7": _say("온도", source="guess"),
             "name": _say("이름", "name"), "churn": _say("해지", "yesno")}  # fmt: skip
    known = await understand(_ai(every), report, masker, lambda: NO_NOTES)
    said = {"about": {"what": "헬스장 회원 기록", "row": None},
            "columns": {"x7": {"meaning": "체감 만족도"}, "없는열": {"meaning": "?"}}}  # fmt: skip
    notes = PersonNotes(about="헬스장 회원이고 x7 은 체감 만족도", version=9)
    new = await revise(_ai(said), report, masker, notes, known)
    assert new["about"]["what"] == "헬스장 회원 기록" and new["about"]["row"] == "고객 한 명" and new["notes"] == 9
    assert new["columns"]["x7"]["state"] == "sure" and "없는열" not in new["columns"]
    assert {c: v for c, v in new["columns"].items() if c != "x7"} == {
        c: v for c, v in known["columns"].items() if c != "x7"
    }
    # 조사하며 본 값으로는 사람이 알려 준 뜻을 바꾸지 못한다
    fixed = correct(new, {"x7": "압력", "grade": "좌석 등급", "없는열": "?", "age": 3.5})
    assert fixed["columns"]["x7"]["meaning"] == "체감 만족도" and fixed["columns"]["grade"]["meaning"] == "좌석 등급"
    assert set(fixed["columns"]) == set(new["columns"]) and correct(new, ["grade"]) == new


async def test_none_for_both_questions_asks_nothing_again():
    report, masker = _report(_table())

    async def never(*_):
        pytest.fail("물을 것이 없다")

    known = {"about": {}, "columns": {"age": {"meaning": "나이"}}, "notes": 0}
    assert (await revise(never, report, masker, PersonNotes(version=5), known))["notes"] == 5


async def test_odd_answers_do_not_break_it():
    report, masker = _report(_table())
    ask = _ai({"age": 3, "grade": {"meaning": ["x"]}, "x7": "온도", "churn": {"meaning": "모름"}, "name": None},
              about={"what": ["목록"], "row": 7})  # fmt: skip
    known = await understand(ask, report, masker, lambda: NO_NOTES)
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


class _Spent:
    """물을 때마다 each 초씩 흐르는 시계."""

    def __init__(self, asked, each):
        self.asked, self.each = asked, each

    def past(self, seconds):
        return len(self.asked) * self.each >= seconds


async def test_meanings_end_in_time_and_say_what_was_not_looked_at():
    ends = ("cost", "size", "rate", "type", "mood")
    words = [a + b for a in ("sea", "sun", "ice", "oak", "fog", "dew", "hay") for b in ends]
    rng = np.random.default_rng(1)
    report, masker = _report(pd.DataFrame({w: rng.normal(size=200) for w in words}))
    ask = _ai({w: _say("뜻") for w in words})
    got = await understand(ask, report, masker, lambda: NO_NOTES, clock=_Spent(ask.texts, MEANINGS_BRIEFLY / 2))
    assert SHORT_TASK in ask.texts[-1] and len(ask.texts) == 3  # 무슨 자료 → 자세히 → 남은 것은 한꺼번에 짧게
    ask = _ai({w: _say("뜻") for w in words})
    got = await understand(ask, report, masker, lambda: NO_NOTES, clock=_Spent(ask.texts, MEANINGS_STOP / 2))
    late = [c for c, v in got["columns"].items() if v["why"] == OUT_OF_TIME]
    assert is_complete(got, words) and late and all(got["columns"][c]["state"] == "unknown" for c in late)
