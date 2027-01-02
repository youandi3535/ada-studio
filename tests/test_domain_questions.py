"""1단계가 자료의 뜻을 알아보고 묻는 법 — 분명한 것은 보여 주고, 애매한 것만 묻는다."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ada.core.stage_records import StageChainError
from ada.core.substep_records import FolderStore, SubstepRecords
from ada.security.pii_masking import hide_personal_headers
from agents.data_diagnosis.ai_report import trusted_report
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.file_checks import _keep_names_in_table
from agents.data_diagnosis.plain_question_text import fix_particles, say_easily
from agents.data_diagnosis.substep_runner import SubstepRunner, build_screen_view
from agents.data_diagnosis.substep_tasks import (
    TASKS,
    _group_notes_by_column,
    _list_calculated_columns,
    build_next_stage_input,
    make_next_stage_table,
)
from agents.data_diagnosis.substep_work import (
    WrongAnswerError,
    _convert_names_to_numbers,
    _replace_numbers_with_names,
    merge_records,
    needs_attention,
    remove_time_phrase,
)
from agents.data_diagnosis.value_and_blank_checks import clean_code_meaning
from pipelines.tabular_ml.diagnosis import diagnosis_steps, substep_charts
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.column_measurements import find_blank_links, find_common_values, profile_columns
from pipelines.tabular_ml.diagnosis.data_description import build_stage_record
from pipelines.tabular_ml.diagnosis.substep_charts import make_column_card
from pipelines.tabular_ml.diagnosis.substep_list import INDEX, STEPS, find_substep_of_question
from tests.diagnosis_fakes import (
    BUYERS,
    LISTED,
    MARKS,
    FakeAI,
    Reader,
    book,
    bought,
    bundled,
    clinic,
    excel,
    go,
    make_runner,
    many,
    on_one_sheet,
    read_record,
    table,
    yes,
)


async def test_only_unclear_columns_are_asked_and_the_rest_are_shown(tmp_path):
    w = make_runner(
        clinic(), tmp_path, Reader("치료결과", codes={"1": {"1": "이사", "2": None, "3": "완치", "4": "비용"}})
    )
    seen = {q for _, q in await go(w, {"meaning:zq": {"how": "text", "text": "염증 지수"}})}
    assert w.finished, w.stopped
    assert {q for q in seen if q.startswith("meaning:")} == {"meaning:stop_cd", "meaning:zq"}
    cards = {
        c["name"]: c
        for c in next(c for c in read_record(w, "meaning")["charts"] if c["title"].startswith("열마다"))["cards"]
    }
    assert {c: k["state"] for c, k in cards.items()} == {
        "나이": "named", "방문횟수": "named", "비용": "named", "치료결과": "named", "stop_cd": "ok", "zq": "ok"
    }  # fmt: skip


async def test_meaning_of_values_is_confirmed_apart_from_the_column(tmp_path):
    """열의 뜻에 '네' 했다고 1·2·3 의 뜻까지 확인된 것은 아니다."""
    guess = {"1": {"1": "이사", "2": "완치", "3": "비용", "4": "기타"}}
    w = make_runner(clinic(), tmp_path / "a", Reader("치료결과", codes=guess))
    await go(w, {"codes:stop_cd": {"how": "unknown"}})
    assert w.open_final_work().get_known_meanings()["columns"]["stop_cd"]["codes_by"] == "ai"
    told = {"1": "이사", "2": "완치", "3": "", "4": "사망"}
    w = make_runner(clinic(), tmp_path / "b", Reader("치료결과", codes=guess))
    await go(w, {"codes:stop_cd": {"how": "text", "value": told}})
    k = w.open_final_work().get_known_meanings()["columns"]["stop_cd"]
    assert k["codes_by"] == "person" and k["codes"] == {"1": "이사", "2": "완치", "4": "사망"}
    assert any(c["state"] == "unseen" and "3 = 모름" in c["text"] for c in read_record(w, "meaning")["checks"])


async def test_a_meaning_nobody_asked_about_can_be_corrected(tmp_path):
    w = make_runner(clinic(), tmp_path, ai := Reader("치료결과"))
    await go(w)
    read = ai.calls.count("columns")
    w.correct_by_person("비용", "보험사가 낸 금액")
    seen = await go(w)
    known = w.open_final_work().get_known_meanings()["columns"]
    assert w.finished and known["비용"]["meaning"] == "보험사가 낸 금액" and known["비용"]["basis"] == "person"
    assert not [q for s, q in seen if s == "meaning"]  # 이미 답한 것을 또 묻지 않는다
    assert ai.calls.count("columns") == read  # AI 에게도 다시 읽히지 않는다
    w.correct_by_person("나이", "처음 온 날의 나이")
    await go(w)
    known = w.open_final_work().get_known_meanings()["columns"]
    assert known["비용"]["basis"] == known["나이"]["basis"] == "person"
    with pytest.raises(WrongAnswerError):
        w.correct_by_person("없는 열", "뜻")


async def test_what_the_table_is_can_be_corrected(tmp_path):
    w = make_runner(clinic(), tmp_path, Reader("치료결과"))
    await go(w)
    w.correct_by_person("", "재활 병원 환자 기록")
    await go(w)
    assert w.finished and w.open_final_work().state["about"] == "재활 병원 환자 기록"
    assert next(c for c in read_record(w, "meaning")["checks"] if c["name"] == "무슨 자료")["who"] == "사람"


@pytest.mark.parametrize(
    ("goal", "target", "asked"),
    [
        ("분석해 주세요", None, True),
        ("", None, True),
        ("치료가 잘 되는 까닭", None, False),  # 적어 준 목적은 다시 묻지 않는다. 맞힐 값만 확인한다
        ("치료결과 예측", "치료결과", False),
    ],
)
async def test_purpose_is_asked_after_the_meanings_unless_it_is_clear(tmp_path, goal, target, asked):
    ai = Reader("치료결과", goal={"goal": "누가 낫는지 알고 싶다", "target": target})
    w = make_runner(clinic(), tmp_path, ai, goal=goal)
    seen = await go(w)
    assert (("purpose", "goal") in seen) is asked
    assert w.open_final_work().state["goal"] == ("누가 낫는지 알고 싶다" if asked else goal)
    assert INDEX["meaning"] < INDEX["purpose"] < INDEX["target"]


async def test_blanks_made_by_joining_are_explained_on_the_screen(tmp_path):
    people = BUYERS.iloc[: int(len(BUYERS) * 0.9)]
    w = many(bundled(orders=bought(), people=people), tmp_path)
    await go(w)
    texts = [c["text"] for c in read_record(w, "blank")["checks"]]
    assert any("'people.csv' 표에 짝이 없는 줄" in t for t in texts), texts


async def test_the_table_is_read_afresh_before_looking_for_late_columns(tmp_path):
    w = make_runner(table(), tmp_path)
    at = []
    w.agent.read_afresh = lambda: at.append(w.now.spec["id"])
    await go(w)
    assert at == ["late"]


async def test_purpose_left_unknown_is_a_guess_not_a_fact(tmp_path):
    w = make_runner(clinic(), tmp_path, Reader("치료결과", goal={"goal": "누가 낫는지", "target": None}))
    await go(w, {"goal": {"how": "unknown"}})
    assert not w.open_final_work().state["goal"] and w.open_final_work().state["goal_guess"] == "누가 낫는지"
    assert next(c for c in read_record(w, "purpose")["checks"] if c["name"] == "알고 싶은 것")["state"] == "guess"


async def test_topic_about_another_column_changes_the_target_only_when_told(tmp_path):
    topic = {"how": "text", "text": "비용이 얼마나 들지 맞히기"}
    for pick, target in (("change:비용", "비용"), ("keep", "치료결과")):
        w = make_runner(
            clinic(),
            tmp_path / pick.partition(":")[0],
            Reader("치료결과", read_topic={"target": "비용", "why": "비용"}),
        )
        seen = await go(w, {"topic": topic, "topic_target:비용이 얼마나 들지 맞히기": {"how": "no", "value": pick}})
        assert w.finished and w.open_final_work().state["target"] == target, w.stopped
        assert ("topic", "topic_target:비용이 얼마나 들지 맞히기") in seen


async def test_topic_can_be_chosen_again(tmp_path):
    w = make_runner(clinic(), tmp_path, Reader("치료결과", read_topic={"target": None, "why": "모름"}))
    await go(w, {"topic": {"how": "text", "text": "아무 말"}}, until="topic")
    await w.accept_and_run("topic", {"topic": {"how": "text", "text": "아무 말"}})
    assert [a["id"] for a in w.asks] == ["topic_target:아무 말"]
    await w.accept_and_run("topic", {"topic_target:아무 말": {"how": "no", "value": "again"}})
    assert [a["id"] for a in w.asks] == ["topic"]
    await go(w)
    assert w.finished


async def test_two_results_where_one_is_not_a_result_cannot_be_learned(tmp_path):
    df = clinic()
    df["치료결과"] = np.where(df["나이"] > 50, "나음", "대기")
    w = make_runner(df, tmp_path, Reader("치료결과"))
    # 하나를 빼면 배울 결과가 남지 않으므로 AI 짐작만으로 권하지 않는다. 사람이 그렇다고 하면 멈춘다
    seen = await go(w, {"final:치료결과": {"how": "no", "value": ["대기"]}})
    assert ("target", "final:치료결과") in seen and "한 가지뿐" in w.stopped
    w = make_runner(clinic(), tmp_path / "b", Reader("치료결과"))
    assert ("target", "final:치료결과") not in await go(w)  # 둘 다 분명하면 묻지 않는다


TREATMENT = re.compile(
    r"뺍니|뺄까|빼고(?! 보면)|뺐|채웁|채울까|지울까|지웁|합칠까|묶습니|빈 값으로|어떻게 할까요|학습에서"
)


async def test_no_question_talks_about_treatment(tmp_path):
    """1단계의 질문은 무엇인지만 묻는다. 어떻게 할지는 2단계가 살피고 3단계가 한다."""
    rng = np.random.default_rng(3)
    n = 600
    df = clinic(n)
    df["치료결과"] = rng.choice(["승인", "승인 ", "거절", "보류", "취소"], n, p=[0.5, 0.05, 0.4, 0.045, 0.005])
    df["무게"] = [f"{v}kg" if i % 2 else f"{v}g" for i, v in enumerate(rng.integers(1, 90, n))]
    df["잰 날"] = [f"{13 + i % 9}/03/2025" if i % 2 else f"03/{13 + i % 9}/2025" for i in range(n)]
    df.loc[:20, "비용"] = 99999.0
    df.loc[30:50, "나이"] = -1
    df["담당"] = rng.choice(["김민수", "이영희", "박철수"], n)
    df = pd.concat([df, df.head(40)], ignore_index=True)
    w = make_runner(df, tmp_path, Reader("치료결과"))
    shown = []
    await w.run_until_blocked()
    while w.asks:
        for a in w.asks:
            shown += [a["title"], a["why"], a["guess"], *(o["label"] for o in a["options"]), *a["effects"].values()]
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    shown += [f"{c['name']} {c['text']}" for e in w.records.done for c in e["body"]["checks"]]
    assert not [x for x in shown if TREATMENT.search(x)]
    assert len(w.records.done) >= INDEX["verdict"], w.stopped
    if w.finished:
        assert len(make_next_stage_table(w.open_final_work())) == len(df)


def reader(more, **said):
    ai = Reader("치료결과", **said)
    ai.MEANS = {**Reader.MEANS, **{c: {"meaning": m, "type": "amount", "from": "guess"} for c, m in more.items()}}
    return ai


async def test_only_names_that_can_be_read_otherwise_are_asked(tmp_path):
    many = {c: np.arange(600) % 97 + 5 for c in ("유류비_원", "욕비", "rotor_rpm", "신장")}
    means = {
        "유류비_원": "연료를 쓰는 데 든 돈",
        "욕비": "염색 횟수",
        "rotor_rpm": "로터가 도는 빠르기",
        "신장": "사람의 키 값",
    }
    doubt = {"1": 3, "2": 5, "3": 2, "4": 5}  # stop_cd 가 맨 앞
    w = make_runner(clinic(**many), tmp_path, reader(means, doubt=doubt))
    seen = {q for _, q in await go(w)}
    assert {q for q in seen if q.startswith("meaning:")} == {
        "meaning:stop_cd", "meaning:zq", "meaning:욕비", "meaning:신장"  # 신장은 키인지 콩팥인지 이름이 두 뜻이다
    }  # fmt: skip


@pytest.mark.parametrize("how", ["yes", "text", "unknown", "blank"])
async def test_many_doubtful_meanings_are_asked_on_one_sheet(tmp_path, how):
    names = ("qa", "qb", "qc", "qd", "qe", "qf", "qg")
    many = {c: np.arange(600) % 97 + 5 for c in names}
    w = make_runner(
        clinic(**many), tmp_path, reader({c: f"{c} 의 값" for c in names}, doubt={str(i): 2 for i in range(1, 30)})
    )
    await w.run_until_blocked()
    while w.asks and not any(a["id"].startswith("meanings:") for a in w.asks):
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    sheets = [a for a in w.asks if a["id"].startswith("meanings:")]
    listed = [c for a in sheets for c in a["codes"]]
    assert set(names) <= set(listed) and len(listed) == len(set(listed)) and all(len(a["codes"]) <= 6 for a in sheets)
    assert all([c["name"] for c in a["chart"]["cards"]] == a["codes"] for a in sheets)  # 열마다 값의 생김새를 함께
    assert not any(a["id"] == f"meaning:{c}" for a in w.asks for c in listed)
    fixed = {"qa": {"text": "사람이 적은 뜻"}, "qb": {}}
    fixed = dict.fromkeys(listed, {}) if how == "blank" else fixed
    said = {f"meaning:{c}": a for c, a in fixed.items()} if how in ("text", "blank") else {}
    plain = lambda a: {"how": how} if a in sheets and how not in ("text", "blank") else yes(a)  # noqa: E731
    await w.accept_and_run("meaning", {a["id"]: on_one_sheet(a, said) or plain(a) for a in w.asks})
    await go(w)
    known = w.open_final_work().get_known_meanings()["columns"]
    if how == "text":
        assert known["qa"]["meaning"] == "사람이 적은 뜻" and known["qa"]["basis"] == "person"
        assert not known["qb"]["meaning"]  # 칸을 비우면 틀린 짐작을 쓰지 않는다
    if how == "blank":  # 모두 비우면 짐작이 모두 틀렸다는 답이다
        assert not any(known[c]["meaning"] for c in names)
        return
    assert (known["qc"]["basis"] == "person") == (how != "unknown") and known["qc"]["meaning"]


@pytest.mark.parametrize("how", ["text", "blank", "yes", "unknown"])
async def test_shortened_names_are_shown_together_and_the_wrong_one_is_rewritten_in_place(tmp_path, how):
    many = {c: np.arange(600) % 97 + 5 for c in ("chg_amt", "mph_avg")}
    means = {"chg_amt": "충전량", "mph_avg": "크레인 시간당 작업량"}
    w = make_runner(clinic(**many), tmp_path, reader(means, doubt={"1": 5, "2": 4, "3": 4}))
    await w.run_until_blocked()
    while w.asks and not any(a["id"].startswith("short_names") for a in w.asks):
        await w.accept_and_run(w.now.spec["id"], {a["id"]: {"how": "unknown"} for a in w.asks})
    ask = next(a for a in w.asks if a["id"].startswith("short_names"))
    assert [c["say"] for c in ask["chart"]["cards"]] == ["충전량", "크레인 시간당 작업량"]
    said = {a["id"]: {"how": "unknown"} for a in w.asks}
    new = {"text": "충전 요금", "blank": ""}.get(how)
    said[ask["id"]] = {"how": how} if new is None else {"how": "text", "value": {**ask["fill"], "chg_amt": new}}
    await w.accept_and_run("meaning", said)
    assert not any(a["id"] == "meaning:chg_amt" for a in w.asks)  # 고친 열을 다시 묻지 않는다
    while w.now.spec["id"] == "meaning":
        await w.accept_and_run("meaning", {a["id"]: {"how": "unknown"} for a in w.asks})
    known = w.now.get_known_meanings()["columns"]
    assert known["chg_amt"]["meaning"] == ("충전량" if new is None else new)
    assert (known["chg_amt"]["basis"] == "person") is (how in ("text", "yes"))
    assert (known["mph_avg"]["basis"] == "person") is (how != "unknown")


async def test_a_meaning_told_by_a_person_is_not_offered_again_as_a_guess(tmp_path):
    many = {c: np.arange(600) * i % 97 + 5 for i, c in enumerate(("chg_amt", "mph_avg", "plt_yn"), 3)}
    means = {"chg_amt": "충전량", "mph_avg": "시간당 작업량", "plt_yn": "파렛트 여부"}
    ai = reader(means, doubt={str(i): 4 for i in range(1, 9)})
    w = make_runner(clinic(**many), tmp_path, ai)
    await w.run_until_blocked()

    def said():
        out = {}
        for a in w.asks:
            out[a["id"]] = {"how": "unknown"}
            if a["id"].startswith("short_names"):
                bad = {"plt_yn": "혈소판 정상 여부"} if "plt_yn" in a["fill"] else {}
                out[a["id"]] = {"how": "text", "value": {**a["fill"], **bad}}
            if a["id"] == "meaning:plt_yn":
                out[a["id"]] = {"how": "text", "text": "혈소판 정상 여부"}
        return out

    while w.asks and w.now.at <= INDEX["meaning"]:
        await w.accept_and_run(w.now.spec["id"], said())
    assert w.now.get_known_meanings()["columns"]["plt_yn"]["meaning"] == "혈소판 정상 여부"
    w.correct_by_person("chg_amt", "청구 금액")
    await w.run_until_blocked()
    seen = []
    while w.asks and w.now.at <= INDEX["meaning"]:
        seen += [c for a in w.asks if a["id"].startswith("short_names") for c in a["codes"]]
        await w.accept_and_run(w.now.spec["id"], said())
    known = w.now.get_known_meanings()["columns"]
    assert "plt_yn" not in seen and known["plt_yn"]["meaning"] == "혈소판 정상 여부"
    assert known["chg_amt"]["meaning"] == "청구 금액"
    # 이 단계를 다시 해도, 적어 준 열은 짐작이 아니라 앞서 한 답과 함께 나온다
    await w.redo_from("meaning")
    guessed, before = [], {}
    while w.asks and w.now.at <= INDEX["meaning"]:
        for a in w.asks:
            before[a["id"]] = a.get("earlier")
            guessed += a["codes"] if a["id"].startswith("short_names") else []
        await w.accept_and_run(w.now.spec["id"], said())
    assert "plt_yn" not in guessed or any(k.startswith("short_names") and v for k, v in before.items())
    was = [
        v["value"]["plt_yn"] for k, v in before.items() if v and k.startswith("short_names") and "plt_yn" in v["value"]
    ]
    was += [v["value"] for k, v in before.items() if v and k == "meaning:plt_yn"]
    assert set(was) == {"혈소판 정상 여부"}


async def test_every_name_rewritten_on_the_sheets_is_kept_even_when_there_are_many(tmp_path):
    names = [f"{a}{b}t_{c}q" for a in "bcd" for b in "km" for c in "fgh"][:15]
    many = {c: np.arange(600) * (i + 3) % 97 + 5 for i, c in enumerate(names)}
    means = {c: f"{'가나다라마바사아자차카타파하거'[i]}동 압력 값" for i, c in enumerate(names)}
    w = make_runner(clinic(**many), tmp_path, reader(means, doubt={str(i): 4 for i in range(1, 30)}))
    await w.run_until_blocked()
    told = {}
    while w.asks and w.now.at <= INDEX["meaning"]:
        said = {a["id"]: {"how": "unknown"} for a in w.asks}
        for a in w.asks:
            assert not a["id"].startswith("meaning:") or a["id"].partition(":")[2] not in told
            if a["id"].startswith("short_names"):
                assert 3 <= len(a["chart"]["cards"]) <= 12
                now = {c: f"{c} 온도" for c in a["codes"]}
                told |= now
                said[a["id"]] = {"how": "text", "value": now}
        await w.accept_and_run(w.now.spec["id"], said)
    known = w.now.get_known_meanings()["columns"]
    assert len(told) >= 13 and {c: known[c]["meaning"] for c in told} == told


async def test_unclear_name_is_asked_when_the_ai_does_not_answer(tmp_path):
    w = make_runner(
        clinic(유류비_원=np.arange(600) % 97 + 100), tmp_path, reader({"유류비_원": "연료를 쓰는 데 든 돈"}, doubt={})
    )
    assert "meaning:유류비_원" in {q for _, q in await go(w)}


async def test_names_that_only_tell_apart_are_not_asked_value_by_value(tmp_path):
    w = make_runner(clinic(), tmp_path, Reader("치료결과", coded={"stop_cd": "label"}))
    assert "codes:stop_cd" not in {q for _, q in await go(w)}


async def test_value_meanings_told_with_the_column_are_not_asked_again(tmp_path):
    w = make_runner(clinic(), tmp_path, Reader("치료결과"))
    text = {"how": "text", "text": "그만둔 까닭(1=이사, 2=완치, 3=비용, 4=기타)"}
    seen = {q for _, q in await go(w, {"meaning:stop_cd": text})}
    assert "codes:stop_cd" not in seen
    assert w.open_final_work().get_known_meanings()["columns"]["stop_cd"]["codes"] == {
        "1": "이사",
        "2": "완치",
        "3": "비용",
        "4": "기타",
    }


async def test_another_meaning_still_asks_what_the_values_are(tmp_path):
    w = make_runner(clinic(), tmp_path, Reader("치료결과"))
    seen = {q for _, q in await go(w, {"meaning:stop_cd": {"how": "text", "text": "퇴원 사유 구분"}})}
    assert "codes:stop_cd" in seen


async def test_rare_results_are_only_noted_and_never_dropped(tmp_path):
    df = clinic()
    df.loc[:2, "치료결과"] = "사망"
    w = make_runner(df, tmp_path, Reader("치료결과"))
    await go(w)
    assert w.finished, w.stopped
    report = build_next_stage_input(w.open_final_work())
    assert any("아주 적은" in x for x in report["plan"]["later"])
    assert not {None, "기타"} & set(((report["plan"]["target_rule"] or {}).get("values") or {}).values())
    assert len(apply_plan(*w.open_final_work().get_table(), report["plan"])) == len(df)


async def test_what_the_person_says_the_table_is_replaces_the_guess(tmp_path):
    names = {f"q{i}x": np.arange(600) % (7 + i) for i in range(6)}
    about = {"domain": "판매", "what": "주문 기록", "row": "주문"}
    df = pd.DataFrame({**names, "result": clinic()["치료결과"]})
    for n, (said, what) in enumerate(
        (({"how": "text", "text": "재활 병원 기록"}, "재활 병원 기록"), ({"how": "no"}, ""))
    ):
        w = make_runner(df, tmp_path / str(n), FakeAI(about=about), goal="낫는 사람 예측")
        seen = {q for _, q in await go(w, {"about_data": said})}
        assert "about_data" in seen  # 목적을 적은 것은 무슨 자료인지 알려 준 것이 아니다
        assert w.open_final_work().get_known_meanings()["about"]["what"] == what
        about = w.open_final_work().get_known_meanings()["about"]
        assert not about.get("domain") and not about.get("row")  # 아니라고 한 짐작의 분야도 남지 않는다
        assert trusted_report(w.open_final_work().get_report())["domain"] == ""


async def test_columns_are_doubted_again_with_what_the_person_said(tmp_path):
    names = {f"q{i}x": np.arange(600) % (7 + i) for i in range(6)}
    df = pd.DataFrame({**names, "result": clinic()["치료결과"]})
    doubted = []

    class Watching(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            if MARKS["doubt"] in question:
                doubted.append(question.split("[할 일]")[-1])
                return {str(i): 5 if "재활 병원" not in question else 3 for i in range(1, 11)}
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(df, tmp_path, Watching(about={"domain": "판매", "what": "주문 기록", "row": "주문"}))
    seen = [q for _, q in await go(w, {"about_data": {"how": "text", "text": "재활 병원 기록"}})]
    assert doubted and all("재활 병원 기록" in x and "주문 기록" not in x for x in doubted)
    asked = [q for q in seen if q.startswith("meaning:")]
    assert asked and seen.index("about_data") < seen.index(asked[0])


@pytest.mark.parametrize("read_as", ["count", None])
async def test_codes_are_asked_when_the_person_corrects_a_number_or_unknown_column(tmp_path, read_as):
    ai = Reader("치료결과")
    said = {"meaning": "멈춘 횟수", "type": read_as, "from": "guess"} if read_as else {"meaning": None}
    ai.MEANS = {**Reader.MEANS, "stop_cd": said}
    w = make_runner(clinic(), tmp_path, ai)
    seen = {q for _, q in await go(w, {"meaning:stop_cd": {"how": "text", "text": "정지 사유"}})}
    assert {"meaning:stop_cd", "codes:stop_cd"} <= seen


async def test_pointing_at_each_person_does_not_choose_what_to_predict(tmp_path):
    df = clinic(환자=[f"P{i % 150:03d}" for i in range(600)])
    w = make_runner(df, tmp_path, Reader("치료결과"))
    seen = {q for _, q in await go(w, {"entity:환자": {"how": "no", "value": "same"}})}
    assert w.finished, w.stopped
    assert "entity:환자" in seen
    assert build_next_stage_input(w.open_final_work())["plan"].get("group_purpose") is None


async def test_two_results_are_asked_when_the_ai_is_not_sure(tmp_path):
    unsure = {"1": {"is": "unsure"}, "2": {"is": "not_yet"}}
    w = make_runner(clinic(), tmp_path, Reader("치료결과", final=unsure))
    seen = await go(w, {"final:치료결과": {"how": "unknown"}})
    assert ("target", "final:치료결과") in seen and w.finished, w.stopped


async def test_nothing_about_the_future_is_asked(tmp_path):
    """같은 대상이 여러 번 나와도, 결과를 알려 주는 열이 뒤늦게 드러나도 앞날 이야기를 묻지 않는다."""
    df = clinic()
    df["turb_id"] = [f"T{i % 40:02d}" for i in range(len(df))]
    df["crew"] = np.where(df["치료결과"] == "나음", "A", np.where(np.arange(len(df)) % 9, "B", "A"))
    w = make_runner(
        df, tmp_path, reader({"crew": "일한 조", "turb_id": "기계 번호"})
    )  # 뜻이 붙으면 화면의 이름이 달라진다
    texts = []
    await w.run_until_blocked()
    while w.asks:
        assert w.now.spec["id"] != "late"
        texts += [x for a in w.asks for x in (a["title"], *(o["label"] for o in a["options"]))]
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert w.finished and not [x for x in texts if re.search("앞으로|처음 보는|나중에", x)]


async def test_what_is_neither_asked_nor_used_is_not_reported_as_unconfirmed(tmp_path):
    w = make_runner(clinic(), tmp_path, Reader("치료결과"))
    await go(w)
    assert w.finished, w.stopped
    assert not [c for e in w.records.done for c in e["body"]["checks"] if "어떻게 모았나요" in c["name"]]


async def test_choosing_the_topic_ends_the_first_stage(tmp_path):
    w = make_runner(clinic(), tmp_path, Reader("치료결과", read_topic={"target": "치료결과"}))
    await go(w, until="topic")
    assert w.now.spec["id"] == "topic" and w.asks
    await w.accept_and_run("topic", {"topic": {"how": "text", "text": "치료 결과를 가르는 것"}})
    assert w.finished
    report = build_next_stage_input(w.open_final_work())
    assert report["topic"]["title"] == "치료 결과를 가르는 것"
    assert [x["step"] for x in report["walk"]] == [x["id"] for x in STEPS]


@pytest.mark.parametrize(
    ("number", "state"),
    [
        (lambda n: [f"C{i * 7:05d}" for i in range(n)], "made"),
        (lambda n: range(20240001, 20240001 + n), "made"),
        (lambda n: range(1, n + 1), "guess"),  # 줄 번호는 어떤 표에나 붙일 수 있다
        (None, "guess"),
    ],
)
async def test_a_table_of_records_is_shown_and_not_asked(tmp_path, number, state):
    df = clinic() if number is None else clinic(접수번호=number(600))
    w = make_runner(df, tmp_path, Reader("치료결과"))
    assert "row_shape" not in {q for _, q in await go(w)}
    assert w.finished, w.stopped
    said = next(c for c in read_record(w, "row")["checks"] if c["name"] == "무엇을 하나씩 적은 표인가")
    assert (said["who"], said["state"]) == ("AI 짐작", state)  # 묻지 않은 것을 사람이 확인했다고 적지 않는다


def crossed():
    """조합마다 사람 수를 센 표. AI 는 실제 기록으로 잘못 본다."""
    kinds = [["적음", "보통", "많음"], ["하", "중", "상", "최상"], ["미혼", "기혼", "기타"], list("가나다라마")]
    df = pd.DataFrame(pd.MultiIndex.from_product(kinds).tolist(), columns=["음주", "소득", "혼인", "지역"])
    return df.assign(사람수=np.random.default_rng(3).integers(5, 900, len(df)))


def unfilled():
    """번호만 있고 거의 비어 있는 점검 양식."""
    df = pd.DataFrame({"번호": range(1, 201), **{c: [None] * 200 for c in ("점검일", "상태", "비고", "담당")}})
    df.loc[0, ["점검일", "상태", "비고", "담당"]] = ["2026-01-02", "양호", "예시", "가"]
    return df


@pytest.mark.parametrize(("df", "word"), [(crossed(), "합치거나 평균 낸"), (unfilled(), "빈 양식")])
async def test_signs_in_all_rows_are_asked_even_when_the_ai_sees_records(tmp_path, df, word):
    w = make_runner(df, tmp_path)
    await w.run_until_blocked()
    asked = next(a for a in w.asks if a["id"] == "row_shape")
    assert word in asked["title"] and "한 줄" not in asked["title"] + asked["why"]


async def test_a_confirmed_combination_table_is_not_asked_again(tmp_path):
    w = make_runner(crossed(), tmp_path, FakeAI("사람수"))
    seen = [q for _, q in await go(w, until="verdict")]
    assert seen.count("row_shape") == 1 and "grid" not in seen


@pytest.mark.parametrize(
    ("where", "name", "asked"),
    [(600, "합계", "total_rows"), (600, None, "hidden_totals"), (300, None, "hidden_totals")],
)
async def test_a_total_mixed_among_records_is_found(tmp_path, where, name, asked):
    df = clinic(접수번호=[f"C{i * 7:05d}" for i in range(600)])[["접수번호", "나이", "방문횟수", "비용", "치료결과"]]
    total = {"접수번호": name, **df[["나이", "방문횟수", "비용"]][:where].sum().round(1).to_dict()}
    mixed = pd.concat([df[:where], pd.DataFrame([total]), df[where:]], ignore_index=True)
    w = make_runner(mixed, tmp_path, Reader("치료결과"))
    assert asked in {q for _, q in await go(w, until="target")}


@pytest.mark.parametrize("shape", ["grouped", "fixed", "flipped", None])
async def test_the_kind_of_table_is_asked_when_the_ai_sees_another_shape(tmp_path, shape):
    df = clinic(접수번호=[f"C{i * 7:05d}" for i in range(600)])
    w = make_runner(df, tmp_path, Reader("치료결과", first={"goal": "", "row": "항목", "shape": shape}))
    await w.run_until_blocked()
    assert [a["id"] for a in w.asks] == ["row_shape"]


async def test_the_kind_of_table_can_still_be_corrected(tmp_path):
    w = make_runner(clinic(접수번호=[f"C{i * 7:05d}" for i in range(600)]), tmp_path, Reader("치료결과"))
    assert "row_shape" not in {q for _, q in await go(w, until="topic")}
    w.go_back("file")
    await w.run_until_blocked()
    assert "row_shape" in {a["id"] for a in w.asks}


async def test_an_answer_about_one_sheet_is_not_used_for_another(tmp_path):
    codes = pd.DataFrame({"code_no": range(9000), "kind": "가", "use": "Y"})
    w = excel(book(codes=codes, data=table(200)), tmp_path, FakeAI(first={}))  # AI 가 답하지 못해 묻는다
    seen = await go(w, {"sheet": {"how": "no", "value": "data"}}, until="meaning")
    assert [q for step, q in seen if step == "file"] == ["row_shape", "sheet", "row_shape:data"]


# ---------------------------------------------------------------------------
# 적은 목적의 답이 표에 없을 때
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("judged, asked", [("yes", True), ("part", True), ("no", False)])
async def test_a_column_that_does_not_answer_the_goal_is_not_suggested(tmp_path, judged, asked):
    ai = FakeAI(answers={"is": judged, "why": "주문 상태를 적은 열"}, goal={"goal": "고장", "target": None, "asks": []})
    w = make_runner(table(), tmp_path, ai, goal="어떤 부품이 먼저 고장 날지")
    await go(w, until="target")
    (a,) = [x for x in w.asks if x["id"] == "target"]
    assert bool(a["guess"]) == asked and ("찾지 못했습니다" in a["why"]) != asked
    await w.accept_and_run("target", {"target": {"how": "unknown"}})
    if asked:
        assert not w.stopped
        return
    assert "찾지 못했습니다" in w.stopped  # 모르는 채로 상관없는 열을 맞히러 가지 않는다


async def test_picking_another_result_is_followed_but_told_to_the_end(tmp_path):
    ai = FakeAI(answers={"is": "no", "why": "다른 것"}, goal={"goal": "고장", "target": None, "asks": []})
    w = make_runner(table(), tmp_path, ai, goal="어떤 부품이 먼저 고장 날지")
    await go(w, {"target": {"how": "no", "value": "result"}})
    assert w.finished and any("찾지 못했습니다" in r for r in w.open_final_work().state["verdict"]["reasons"])


async def test_a_goal_nobody_wrote_is_not_judged(tmp_path):
    ai = FakeAI(answers={"is": "no", "why": ""})
    w = make_runner(table(), tmp_path, ai)
    await go(w, {"goal": {"how": "unknown"}})
    assert w.finished and "answers" not in ai.calls


# ---------------------------------------------------------------------------
# 일어난 일이 적혀 있지 않은 표 — 부품 목록, 명부
# ---------------------------------------------------------------------------
def parts_list(shape, happened):
    first = {"goal": "", "row": "부품 하나", "shape": shape, "shape_why": "부품과 규격을 정한 목록"}
    return FakeAI(first=first, happened={} if happened is None else {"happened": happened})


async def test_columns_the_ai_made_up_do_not_count_as_something_that_happened(tmp_path):
    """물음에 든 예시('걸린 시간')를 베껴 적으면, 표에는 그런 열이 없다."""
    w = make_runner(table(), tmp_path, parts_list("record", ["걸린 시간"]))
    await w.run_until_blocked()
    assert [a["id"] for a in w.asks] == ["row_shape"] and w.now.spec["id"] == "file"
    w = make_runner(
        table(), tmp_path / "b", parts_list("record", ["걸린 시간", "Amount (금액)"])
    )  # 하나라도 있으면 된다
    await w.run_until_blocked()
    assert "row_shape" not in [a["id"] for a in w.asks]


@pytest.mark.parametrize("said", ["amount: 금액", "'amount' 열", "amount 컬럼", "Amount (금액)"])
def test_a_column_named_with_a_few_more_words_is_still_found(said):
    assert _keep_names_in_table([said], table()) == ["amount"]
    assert _keep_names_in_table(["걸린 시간: 분", "'시간' 열"], table()) == []


@pytest.mark.parametrize(
    "shape, happened, asked, suggest",
    [("record", ["amount"], False, None), ("record", None, False, None), ("record", [], True, None),
     ("fixed", [], True, "fixed"), ("fixed", ["amount"], True, None)],
)  # fmt: skip
async def test_a_table_where_nothing_happened_is_doubted_at_once(tmp_path, shape, happened, asked, suggest):
    w = make_runner(table(), tmp_path, parts_list(shape, happened))
    await w.run_until_blocked()
    doubts = [a for a in w.asks if a["id"] == "row_shape"]
    assert bool(doubts) == asked
    if asked:
        assert w.now.spec["id"] == "file" and doubts[0]["suggest"] == suggest
        await w.accept_and_run("file", {"row_shape": {"how": "no", "value": "fixed"}})
        assert w.stopped  # 분석할 수 없는 표는 첫 단계에서 끝낸다


@pytest.mark.parametrize("shape, stops", [("fixed", True), ("record", False)])
async def test_unknown_goes_on_with_what_the_ai_judged(tmp_path, shape, stops):
    """'모름'은 AI 판단으로 진행하라는 답이다. AI 도 정하지 못했을 때만 기록으로 보고 간다."""
    w = make_runner(table(), tmp_path, parts_list(shape, []))
    await w.run_until_blocked()
    (a,) = w.asks
    assert ("끝냅니다" in a["effects"]["unknown"]) == stops
    await w.accept_and_run("file", {"row_shape": {"how": "unknown"}})
    assert bool(w.stopped) == stops


async def test_a_pair_the_ai_calls_impossible_is_counted_and_asked(tmp_path):
    rng = np.random.default_rng(4)
    sex = rng.choice(["남", "여"], 600)
    pregnant = np.where((sex == "여") & (rng.random(600) < 0.3), "예", "아니오")
    pregnant[np.flatnonzero(sex == "남")[:12]] = "예"
    ai = FakeAI(never={"pairs": [["성별", "남", "임신", "예"]]})
    w = make_runner(table(성별=sex, 임신=pregnant), tmp_path, ai, look_deep=True)
    asked = {}
    while not w.finished and not w.stopped:
        await w.run_until_blocked() if not w.asks else None
        for a in w.asks:
            asked[a["id"]] = a
        if w.asks:
            await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert "12줄" in asked["groups"]["why"] and any("성별" in str(o["label"]) for o in asked["groups"]["options"])


@pytest.mark.parametrize("fixed", [True, False])
async def test_a_number_is_called_one_thing_only_with_evidence(tmp_path, fixed):
    """물때 번호 1~15 를 '사람·기계·물건 하나하나'라고 권하지 않는다. 배 번호는 배 길이가 늘 같아 근거가 있다."""
    rng = np.random.default_rng(8)
    number = rng.integers(1, 16, 600)
    length = rng.normal(9, 2, 16).round(1)
    more = {"배길이_m": length[number]} if fixed else {}
    w = make_runner(table(물때번호=number, **more), tmp_path, FakeAI())
    await w.run_until_blocked()
    w.open_final_work()
    run = w.now
    assert run._is_only_a_name("entity:물때번호", "same") == (not fixed)
    assert not run._is_only_a_name("entity:물때번호", "none")


@pytest.mark.parametrize("judged", ["part", "apart"])
async def test_a_part_larger_than_its_whole_is_asked_only_when_the_meaning_says_so(tmp_path, judged):
    """처음 온 사람 > 탄 사람. 거의 늘 작은 두 수라도, 일부가 아니면(사람 수와 걸린 시간) 말하지 않는다."""
    rng = np.random.default_rng(6)
    people = rng.integers(4, 40, 600)
    new = (people * rng.uniform(0.1, 0.9, 600)).astype(int)
    new[:24] = people[:24] + rng.integers(1, 5, 24)
    w = make_runner(table(처음온사람수=new, 탄사람수=people), tmp_path, FakeAI(part={"is": judged}), look_deep=True)
    asked = {}
    await w.run_until_blocked()
    while w.asks:
        asked |= {a["id"]: a for a in w.asks}
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    told = "처음온사람수" in asked.get("groups", {}).get("why", "") and "24줄" in asked["groups"]["why"]
    assert told == (judged == "part")


@pytest.mark.parametrize("grows", [True, False])
async def test_an_age_that_stays_for_years_is_told_only_when_it_should_grow(tmp_path, grows):
    """같은 손님의 나이가 세 해 내내 같다. 사는 곳까지의 거리처럼 그대로여도 되는 수는 말하지 않는다."""
    rng = np.random.default_rng(6)
    who = rng.integers(0, 60, 900)
    day = pd.Timestamp("2022-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 1000, 900)), unit="D")
    df = table(n=900).assign(손님=[f"P{x}" for x in who], 나이=rng.integers(20, 90, 60)[who], 온날=day.astype(str))
    w = make_runner(df, tmp_path, FakeAI(grows={"1": "age" if grows else "size"}), look_deep=True)
    await go(w)
    assert "grows" in w.agent._ask_model.calls
    told = [k for k in w.open_final_work().state["relations"] if k.startswith("never_older")]
    assert told == (["never_older:나이"] if grows else [])


async def test_the_deep_hunt_is_left_to_the_next_stage(tmp_path):
    """뜻으로 따져야 드러나는 이상한 값은 1단계에서 AI 에게 묻지 않고, 하지 않았다는 것을 적어 넘긴다."""
    people = np.random.default_rng(6).integers(4, 40, 600)
    w = make_runner(table(처음온사람수=people // 2, 탄사람수=people), tmp_path, FakeAI())
    await go(w)
    assert not {"never", "part", "grows", "filled"} & set(w.agent._ask_model.calls)
    assert "deep_look" in w.open_final_work().state["watch"]


@pytest.mark.parametrize("said", [{"how": "text", "text": "재활 병원 기록"}, {"how": "yes"}, {"how": "unknown"}])
async def test_short_names_are_read_once_after_the_person_says_what_it_is(tmp_path, said):
    """줄임말이 대부분인 표는 무슨 자료인지부터 묻는다. 짐작으로 한 번, 답을 듣고 또 한 번 읽지 않는다."""
    names = {f"q{i}x": np.arange(600) % (7 + i) for i in range(6)}
    df = pd.DataFrame({**names, "result": clinic()["치료결과"]})
    read = []

    class Watching(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            if MARKS["columns"] in question:
                read.append(question)
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(df, tmp_path, Watching())
    await w.run_until_blocked()
    while not any(a["id"] == "about_data" for a in w.asks):
        await w.accept_and_run(w.now.spec["id"], {a["id"]: yes(a) for a in w.asks})
    assert not read  # 답을 듣기 전에는 열을 읽지 않는다
    await go(w, {"about_data": said})
    assert len(read) == 1
    assert ("재활 병원 기록" if said["how"] == "text" else "주문 기록") in read[0]
    assert len(w.open_final_work().get_known_meanings()["columns"]) == df.shape[1]


@pytest.mark.parametrize("kind", ["happened", "script", "plan", "summary"])
async def test_the_bare_table_gives_a_second_opinion(tmp_path, kind):
    """자료의 설명을 떼고 표만 보였을 때 지어 둔 글이나 규칙이라고 하면, 기록이라고 넘기지 않고 묻는다."""
    w = make_runner(table(), tmp_path, FakeAI(nature={"is": kind, "why": "정해 둔 안내문"}))
    await w.run_until_blocked()
    asked = [a for a in w.asks if a["id"] == "row_shape"]
    assert bool(asked) == (kind in ("script", "plan"))
    if asked:  # 읽지 못했다고 하지 않고, 그렇게 본 까닭을 적는다
        assert "정해 둔 안내문" in asked[0]["why"] and len(asked[0]["options"]) >= 4


async def test_a_month_in_unknown_words_is_shown_as_a_day_and_asked(tmp_path):
    """'20-kov-2023' 을 '식별 번호'로 짐작하면 값과 맞지 않는다. 번호라고 권하지도 않는다."""
    months = ["sau", "vas", "kov", "bal", "geg", "bir", "lie", "rgp", "rgs", "spa", "lap", "grd"]
    days = pd.date_range("2022-01-01", periods=600)
    words = [f"{d.day}-{months[d.month - 1]}-{d.year}" for d in days]
    w = make_runner(table(DATA=words), tmp_path)
    asked = await go(w)
    known = w.open_final_work().get_known_meanings()["columns"]["DATA"]
    assert any(q.startswith("meaning") for _, q in asked), asked
    assert known["meaning"] == "날짜"
    w.now = w.open_final_work()
    assert w.open_final_work()._is_only_a_name("entity:DATA", "same")


async def test_a_doubt_answered_as_a_record_is_carried_to_the_verdict(tmp_path):
    w = make_runner(table(), tmp_path, parts_list("record", []))
    await go(w, {"row_shape": {"how": "no", "value": "record"}})
    assert w.finished and any("찾지 못했습니다" in r for r in w.open_final_work().state["verdict"]["reasons"])


@pytest.mark.parametrize("told", [True, False])
async def test_rows_that_can_never_be_learned_are_told_with_the_target(tmp_path, told):
    """버린 묶음은 재지 않아 결과가 비었다 — 그런 묶음은 배울 수 없다."""
    df = table()
    scrap = np.arange(len(df)) % 11 == 0
    hole = scrap if told else np.random.default_rng(3).permutation(scrap)
    df = df.assign(판정=np.where(scrap, "버림", "통과"), 물기=np.random.default_rng(1).normal(12, 1, len(df)).round(2))
    df.loc[hole, "물기"] = np.nan
    w = make_runner(df, tmp_path)
    await go(w, {"target": {"how": "no", "value": "물기"}})
    checks = [c for e in w.records.done if e["step"] == "target" for c in e["body"]["checks"]]
    assert any("배우는 데 쓸 수 없음" in c["text"] and "버림" in c["text"] for c in checks) == told


# ---------------------------------------------------------------------------
# 줄의 때와, 한 장에 모아 확인한 뜻
# ---------------------------------------------------------------------------
def _two_dates(n=600):
    """결과가 끝난 날(closed_day)을 따라 이어지는 표. 줄의 때는 먼저 적힌 opened_day 다."""
    rng = np.random.default_rng(4)
    start = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    result = rng.random(n) < 0.5
    late = start + pd.to_timedelta(np.where(result, 400, 5) + rng.integers(0, 20, n), unit="D")
    df = pd.DataFrame({"amount": rng.normal(50, 9, n).round(1), "size": rng.integers(1, 90, n)})
    return df.assign(closed_day=late, opened_day=start, result=np.where(result, "성공", "실패"))


async def test_day_written_after_the_result_is_not_the_time_of_the_row(tmp_path):
    w = make_runner(_two_dates(), tmp_path, FakeAI(late={"later": ["closed_day"]}))
    await go(w)
    assert w.open_final_work().get_report()["plan"]["time_column"] == "opened_day"


async def test_only_day_is_kept_but_told_when_written_after_the_result(tmp_path):
    w = make_runner(
        _two_dates().drop(columns="opened_day"),
        tmp_path,
        FakeAI(late_check={"1": {"is": "after", "when": "끝난 뒤"}}, late={"later": ["closed_day"]}),
    )
    await go(w)
    late = next(s for s in build_screen_view(w)["steps"] if s["id"] == "late")
    assert any("먼저 적힌 날짜가 표에 없음" in c["text"] for c in late["checks"])


async def test_one_yes_for_many_meanings_is_marked_as_together(tmp_path):
    w = make_runner(table(), tmp_path, FakeAI())
    seen = await go(w)
    sheets = [q for _, q in seen if q.startswith("meanings:")]
    known = w.open_final_work().get_known_meanings()["columns"]
    assert sheets
    told = [q.partition(":")[2] for _, q in seen if q.startswith("meaning:")]
    assert told and all(known[c].get("together") for c in told if known[c].get("basis") == "person")
    many = [c for c, k in known.items() if k.get("together")]
    assert many and all(known[c]["state"] == "guess" for c in many)  # 뒤 단계에 확인된 사실로 넘기지 않는다
    checks = next(x for x in build_screen_view(w)["steps"] if x["id"] == "meaning")["checks"]
    assert any(c["name"] == f"여럿을 한 번에 확인한 뜻 {len(many)}개" for c in checks)


def test_a_joined_column_is_traced_back_by_the_name_it_was_given():
    """days 라는 이름이 겹쳐 people_days 가 되어도, 이름이 비슷한 first_days 와 헷갈리지 않는다."""

    class Now:
        state = {"worked": {"people.csv|days": {"of": "days", "text": "평균"}}}

        def get_table(self):
            joined = [{"part": "people.csv", "from": {"first_days": "first_days", "days": "people_days"}}]
            return None, {"combined": {"joined": joined}}

    assert list(_list_calculated_columns(Now())) == ["people_days"]


@pytest.mark.parametrize(
    ("goal", "what"),
    [
        ("볶기 전에 맛 점수가 얼마나 나올지", "맛 점수가 얼마나 나올지"),
        ("출고할 때 반품될지 알고 싶어요", "반품될지 알고 싶어요"),
        ("손님이 다시 올지", "손님이 다시 올지"),
        ("하루 전 판매량이 얼마였는지", "하루 전 판매량이 얼마였는지"),
    ],
)
def test_when_it_is_wanted_is_kept_apart_from_what_is_wanted(goal, what):
    assert remove_time_phrase(goal) == what


def test_what_changes_the_meaning_is_not_filed_as_fine():
    f = {"level": "info", "code": "pct_mix", "columns": ["비율"], "text": "'비율': 0~1 과 0~100 이 섞여 있습니다."}
    assert needs_attention(f) and needs_attention({**f, "level": "caution"})
    assert not needs_attention({**f, "code": "wide"})
    assert not needs_attention({**f, "code": "text_in_number", "text": "'비율': 쉼표를 소수점으로 읽음"})


def test_statements_about_one_column_are_told_together():
    told = _group_notes_by_column(
        [
            {"columns": ["양"], "text": "양 은 0 이 많음."},
            {"columns": ["날"], "text": "달이 빠짐"},
            {"columns": ["양", "날"], "text": "가을부터 큼"},
        ]
    )
    assert [c for c, _ in told] == ["양", "날"]
    assert "0 이 많음" in told[0][1] and "가을부터 큼" in told[0][1] and told[1][1] == "날: 달이 빠짐"
