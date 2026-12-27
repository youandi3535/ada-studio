"""5분을 다 쓴 진단 — AI 를 더 부르지 않고, 막다른 멈춤 없이, 정하지 못한 것을 사람에게 묻고 끝까지 간다.

그리고 처음 보는 표(R 세트)에서 드러난 잘못의 까닭마다, 그 표가 아닌 다른 표로 일반 규칙을 확인한다.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ada.core.state import PipelineState
from agents.data_diagnosis import time_plan
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.own_decisions import _guard, decide
from agents.data_diagnosis.person_answers import merge_answers, to_ask_again
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from pipelines.tabular_ml.diagnosis import check_ledger as cl
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose
from pipelines.tabular_ml.diagnosis.plain_names import name_tells
from pipelines.tabular_ml.diagnosis.value_checks import count_values, find_unit_mix
from pipelines.tabular_ml.diagnosis.value_shape_checks import is_pair_matrix
from tests.test_data_diagnosis_agent import (  # noqa: F401
    FINISH,
    LOOK,
    _agent,
    _answer_all,
    _frame,
    _no_redis,
    _open,
    _reply,
    _state,
    put,
)
from tools.table_reader import read_table


def _runs_out(monkeypatch, after):
    """AI 를 after 번 부른 뒤 시계가 다 된 것으로 만든다. 부른 횟수를 센다."""
    calls = {"n": 0}
    real = DataDiagnosisAgent._call_llm

    async def counted(self, **kw):
        calls["n"] += 1
        return await real(self, **kw)

    monkeypatch.setattr(DataDiagnosisAgent, "_call_llm", counted)
    monkeypatch.setattr(time_plan.Clock, "wall", lambda self: 299.0 if calls["n"] >= after else 1.0)
    return calls


@pytest.mark.parametrize("after", range(0, 13))
async def test_wherever_time_runs_out_the_person_can_always_go_on(monkeypatch, put, after):  # noqa: F811
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], late=("close_code",), pick_topic=False)
    calls = _runs_out(monkeypatch, after)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    for _ in range(8):
        d = saved_diagnosis(out)
        if out.current_gate is None:
            break
        assert not any("마치지 못했습니다" in x for x in d["verdict"]["reasons"]), (
            "시간이 다 된 것은 연결 끊김이 아니다"
        )
        assert d["waiting_topic"] if d.get("waiting_topic") else _open(out), "물을 것도 없이 멈추면 나갈 길이 없다"
        answers = {**_answer_all(out)}
        if "target" in answers:
            answers["target"] = "churn"
        if "future_cols" in answers:
            answers["future_cols"] = ["close_code"]
        out = await agent(_reply(out, answers, topic={"pick": 1} if d.get("waiting_topic") else None))
    assert out.current_gate is None and out.error is None
    assert calls["n"] <= after, "시간이 다 된 뒤에는 한 번도 부르지 않는다"


@pytest.mark.parametrize(
    ("typed", "first"), [("해지할 고객을 미리 찾기", "churn"), ("spend 값을 미리 알아내기", "spend")]
)
async def test_a_topic_typed_after_the_time_is_up_is_settled_by_choosing_a_column(monkeypatch, put, typed, first):  # noqa: F811
    """AI 가 못 읽는다고 같은 글을 다시 적게 하면 끝나지 않는다 — 열을 보기로 내고, 고르면 그 열로 끝까지 간다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], late=("close_code",), pick_topic=False)
    calls = _runs_out(monkeypatch, 99)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    for _ in range(4):
        if saved_diagnosis(out).get("waiting_topic"):
            break
        out = await agent(_reply(out, _answer_all(out)))
    calls["n"] = 99
    out = await agent(_reply(out, {}, topic={"text": typed}))
    d = saved_diagnosis(out)
    assert d["topic_problem"]["choose"] and "5분" in d["topic_problem"]["why"]
    assert (d["topics"][0]["target"], d["topics"][0]["title"]) == (first, typed)
    out = await agent(_reply(out, {}, topic={"pick": 1}))
    for _ in range(3):
        if out.current_gate is None:
            break
        out = await agent(_reply(out, _answer_all(out)))
    assert out.current_gate is None and out.target_column == first and out.user_intent == typed


async def test_a_diagnosis_the_ai_never_looked_at_is_not_a_pass(monkeypatch, put):  # noqa: F811
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], pick_topic=False)
    _runs_out(monkeypatch, 0)
    df = _frame().drop(columns=["close_code", "customer_name"])
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    for _ in range(4):
        d = saved_diagnosis(out)
        if d.get("waiting_topic"):
            break
        out = await agent(_reply(out, {**_answer_all(out), "target": "churn"}))
    assert d["verdict"]["level"] == "caution" and any("조사하지 못했습니다" in x for x in d["verdict"]["reasons"])


async def test_a_note_the_ai_never_read_is_not_written_down_as_read(monkeypatch, put):  # noqa: F811
    import agents.data_diagnosis.data_diagnosis_agent as stage
    from tools.person_notes import PersonNotes

    agent, _ = _agent(monkeypatch, [LOOK, FINISH], pick_topic=False)
    _runs_out(monkeypatch, 0)
    monkeypatch.setattr(stage, "load_notes", lambda job: PersonNotes("요금은 천 원 단위입니다", "", 5))
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    said = json.dumps(saved_diagnosis(out)["findings"], ensure_ascii=False)
    assert "다시 읽지 못했습니다" in said


async def test_a_right_guess_about_the_data_is_not_worked_out_again(monkeypatch, put):  # noqa: F811
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"lfp": rng.integers(0, 2, 400), "k5": rng.integers(0, 3, 400), "wc": rng.integers(0, 2, 400),
                       "lwg": rng.normal(1, 0.5, 400).round(3), "inc": rng.normal(20, 9, 400).round(2)})  # fmt: skip
    about = {"domain": "노동", "what": "기혼 여성 노동 조사", "row": "사람", "who": None, "other": "유전자 임상 자료"}
    done = {**FINISH, "finish": {**FINISH["finish"], "target": "lfp"}}
    agent, _ = _agent(monkeypatch, [LOOK, done], target="lfp", about=about, meanings={})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    assert _open(out) == ["about_data"]
    agent.understanding.clear()
    out = await agent(_reply(out, {"about_data": "기혼 여성 노동 조사"}))
    assert not [x for x in agent.understanding if "[열]" in x], "맞는 짐작이면 열의 뜻을 다시 묻지 않는다"
    assert "about_data" not in _open(out) and saved_diagnosis(out)["understood"]["about"]["what"] == about["what"]


class _Late:
    """어림 시간은 다 됐지만 아직 멈추지는 않은 시계."""

    step = "S10"

    def past(self, seconds):
        return True

    def stopped(self):
        return True

    def note(self, *a):
        pass


@pytest.mark.parametrize(
    ("known", "goes_to_person"),
    [
        ({"meaning": "쉰 시간", "open": False, "was": {"meaning": "생산량"}}, True),  # 사람이 다른 뜻으로 고쳤다
        ({"meaning": "생산량", "open": True}, True),  # 아직 확인받지 못한 짐작
        ({"meaning": "쉰 시간", "open": False, "was": {"meaning": "쉰 시간"}}, False),  # 짐작이 맞다고 했다
    ],
)
async def test_value_questions_on_a_new_meaning_are_not_closed_by_the_clock(known, goes_to_person):
    q = {"id": "code:rest=0", "for_person": "", "kind": "choice", "safe": "unknown", "by_target": False, "phase": 5,
         "options": [{"value": "missing", "label": "재지 않음"}, {"value": "real", "label": "실제 값"}], "changes": (),
         "backed": False, "title": "0 은 무엇인가요", "why": "", "blocking": True}  # fmt: skip
    report = {"target": {"name": "y"}, "understood": {"columns": {"rest": known}}, "columns": [], "plan": {}}
    out = await decide(None, report, [q], None, "", clock=_Late())
    assert (out["code:rest=0"]["value"] is None) is goes_to_person


def _ledger(df, target, **kw):
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    return diagnose(table, info, target=target, **kw)


def _cell(r, p, col=None):
    return next(c for c in r["ledger"]["cells"] if c["p"] == p and c["col"] == col)


def _meters(n=900):
    """계량기마다 한 번 단 날과, 다달이 읽은 날."""
    rng = np.random.default_rng(5)
    meter = rng.integers(0, 90, n)
    put_on = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 2000, 90), unit="D")
    read = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    use = rng.normal(100, 20, n).round(1)
    return pd.DataFrame({"meter": [f"M{m:03d}" for m in meter], "d1": put_on[meter].strftime("%Y-%m-%d"),
                         "d2": read.strftime("%Y-%m-%d"), "use": use,
                         "leak_30d": (use + rng.normal(0, 20, n) > 115).astype(int)})  # fmt: skip


def test_a_date_fixed_per_thing_is_not_when_the_row_happened():
    columns = [{"name": "meter", "role": "id", "kind": "category"}, {"name": "d1", "kind": "date", "role": "date"},
               {"name": "d2", "kind": "date", "role": "date"}]  # fmt: skip
    df = _meters()
    df[["d1", "d2"]] = df[["d1", "d2"]].apply(pd.to_datetime)
    plan = {}
    out = cl.conclude_time_column(df, columns, plan, {}, [])  # 이름은 아무 말도 하지 않는다 — 값으로 가린다
    assert out["column"] == plan["time_column"] == "d2" and "d1" in out["why"]


@pytest.mark.parametrize(
    ("names", "guesses", "picked"),
    [
        (("설치일", "검침일"), {}, "검침일"),
        (("d1", "d2"), {"d1": "계량기 설치 날짜"}, "d2"),
        (
            ("점검일", "보고일"),
            {"점검일": "설치된 승강기를 점검한 날짜"},
            "점검일",
        ),  # 이름이 말해 주면 뜻 글은 보지 않는다
        (("출고일", "입금일"), {}, "출고일"),
        (("install_date", "last_active_date"), {}, "install_date"),
        (("출생신고일", "발급일"), {}, "출생신고일"),
        (("birth_date", "visit_date"), {}, "visit_date"),
        (("가입일", "해지일"), {}, "가입일"),  # 관계가 시작된 날은 행의 때다
        (("설치일", "고장일"), {}, "설치일"),  # 남는 날짜가 결과 뒤의 것뿐이면 바꾸지 않는다
    ],
)
def test_the_row_time_is_chosen_by_what_the_dates_mean(names, guesses, picked):
    n = 300
    first = pd.date_range("2020-01-01", periods=n, freq="D")
    df = pd.DataFrame({names[0]: first, names[1]: first + pd.Timedelta(days=400)})
    columns = [{"name": c, "kind": "date", "role": "date"} for c in names]
    assert cl.conclude_time_column(df, columns, {}, {}, [], guesses)["column"] == picked


def test_a_date_that_values_cannot_settle_is_asked_with_a_guess():
    """설치일이 행의 때인지 대상의 성질인지는 값으로 가릴 수 없다 — 짐작을 보이고, 고른 답을 따른다."""
    n = 400
    rng = np.random.default_rng(3)
    first = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D")
    later = first + pd.to_timedelta(rng.integers(30, 900, n), unit="D")
    df = pd.DataFrame({"설치일": first, "점검일": later, "압력": rng.normal(5, 1, n).round(2),
                       "불량": rng.integers(0, 2, n)}).astype({"설치일": str, "점검일": str})  # fmt: skip
    table, info = read_table(df.to_csv(index=False).encode(), "csv")

    def run(answers):
        return diagnose(table, info, target="불량", answers={"target": "불량", **answers}, ask_when=True)

    q = next(q for q in run({})["questions"] if q["id"] == "row_date")
    assert q["blocking"] and q["for_person"] and q["options"][0]["value"] == "점검일" and "맞습니까" in q["title"]
    done = run({"row_date": "설치일"})
    assert done["plan"]["time_column"] == "설치일"
    cell = _cell(done, "time_column", None)
    assert (cell["v"], cell["by"]) == ("ok", "person")


@pytest.mark.parametrize("after", [1, 2])
async def test_a_note_read_only_in_part_is_said_so(monkeypatch, put, after):  # noqa: F811
    """글을 한 번은 읽었지만 열의 뜻을 묻기 전에 시간이 끝났다 — 다 반영한 것처럼 넘기지 않는다."""
    import agents.data_diagnosis.data_diagnosis_agent as stage
    from tools.person_notes import PersonNotes

    agent, _ = _agent(monkeypatch, [LOOK, FINISH], pick_topic=False)
    calls = _runs_out(monkeypatch, after)
    note = PersonNotes("요금은 천 원 단위입니다", "", 5)
    monkeypatch.setattr(stage, "load_notes", lambda job: note if calls["n"] >= after - 1 else PersonNotes())
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    columns = d["understood"]["columns"].values()
    if any(c.get("why") == time_plan.OUT_OF_TIME for c in columns):
        assert "5분을 다 써서" in json.dumps(d["findings"], ensure_ascii=False)


def test_a_caution_also_says_the_table_was_not_looked_into():
    from agents.data_diagnosis.data_diagnosis_agent import _raise_to_caution

    for level, reasons in (("pass", ["까닭"]), ("caution", ["까닭"]), ("hold", [])):
        report = {"verdict": {"level": level, "reasons": []}}
        _raise_to_caution(report, "까닭")
        _raise_to_caution(report, "까닭")
        assert report["verdict"]["reasons"] == reasons


@pytest.mark.parametrize(
    ("title", "among"),
    [("돈을 늦게 낼지 미리 알기", "churn"), ("연체 여부 미리 알기", "late_pay"), ("late pay 예측", "late_pay")],
)
def test_the_choices_for_a_topic_are_close_to_what_was_typed(title, among):
    from agents.data_diagnosis.topic_choice import columns_to_choose

    names = ["age", "gender", "region", "late_pay", "churn"]
    meanings = {"late_pay": {"meaning": "요금 연체 여부"}, "age": {"meaning": "나이"}}
    report = {"plan": {"target": "churn"}, "target_options": names, "columns": [{"name": c} for c in names],
              "understood": {"columns": meanings}}  # fmt: skip
    picked = columns_to_choose(title, report)
    assert picked[0] == among and "churn" in picked and len(picked) <= 4


@pytest.mark.parametrize("meaning", ["반추 횟수 또는 시간", "되새김한 시간(분)", "하루 이용 건수"])
def test_an_answer_about_a_value_survives_learning_what_the_column_means(meaning):
    """'0 은 재지 않음'이라고 답한 뒤에 뜻을 확인하면, 뜻으로는 0 이 있을 만해 질문이 사라지고 답도 버려졌다."""
    rng = np.random.default_rng(6)
    rest = rng.normal(400, 40, 800).round(0)
    rest[rng.choice(800, 40, replace=False)] = 0
    df = pd.DataFrame({"rst": rest, "age": rng.integers(20, 70, 800), "y": rng.integers(0, 2, 800)})
    table, info = read_table(df.to_csv(index=False).encode(), "csv")

    def run(answers):
        return diagnose(table, info, target="y", answers={"target": "y", **answers}, ask_when=True)

    assert any(q["id"] == "code:rst=0" for q in run({})["questions"])
    r = run({"code:rst=0": "missing", "meaning:rst": meaning})
    assert r["plan"]["missing_codes"] == {"rst": [0.0]} and r["answers"]["code:rst=0"] == "missing"


def test_an_answer_that_no_longer_fits_is_not_dropped_silently():
    df = pd.DataFrame({"a": np.arange(300) % 7 + 1.5, "y": np.arange(300) % 2})
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    r = diagnose(table, info, target="y", answers={"target": "y", "range:a": "missing"}, ask_when=True)
    assert r["answers"]["range:a"] == "missing" and any(f["code"] == "answer_lost" for f in r["findings"])


def test_amounts_whose_last_digits_show_the_unit_are_asked():
    """원으로 적은 금액은 모두 만 단위인데 작은 무리만 그렇지 않으면, 두 무리가 가까워도 단위의 흔적이다."""
    asked = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        won = np.exp(rng.normal(np.log(33_600_000), 0.8, 2700)).clip(1e6).round(-4)
        man = np.exp(rng.normal(np.log(2_920), 0.8, 670)).clip(100, 60_000).round(-1)
        asked += find_unit_mix(_counted(np.concatenate([won, man]))) is not None
    assert asked >= 36


def test_groups_of_different_sizes_are_not_taken_for_mixed_units():
    asked = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        times = np.exp(rng.uniform(np.log(5), np.log(2000)))
        two = [np.exp(rng.normal(np.log(m), 0.4, k)).round(1) for m, k in ((100, 700), (100 * times, 200))]
        asked += find_unit_mix(_counted(np.concatenate(two))) is not None
    assert asked <= 15, "크기가 다른 두 무리에 자꾸 묻지 않는다"


def test_an_undecided_value_question_is_not_written_down_as_fine():
    """사람이 뜻을 적어 화면 이름이 바뀐 열도 제 칸을 찾고, 정하지 못한 것은 '문제없음'이 아니다."""
    rng = np.random.default_rng(6)
    rest = rng.normal(400, 40, 800).round(0)
    rest[rng.choice(800, 40, replace=False)] = 0
    df = pd.DataFrame({"rst": rest, "age": rng.integers(20, 70, 800), "y": rng.integers(0, 2, 800)})
    done = {"code:rst=0": {"value": "unknown", "why": time_plan.OUT_OF_TIME, "filled": "time"}}
    r = _ledger(df, "y", answers={"meaning:rst": "쉰 시간"}, decided=done)
    assert any(q["id"] == "code:rst=0" and q["answer"] == "unknown" for q in r["questions"])
    cell = _cell(r, "hidden_missing", "rst")
    assert cell["v"] == "unknown" and cell["by"] in ("time_cut", "assumed")


def test_a_column_only_the_ai_skimmed_is_not_a_calculated_role():
    r = _ledger(_meters(), "leak_30d")
    done = cl.settle(r["ledger"], meanings={}, scan={"use": ("before", "")}, time_cut_steps=[], skipped_steps=[])
    role = next(c for c in done["cells"] if c["p"] == "role" and c["col"] == "use")
    assert role["by"] == "ai_scan" and not cl.check_complete(done, list(_meters().columns))


def _counted(values):
    return count_values(pd.Series(np.asarray(values, float)))


def test_far_apart_groups_are_asked_even_when_the_middle_is_a_little_off():
    asked = false = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        won = np.exp(rng.normal(np.log(30_000_000), 0.6, 900)).round(-4)
        man = np.exp(rng.normal(np.log(3_000 * 1.1), 0.6, 150)).round(0)  # 만 원으로 적은 150건, 가운데가 10% 어긋난다
        mixed = find_unit_mix(_counted([*won, *man]))
        asked += bool(mixed) and mixed["times"] == 10_000
        false += find_unit_mix(_counted(np.exp(rng.normal(8, 1.0, 900)).round(1))) is not None
    assert asked >= 54 and false == 0, "한 무리뿐인 값에는 묻지 않는다"


@pytest.mark.parametrize("tail", ["", "은", "가", "에게", "씨는", "에게는", "께서", "까지", "이라고", "입니다", "한테"])
def test_hidden_target_values_stay_hidden_with_particles(tail):
    from pipelines.tabular_ml.diagnosis.diagnose_table import _hide_target_values

    class Report:
        questions = [{"title": f"Smithson{tail} 맞나요", "options": []}]
        findings, assumptions, holds = [{"text": f"Smithson{tail} 3건"}], [], []

    class Table:
        by_name = {"who": {"issues": []}}

    _hide_target_values(Report, Table, None, "who", ["Smithson"])
    assert "Smithson" not in json.dumps([Report.questions, Report.findings], ensure_ascii=False)


@pytest.mark.parametrize(
    ("name", "meaning", "clear"),
    [
        ("kitchen_temperature_c", "주방 온도", True),
        ("soup_volume_ml", "국의 부피", True),
        ("습도_h", "공기 중 습도", True),
        ("습도", "보험료", False),  # 이름과 짐작이 한 낱말도 겹치지 않는다
        ("신장", "신장 기능 수치", False),  # 키 · 콩팥
        ("수입금액", "해외에서 들여온 금액", False),
        ("상태", "설비 상태", False),
        ("discharge_date", "퇴원일", False),
        ("cat_no", "고양이 번호", False),
        ("승객수", "탄 승객의 수", True),
        ("고객연령", "고객의 나이", True),
        ("고객등급", "고객의 나이", False),  # 한 낱말만 겹치는 다른 값
        ("배송비용", "배송에 걸린 날 수", False),
        ("평균온도", "평균 습도", False),
        ("출고수량", "입고 수량", False),
        ("매출증가율", "매출 금액", False),
        ("대기시간", "공기 측정 시간", False),
        ("대기시간", "대기 시간 (분)", True),
        ("운행층수", "승강기가 운행하는 층의 수", True),
        ("temp_c", "온도", False),  # 줄임말 뒤의 한 글자는 단위인지 알 수 없다
        ("cons_kwh", "소비 전력", False),
        ("cond", "상태", False),
        ("평잔", "평균 잔액", False),
        ("소가", "소송 금액", False),
        ("총수", "모두 더한 수", False),
        ("전일비", "전날과의 차이", False),
        ("load", "무게", False),
    ],
)
def test_fully_written_names_are_clear_and_short_ones_are_not(name, meaning, clear):
    assert name_tells(name, meaning) is clear


MEANINGS = ("가입한 개월 수", "지난해와 견준 증감", "반추 횟수 또는 시간", "하루 이용 건수", "남은 포인트", "온도 차이")


@pytest.mark.parametrize("meaning", MEANINGS)
@pytest.mark.parametrize(("qid", "odd"), [("code:rst=0", 0), ("code:rst=9999", 9999), ("code:rst=-9", -9)])
def test_an_answer_is_asked_again_when_the_meaning_is_corrected_later(qid, odd, meaning):
    """앞 차례에 '빈 값으로'라고 답하고, 다음 차례에 뜻을 고쳐 적었다 — 답을 말없이 버리지도 몰래 쓰지도 않는다."""
    rng = np.random.default_rng(6)
    rest = rng.normal(400, 40, 800).round(0)
    rest[rng.choice(800, 40, replace=False)] = odd
    df = pd.DataFrame({"rst": rest, "age": rng.integers(20, 70, 800), "y": rng.integers(0, 2, 800)})
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    first = diagnose(table, info, target="y", answers={"target": "y", qid: "missing"}, ask_when=True)
    assert first["plan"]["missing_codes"] == {"rst": [float(odd)]}
    previous = {**first, "understood": {"columns": {"rst": {"meaning": "반추 시간", "state": "guess"}}}}

    answers, _, _ = merge_answers(_answered({"meaning:rst": meaning}), previous)
    again = to_ask_again(previous, answers)
    assert qid not in answers and again == {qid: "missing"}
    second = diagnose(table, info, target="y", answers=answers, ask_when=True, ask_again=again)
    asked = {q["id"]: q for q in second["questions"]}
    assert (
        asked[qid]["answer"] is None and asked[qid]["blocking"] and asked[qid]["for_person"]
    )  # AI 가 대신 닫지 못한다
    assert "뜻을 고쳐" in asked[qid]["why"] and second["plan"]["missing_codes"] == {}

    # 다른 것만 답하면 계속 들고 있고, 다시 답하면 그대로 쓴다
    previous = {**second, "understood": previous["understood"]}
    waiting, _, _ = merge_answers(_answered({"future_cols": ["__none__"]}), previous)
    assert to_ask_again(previous, waiting) == {qid: "missing"}
    done, _, _ = merge_answers(_answered({qid: "missing"}), previous)
    third = diagnose(table, info, target="y", answers=done, ask_when=True, ask_again=to_ask_again(previous, done))
    assert third["plan"]["missing_codes"] == {"rst": [float(odd)]} and third["ask_again"] == {}


def test_an_answer_that_cannot_be_asked_again_is_told():
    df = pd.DataFrame({"a": np.arange(300) % 7 + 1.5, "y": np.arange(300) % 2})
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    r = diagnose(table, info, target="y", answers={"target": "y"}, ask_when=True, ask_again={"range:a": "missing"})
    assert any(f["code"] == "answer_lost" for f in r["findings"]) and r["ask_again"] == {"range:a": "missing"}
    assert "range:a" not in r["answers"]  # 반영하지 못했다고 알린 답이 다음 차례에 몰래 쓰이지 않는다


def _answered(answers):
    return PipelineState(
        job_id="t", file_id="f", category="tabular", target_column="y",
        gate_responses={"G1": {"user_choice": {"answers": answers}}},
    )  # fmt: skip


def _purity():
    """맞힐 값(순도)은 78 이상인데 재지 못한 날은 0 으로 적었다."""
    rng = np.random.default_rng(3)
    purity = rng.normal(90, 3, 900).clip(78.5, 99).round(1)
    purity[rng.choice(900, 40, replace=False)] = 0
    return pd.DataFrame(
        {"wet": rng.normal(20, 4, 900).round(1), "speed": rng.normal(2, 0.3, 900).round(2), "pur": purity}
    )


@pytest.mark.parametrize("said", ["real", "missing", "unknown"])
@pytest.mark.parametrize("filled", [None, "time", "tie", "unknowable"])
def test_a_lonely_zero_is_never_closed_by_the_ai_alone(said, filled):
    r = diagnose(_purity(), {}, target="pur", ask_when=True)
    q = next(q for q in r["questions"] if q["id"] == "code:pur=0")
    said = {q["id"]: {"value": said, "why": "분포 차이가 크지 않다", **({"filled": filled} if filled else {})}}
    assert _guard(said, [q], r)[q["id"]]["value"] is None


@pytest.mark.parametrize("filled", ["time", "tie", "unknowable"])
def test_mixed_units_are_not_left_as_unknown_without_asking(filled):
    rng = np.random.default_rng(4)
    tall = np.r_[rng.normal(170, 8, 940).round(1), rng.normal(1.70, 0.08, 60).round(2)]
    df = pd.DataFrame({"tall": tall, "x": rng.normal(size=1000), "y": rng.integers(0, 2, 1000)})
    r = diagnose(df, {}, target="y", ask_when=True)
    q = next(q for q in r["questions"] if q["id"] == "scale:tall")
    out = _guard({q["id"]: {"value": q["safe"], "why": "", "filled": filled}}, [q], r)
    assert out[q["id"]]["value"] is None


def _matrix(n=40, seed=0):
    rng = np.random.default_rng(seed)
    at = rng.uniform(0, 100, (n, 2))
    far = np.sqrt(((at[:, None] - at[None]) ** 2).sum(-1)).round(1)
    names = [f"마을{i}" for i in range(n)]
    return pd.DataFrame(far, columns=names), names


def test_tables_of_pairs_are_refused_with_the_reason():
    far, names = _matrix()
    named = far.assign(이름=names)[["이름", *names]]
    half = named.copy()
    half[names] = half[names].where(np.triu(np.ones(far.shape, bool)))  # 위쪽만 적은 거리표
    one_way = named.copy()
    one_way[names] = np.random.default_rng(1).integers(0, 50, far.shape)  # 가는 수와 오는 수가 다르다
    like = pd.DataFrame(np.corrcoef(np.random.default_rng(2).normal(size=(35, 90))).round(3))
    like.columns = [f"v{i}" for i in range(35)]
    for table in (named, half, one_way, far, like):
        r = diagnose(table, {})
        assert r["verdict"]["level"] == "reject" and r["verdict"]["back_to"] == "upload"
        assert any(f["code"] == "pair_matrix" for f in r["findings"])


def test_ordinary_tables_are_not_taken_for_pairs():
    rng = np.random.default_rng(5)
    square = pd.DataFrame(rng.normal(size=(40, 40)), columns=[f"x{i}" for i in range(40)])  # 행과 열 수만 같다
    months = pd.DataFrame(
        {"월": [f"{m}월" for m in range(1, 13)] * 5, **{f"{m}월": rng.normal(size=60) for m in range(1, 6)}}
    )
    flags = pd.DataFrame(np.eye(40, dtype=int), columns=[f"x{i}" for i in range(40)])  # 종류를 0·1 로 펼친 표
    assert not any(is_pair_matrix(t) for t in (square, months, flags, _purity(), _meters()))


def test_strong_inputs_the_person_already_knows_do_not_lower_the_verdict():
    """맞힌 정도까지 보여 주고 물었을 때 '나중에 아는 열은 없다'고 답했으면, 잘 맞히는 열이 있어도 통과다."""
    rng = np.random.default_rng(7)
    size = rng.uniform(5, 60, 1500)  # 나이도 지름도 키를 잘 맞힌다 — 하나만 유난하지 않아 따로 묻지 않는 의심이다
    df = pd.DataFrame({
        "age_years": (size + rng.normal(0, 3, 1500)).round(0),
        "diameter_cm": (size / 2 + rng.normal(0, 1.5, 1500)).round(1),
        "soil_depth": rng.uniform(20, 90, 1500).round(0),
        "height_m": (0.4 * size + rng.normal(0, 1.2, 1500) + 20).round(1),
    })  # fmt: skip
    asked = diagnose(df, {}, target="height_m", ask_when=True)
    assert any(f["code"] == "leak_check" for f in asked["findings"])
    known = {"target": "height_m", "future_cols": ["__none__"]}
    r = diagnose(df, {}, target="height_m", answers=known, ask_when=True)
    assert "age_years" not in str(r["verdict"]["reasons"])
    cell = _cell(r, "known_at_prediction", "age_years")
    assert (cell["v"], cell["by"]) == ("ok", "person")
    by_ai = {"future_cols": {"value": ["__none__"], "why": "모두 미리 압니다"}}  # AI 의 말만으로는 풀지 않는다
    r = diagnose(df, {}, target="height_m", answers={"target": "height_m"}, decided=by_ai, ask_when=True)
    assert r["verdict"]["level"] == "caution" and "age_years" in str(r["verdict"]["reasons"])


def _stations(rows, seed=0):
    """역마다 다른 역까지의 거리와 특징, 맞힐 값(승객수)이 함께 있는 표 — 분석할 수 있다."""
    far, names = _matrix(rows, seed)
    rng = np.random.default_rng(seed)
    return far.assign(이름=names, 승강장=rng.integers(1, 9, rows), 승객수=rng.integers(100, 9000, rows))


def test_analysable_tables_that_resemble_pairs_are_never_refused():
    rng = np.random.default_rng(9)
    items = ["사과", "배", "감", "귤", "자두", "포도"]
    notes = pd.DataFrame(rng.integers(0, 50, (900, 6)), columns=items)  # 앞 열에 항목 이름이 몇 개만 적힌 표
    notes.insert(0, "메모", [*items, *[None] * 894])
    spread = pd.DataFrame(np.eye(6, dtype=int)[rng.integers(0, 6, 600)], columns=items)  # 종류를 0·1 로 펼친 표
    spread.insert(0, "구분", [*items, *[None] * 594])
    survey = pd.DataFrame(
        rng.integers(1, 6, (48, 48)), columns=[str(i) for i in range(1, 49)]
    )  # 응답자 1~48 × 문항 1~48
    survey.insert(0, "응답자", range(1, 49))
    for table in (notes, spread, survey, _stations(60)):
        assert not is_pair_matrix(table)
        assert all(f["code"] != "pair_matrix" for f in diagnose(table, {})["findings"])
    far, names = _matrix()
    assert is_pair_matrix(far.assign(이름=names, 번호=range(1, 41))[["번호", "이름", *names]])  # 번호 열은 쓸 것이 없다


@pytest.mark.parametrize("odd", [99.9, -200.0, 88.0])
def test_any_lonely_value_the_calculation_points_at_is_not_closed_by_the_ai(odd):
    rng = np.random.default_rng(2)
    heat = rng.normal(36.5, 0.4, 900).round(1)
    heat[rng.choice(900, 30, replace=False)] = odd
    r = diagnose(pd.DataFrame({"m1": heat, "y": rng.integers(0, 2, 900)}), {}, target="y", ask_when=True)
    asked = [q for q in r["questions"] if q["id"].startswith("code:m1")]
    assert asked and _guard({asked[0]["id"]: {"value": "real", "why": "x"}}, asked, r)[asked[0]["id"]]["value"] is None


def test_only_what_the_person_saw_for_this_target_counts_as_confirmed():
    names = [f"c{i}" for i in range(20)]
    q = {"id": "future_cols", "by": "person", "answer": ["__none__"],
         "options": [{"value": "__none__"}, *({"value": c} for c in names)]}  # fmt: skip
    assert cl.seen_as_known(q) == names[:12]  # 화면이 접어 둔 열은 보지 못했을 수 있다
    q["options"] = q["options"][:10]
    assert cl.seen_as_known(q) == names[:9]
    assert cl.seen_as_known({**q, "answer": ["c1"]}) == [c for c in names[:9] if c != "c1"]
    assert not cl.seen_as_known({**q, "carried": True}) and not cl.seen_as_known({**q, "by": "ai"})


def test_a_target_in_front_of_unnamed_pairs_or_repeated_serial_codes_is_not_refused():
    """맨 앞 열이 맞힐 값이거나, 차례로 붙인 부호가 우연히 같을 뿐인 표는 거절하지 않는다."""
    rng = np.random.default_rng(4)
    far, names = _matrix(60)
    pairs = far[names].set_axis([f"거리{i}" for i in range(60)], axis=1)
    for front in (rng.integers(0, 2, 60), rng.integers(100, 9000, 60)):
        table = pairs.copy()
        table.insert(0, "결과", front)
        assert not is_pair_matrix(table)
    codes = [f"P{i}" for i in range(1, 61)]
    score = pd.DataFrame(rng.integers(0, 2, (60, 60)), columns=codes)  # 참가자 P1~P60 × 문제 P1~P60
    score.insert(0, "참가자", codes)
    assert not is_pair_matrix(score)
    same = pd.DataFrame(far[names].to_numpy(), columns=codes)  # 부호로 적었어도 진짜 거리표는 거절한다
    same.insert(0, "지점", codes)
    assert is_pair_matrix(same)
    assert is_pair_matrix(pairs.assign(번호=range(1, 61))[["번호", *pairs.columns]])


def test_zero_in_air_and_weight_columns_is_still_doubted():
    """기다림 · 배송비의 0 은 당연하지만, 이름이 비슷한 공기 · 무게의 0 까지 당연하다고 보지 않는다."""
    from pipelines.tabular_ml.diagnosis.column_names import named_like
    from pipelines.tabular_ml.diagnosis.value_checks import _ZERO_IS_FINE

    for name in ("대기압", "대기온도", "대기오염농도", "대기_오염", "대기분진", "shipping_weight", "waist"):
        assert not named_like(_ZERO_IS_FINE, name), name
    for name in ("대기시간", "대기 일수", "대기_분", "대기인원", "배송비", "wait_time", "waiting_min", "shipping_cost"):
        assert named_like(_ZERO_IS_FINE, name), name
