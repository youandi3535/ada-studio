"""1단계 데이터 진단 에이전트 — 멈춤 · 답 · 재판정 · 통과 · 타깃 변경."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ada.core.state import PipelineState
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from agents.handlers.table_and_chart_io import load_dataframe_from_state

JOB = "00000000-0000-0000-0000-0000000000d1"


@pytest.fixture(autouse=True)
def _no_redis(monkeypatch):
    """화면 표시용 Redis 는 쓰지 않는다."""
    import orchestrator.runner as runner

    def off():
        raise ConnectionError("redis off")

    monkeypatch.setattr(runner, "get_redis", off)


def _frame(n=900):
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=n), rng.normal(size=n)
    churn = (a + b + rng.normal(0, 1, n) > 0).astype(int)
    return pd.DataFrame(
        {
            "customer_name": [f"김{'가나다라마바사아자차'[i % 10]}{'수호민지'[i % 4]}" for i in range(n)],
            "tenure": (a * 10 + 40).round(1),
            "fee": (b * 5 + 60).round(2),
            "spend": (a * 30 + b * 12 + rng.normal(0, 10, n) + 300).round(1),
            "close_code": np.where(churn == 1, "C9", "C0"),
            "churn": churn,
        }
    )


@pytest.fixture
def put():
    from tools.file_store import get_store

    def _put(body: bytes, name: str = "data.csv") -> str:
        fid = f"f{abs(hash(body)) % 10**10}"
        path = get_store().root / "uploads" / fid / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return fid

    return _put


def _state(fid, **kw):
    return PipelineState(job_id=JOB, file_id=fid, category="pending", **kw)


def _agent(monkeypatch, replies=None):
    """replies=None 이면 LLM 이 연결되지 않은 상태."""
    agent = DataDiagnosisAgent()
    prompts: list[str] = []
    queue = list(replies or [])

    async def fake(self, **kw):
        if replies is None:
            raise RuntimeError("no llm")
        prompts.append(kw["system_prompt"] + kw["user_prompt"])
        return json.dumps(queue.pop(0), ensure_ascii=False)

    monkeypatch.setattr(DataDiagnosisAgent, "_call_llm", fake)
    return agent, prompts


def _reply(state, answers):
    """runner._resume 이 하는 일 — 답을 넣고 처음부터 다시 실행한다."""
    response = {**state.gate_responses.get("G1", {}), "user_choice": {"answers": answers}}
    return state.with_update(gate_responses={**state.gate_responses, "G1": response}, current_gate=None)


async def _start(agent, state, target="unknown"):
    """처음 실행. 예측할 열을 조사 전에 물으면 '모르겠습니다'(AI 가 권한다)로 답하고 조사까지 간다."""
    out = await agent(state)
    if saved_diagnosis(out).get("before_ai"):
        out = await agent(_reply(out, {**_answer_all(out), "target": target}))
    return out


LOOK = {"thought": "열부터 본다", "actions": [{"tool": "look_at_columns", "args": {"names": ["tenure", "churn"]}}]}


def _look(*names):
    return {"thought": "열부터 본다", "actions": [{"tool": "look_at_columns", "args": {"names": list(names)}}]}


FINISH = {
    "thought": "확인 끝",
    "finish": {
        "domain": "통신",
        "summary": "고객별 해지 기록",
        "row_meaning": "고객 한 명",
        "target": "churn",
        "target_reason": "해지 여부",
        "late_columns": [],
        "column_meanings": {"tenure": "가입 기간", "fee": "요금"},
        "unsure_columns": [],
        "past_cases": ["없는 번호"],
    },
}


async def test_first_run_always_stops_for_the_person(monkeypatch, put):
    agent, prompts = _agent(
        monkeypatch,
        [
            {"thought": "타깃부터", "actions": [{"tool": "check_target", "args": {"name": "churn"}}]},
            {"thought": "의심", "actions": [
                {"tool": "look_at_columns", "args": {"names": ["customer_name", "close_code"]}},
                {"tool": "add_caution", "args": {"text": "해지 뒤에 적히는 값", "columns": ["close_code"]}},
            ]},
            FINISH,
        ],
    )  # fmt: skip
    df = _frame()
    out = await _start(agent, _state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.error is None and out.current_gate == "G1"
    assert d["verdict"]["level"] == "hold" and any(q["id"] == "leak:close_code" for q in d["questions"])
    assert d["agent"]["status"] == "done" and len(d["agent"]["steps"]) == 3
    assert d["agent"]["report"]["domain"] == "통신" and d["agent"]["past_cases"] == []
    assert any("해지 뒤에" in f["text"] for f in d["findings"])
    assert out.data_profile is None  # 확정 전에는 다음 단계로 넘길 자료를 만들지 않는다
    json.dumps(out.model_dump(), default=str)
    # 개인정보는 LLM 에도, 저장되는 진단 결과에도 나오지 않는다
    for name in df["customer_name"].unique():
        assert not any(name in p for p in prompts)
        assert name not in json.dumps(d, ensure_ascii=False)


async def test_without_llm_it_still_judges_and_says_so(monkeypatch, put):
    agent, _ = _agent(monkeypatch)
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())), target="churn")
    d = saved_diagnosis(out)
    assert d["agent"]["status"] == "offline" and out.current_gate == "G1"
    assert d["target"]["name"] == "churn"


def _answer_all(out):
    d = saved_diagnosis(out)
    return {
        q["id"]: next(o["value"] for o in q["options"] if o["value"] != "unknown")
        for q in d["questions"]
        if q["blocking"] and q["answer"] is None
    }


async def test_stage_two_is_closed_until_the_agent_has_looked(monkeypatch, put):
    """AI 연결이 안 되면 사람이 다 답해도 넘어가지 않고, 연결되면 조사부터 한 뒤 사람에게 보여 준다."""
    agent, _ = _agent(monkeypatch)
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())), target="churn")
    for _ in range(2):
        out = await agent(_reply(out, _answer_all(out)))
        d = saved_diagnosis(out)
        assert out.current_gate == "G1" and out.data_profile is None
        assert d["verdict"]["level"] == "hold" and any("AI 진단" in r for r in d["verdict"]["reasons"])
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_reply(out, {}))
    assert len(prompts) == 2 and out.current_gate == "G1"  # 처음 조사한 결과는 사람이 본다
    assert saved_diagnosis(out)["verdict"]["level"] != "hold"
    out = await agent(_reply(out, {}))
    assert out.current_gate is None and out.next_agent == "gate_direction" and len(prompts) == 2


async def test_a_broken_investigation_does_not_count_as_a_diagnosis(monkeypatch, put):
    """조사가 중간에 끊기면 진단으로 치지 않는다."""
    look = {"thought": "타깃부터", "actions": [{"tool": "check_target", "args": {"name": "churn"}}]}
    agent, _ = _agent(monkeypatch, [look])  # 두 번째 차례부터 답이 없다
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    assert saved_diagnosis(out)["agent"]["status"] == "failed"
    out = await agent(_reply(out, _answer_all(out)))
    assert out.current_gate == "G1" and saved_diagnosis(out)["verdict"]["level"] == "hold"


async def test_new_target_needs_its_own_investigation(monkeypatch, put):
    """통과한 뒤 예측할 열을 바꿨는데 AI 연결이 끊겼으면, 앞 타깃의 조사로 대신하지 않는다."""
    _, _, out = await _passed(monkeypatch, put)
    offline, _ = _agent(monkeypatch)
    out = await offline(out.with_update(target_column="spend"))
    d = saved_diagnosis(out)
    assert out.current_gate == "G1" and d["target"]["name"] == "spend"
    assert d["verdict"]["level"] == "hold" and "close_code" in d["plan"]["exclude"]


async def test_using_every_turn_without_an_answer_does_not_count(monkeypatch, put):
    """차례를 다 썼어도 무슨 자료인지 답하지 못했으면 진단으로 치지 않는다."""
    lost = {"thought": "?", "actions": [{"tool": "없는 도구", "args": {}}]}
    agent, _ = _agent(monkeypatch, [lost] * 20)
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    out = await agent(_reply(out, _answer_all(out)))
    d = saved_diagnosis(out)
    assert d["agent"]["status"] == "failed" and d["verdict"]["level"] == "hold" and out.current_gate == "G1"


@pytest.mark.parametrize("old", [None, "offline", "failed"])
async def test_a_pass_from_before_this_rule_is_investigated_first(monkeypatch, put, old):
    """AI 없이 통과해 둔 옛 진단은 조사부터 다시 하고, 그 결과를 사람에게 보여 준다."""
    _, _, out = await _passed(monkeypatch, put)
    tabular = out.category_extras["tabular"]
    d = tabular["diagnosis"]
    d = {**d, "agent": {**d["agent"], "status": old} if old else None}
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(out.with_update(category_extras={"tabular": {**tabular, "diagnosis": d}}))
    assert len(prompts) == 2 and out.current_gate == "G1"
    assert (await agent(_reply(out, {}))).next_agent == "gate_direction"


async def test_reason_for_another_target_is_not_passed_on(monkeypatch, put):
    """사람이 정한 열과 다른 열을 AI 가 권하면, 그 근거를 다음 단계에 넘기지 않는다."""
    _, _, out = await _passed(monkeypatch, put)
    assert "해지 여부" in json.dumps(out.data_card, ensure_ascii=False, default=str)
    offline, _ = _agent(monkeypatch)
    out = await offline(out.with_update(target_column="spend"))
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])  # spend 로 정했는데도 churn 을 권한다
    out = await agent(_reply(out, _answer_all(out)))
    assert "이미 'spend'" in prompts[0]
    out = await agent(_reply(out, _answer_all(out)))
    assert out.current_gate is None and out.target_column == "spend", saved_diagnosis(out)["verdict"]
    assert "해지 여부" not in json.dumps(out.data_card, ensure_ascii=False, default=str)


async def _passed(monkeypatch, put):
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    answers = {"leak:close_code": "later"}
    answers |= {
        q["id"]: next(o["value"] for o in q["options"] if o["value"] != "unknown")
        for q in d["questions"]
        if q["blocking"] and q["answer"] is None and q["id"] not in answers
    }
    out = await agent(_reply(out, answers))
    return agent, prompts, out


async def test_answers_lead_to_pass_and_every_stage_reads_the_same_table(monkeypatch, put):
    _, prompts, out = await _passed(monkeypatch, put)
    assert out.error is None and out.current_gate is None, saved_diagnosis(out)["verdict"]
    assert out.category == "tabular_ml" and out.target_column == "churn" and out.task == "classification"
    assert len(prompts) == 2  # 답만 바뀌었으면 다시 조사하지 않고 다시 판정만 한다
    table = load_dataframe_from_state(out)
    assert not {"customer_name", "close_code"} & set(table.columns)
    assert set(out.data_profile["columns"]) == set(table.columns)
    assert out.validation["is_valid"] is True
    json.dumps(out.model_dump(), default=str)


async def test_passed_diagnosis_is_not_repeated(monkeypatch, put):
    agent, prompts, out = await _passed(monkeypatch, put)
    monkeypatch.setattr(
        "agents.data_diagnosis.data_diagnosis_agent.load_raw_table", lambda *a, **k: pytest.fail("다시 읽음")
    )
    again = PipelineState(**json.loads(json.dumps(out.model_dump(), default=str)))  # full_state 왕복
    again = await agent(again)
    assert again.error is None and again.current_gate is None and len(prompts) == 2


async def test_changing_target_in_stage_two_is_diagnosed_again(monkeypatch, put):
    agent, prompts, out = await _passed(monkeypatch, put)
    moved = {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}
    agent2, prompts2 = _agent(monkeypatch, [LOOK, moved])
    out2 = await agent2(out.with_update(target_column="spend"))
    d = saved_diagnosis(out2)
    assert len(prompts2) == 2 and "spend" in prompts2[0]
    assert d["plan"]["target"] == "spend" and d["target"]["type"] == "regression"
    if out2.current_gate is None:
        assert out2.task == "regression" and out2.target_column == "spend"


async def test_unreadable_file_is_a_refusal_not_an_error(monkeypatch, put):
    agent, _ = _agent(monkeypatch)
    out = await _start(agent, _state(put(b"\x00\x01\x02" * 200)))
    d = saved_diagnosis(out)
    assert out.error is None and out.current_gate == "G1" and d["verdict"]["level"] == "reject"
    assert d["findings"][0]["fix"]


async def test_new_target_is_investigated_even_after_a_stop(monkeypatch, put):
    """예측할 열을 바꾸면서 멈추는 답을 해도, 답을 고치면 새 열로 AI 가 다시 조사한다."""
    g = np.random.default_rng(3)
    df = _frame().drop(columns=["close_code", "customer_name"])
    df["grade"] = np.where(np.arange(900) < 2, "Z", g.choice(["A", "B", "C"], 900))  # Z 는 2건뿐이다
    other = {**FINISH, "finish": {**FINISH["finish"], "target": "grade"}}
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH, _look("grade"), other])
    out = await _start(agent, _state(put(df.to_csv(index=False).encode())))
    assert len(prompts) == 2
    out = await agent(_reply(out, {"target": "grade", "rare": "stop"}))
    assert saved_diagnosis(out)["stopped_by_answer"] and len(prompts) == 2
    out = await agent(_reply(out, {"rare": "drop"}))
    assert len(prompts) == 4 and "grade" in prompts[2] and saved_diagnosis(out)["plan"]["target"] == "grade"
    out = await agent(_reply(out, _answer_all(out)))
    assert out.current_gate is None and out.target_column == "grade" and len(prompts) == 4  # 한 번만 더 조사한다


async def test_unreadable_target_is_offered_as_numbers_before_the_ai(monkeypatch, put):
    g = np.random.default_rng(0)
    sales = g.integers(1000, 9000, 900).astype(object)
    sales[g.random(900) < 0.12] = "확인중"
    df = _frame().drop(columns=["close_code", "customer_name", "churn"]).assign(매출=sales)
    agent, prompts = _agent(monkeypatch, [])
    out = await agent(_state(put(df.to_csv(index=False).encode()), target_column="매출"))
    assert "number:매출" in _ids(out) and not prompts


async def test_unfit_table_is_refused_at_once_without_the_ai(monkeypatch, put):
    words = pd.Series(range(300)).map(lambda i: f"{i}번째 손님이 남긴 긴 이야기입니다. " * 4)
    unfit = {
        "few_rows": _frame().head(60),
        "no_target": pd.DataFrame({"a": [1] * 300, "b": ["x"] * 300}),
        "no_inputs": pd.DataFrame({"id": [f"K{i:05d}" for i in range(300)], "y": [0, 1] * 150}),
        "only_text": pd.DataFrame({"memo": words, "y": [0, 1] * 150}),
    }
    for code, df in unfit.items():
        agent, prompts = _agent(monkeypatch, [])
        out = await agent(_state(put(df.to_csv(index=False).encode())))
        d = saved_diagnosis(out)
        assert d["verdict"]["level"] == "reject" and d["verdict"]["reasons"] and not prompts, code
        assert code in [f["code"] for f in d["findings"] if f["level"] == "reject"], code
        assert out.current_gate == "G1" and out.error is None, code


async def test_person_choice_beats_agent_choice(monkeypatch, put):
    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode()), target_column="spend"))
    assert saved_diagnosis(out)["target"]["name"] == "spend"


async def test_missing_file_is_an_error():
    out = await DataDiagnosisAgent()(_state(""))
    assert out.error == "file_id 누락"


# ---------------------------------------------------------------------------
# 검토에서 나온 결함 — 다시 생기지 않게
# ---------------------------------------------------------------------------
async def test_oddly_shaped_final_answer_does_not_fail_the_job(monkeypatch, put):
    odd = {
        "thought": "끝",
        "finish": {
            "summary": "고객 기록",
            "target": ["churn"],
            "column_meanings": ["tenure"],
            "unsure_columns": [{"name": "fee", "reason": "모름"}],
            "past_cases": {"a": 1},
        },
    }
    agent, _ = _agent(monkeypatch, [LOOK, *[odd] * 10])
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.error is None and out.current_gate == "G1"
    assert d["agent"]["report"]["summary"] == "고객 기록" and d["agent"]["report"]["unsure_columns"] == []


async def test_numeric_personal_numbers_never_reach_the_llm(monkeypatch, put):
    df = _frame().drop(columns="customer_name")
    rng = np.random.default_rng(5)
    df["휴대폰"] = rng.integers(1_010_000_000, 1_099_999_999, len(df))  # 엑셀이 앞자리 0 을 떼어 낸 번호
    df["비고"] = [
        f"{80 + i % 19}{1 + i % 12:02d}{1 + i % 28:02d}{1 + i % 2}{i:06d}" for i in range(len(df))
    ]  # 주민번호
    look = [
        {"tool": "look_at_columns", "args": {"names": ["휴대폰", "비고"]}},
        {"tool": "compare", "args": {"a": "휴대폰", "b": "churn"}},
        {"tool": "check_leak", "args": {"column": "비고", "target": "churn"}},
        {"tool": "show_rows", "args": {"start": 0}},
    ]
    agent, prompts = _agent(monkeypatch, [{"thought": "본다", "actions": look}, FINISH])
    out = await _start(agent, _state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert set(d["pii"]) == {"휴대폰", "비고"} and len(prompts) == 2
    everything = " ".join(prompts) + json.dumps(d, ensure_ascii=False, default=str)
    for v in [*df["휴대폰"], *df["비고"]]:
        assert str(v) not in everything


async def test_column_the_person_removed_stays_removed_after_changing_target(monkeypatch, put):
    ask = {
        "tool": "ask_person",
        "args": {"column": "fee", "doubt": "wrong", "why": "0원"},
    }
    agent, _ = _agent(monkeypatch, [{"thought": "묻는다", "actions": [ask]}, FINISH])
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    moved = {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}
    agent, _ = _agent(monkeypatch, [LOOK, moved])
    out = await agent(_reply(out, {"agent:fee": "exclude", "leak:close_code": "later", "target": "spend"}))
    d = saved_diagnosis(out)
    assert d["plan"]["target"] == "spend"
    assert {"fee", "close_code"} <= set(d["plan"]["exclude"])


async def test_answer_about_the_old_target_is_asked_again(monkeypatch, put):
    df = _frame()
    df["twin"] = np.where(df["churn"] == 1, "a", "b")
    df["kind"] = df["churn"].map({0: "정상", 1: "해지"})
    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await _start(agent, _state(put(df.to_csv(index=False).encode())))
    known = {q["id"]: "known" for q in saved_diagnosis(out)["questions"] if q["id"].startswith("leak:")}
    assert "leak:twin" in known
    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_reply(out, {**known, "target": "kind"}))
    d = saved_diagnosis(out)
    twin = next(q for q in d["questions"] if q["id"] == "leak:twin")
    assert twin["answer"] is None and d["verdict"]["level"] == "hold"


async def test_made_up_target_is_put_back(monkeypatch, put):
    agent, prompts, out = await _passed(monkeypatch, put)
    again = await agent(out.with_update(target_column="price"))
    assert again.target_column == "churn" and again.current_gate is None and len(prompts) == 2


async def test_stage_one_answer_does_not_undo_a_later_target(monkeypatch, put):
    """1단계에서 고른 타깃이 남아 있다가, 2단계에서 바꾼 타깃을 되돌리지 않는다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH] * 6)
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    out = await agent(_reply(out, {"target": "churn", "leak:close_code": "later", "collection": "all"}))
    assert out.current_gate is None, saved_diagnosis(out)["verdict"]
    out = await agent(out.with_update(target_column="spend"))
    for _ in range(3):
        if out.current_gate is None:
            break
        need = [q for q in saved_diagnosis(out)["questions"] if q["blocking"] and q["answer"] is None]
        out = await agent(_reply(out, {q["id"]: q["options"][0]["value"] for q in need}))
    assert out.current_gate is None and out.target_column == "spend"
    assert (await agent(out)).target_column == "spend"


def test_stage_two_ignores_targets_that_do_not_exist():
    from agents.gates.analysis_proposer import AnalysisProposerAgent

    state = PipelineState(
        job_id=JOB, file_id="f", category="tabular_ml", target_column="churn",
        category_extras={"tabular": {"diagnosis": {"target_options": ["churn", "spend"]}}},
    )  # fmt: skip
    gate = AnalysisProposerAgent()
    cards = [
        {"id": 1, "title": "가격 예측", "target_column": "price"},
        {"id": 2, "title": "매출", "target_column": "spend"},
    ]
    assert gate._apply_choice(state, {"adopted_rank": 1}, cards).target_column == "churn"
    assert gate._apply_choice(state, {"adopted_rank": 2}, cards).target_column == "spend"


async def test_phone_inside_free_text_never_reaches_the_llm(monkeypatch, put):
    df = _frame(1200)
    df["메모"] = [
        f"고객 {i} 010-{1000 + i}-{2000 + i} 요청" if i % 100 == 0 else f"일반 문의 접수 {i}" for i in range(1200)
    ]
    look = [
        {"tool": "check_target", "args": {"name": "메모"}},
        {"tool": "look_at_columns", "args": {"names": ["메모"]}},
        {"tool": "show_rows", "args": {"start": 100}},
        {"tool": "check_leak", "args": {"column": "메모", "target": "churn"}},
    ]
    agent, prompts = _agent(monkeypatch, [{"thought": "본다", "actions": look}, FINISH])
    await _start(agent, _state(put(df.to_csv(index=False).encode())))
    assert len(prompts) == 2
    for i in range(0, 1200, 100):
        assert f"{1000 + i}-{2000 + i}" not in " ".join(prompts)


async def test_answers_of_the_wrong_shape_are_ignored(monkeypatch, put):
    agent, _ = _agent(monkeypatch)
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())), target="churn")
    out = await agent(_reply(out, {"target": ["fee"], "leak:close_code": {"a": 1}, "future_cols": [1]}))
    assert out.error is None and saved_diagnosis(out)["target"]["name"] == "churn"


async def test_late_llm_does_not_change_the_target_the_person_saw(monkeypatch, put):
    """첫 조사 때 AI 연결이 안 됐다가 답을 낸 뒤 연결돼도, 사람이 고른 타깃은 그대로다."""
    agent, _ = _agent(monkeypatch)
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())), target="churn")
    assert saved_diagnosis(out)["target"]["name"] == "churn"
    other = {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}
    agent, prompts = _agent(monkeypatch, [LOOK, other])
    out = await agent(_reply(out, {"leak:close_code": "later"}))
    d = saved_diagnosis(out)
    assert len(prompts) == 2 and d["agent"]["status"] == "done"
    assert "이미 'churn' (으)로 정해졌습니다" in prompts[0]
    assert d["plan"]["target"] == "churn"
    assert out.current_gate == "G1"  # 이제야 조사한 내용을 한 번 보여 준다
    out = await agent(_reply(out, {}))
    assert out.current_gate is None and out.target_column == "churn" and len(prompts) == 2


async def test_keep_answer_to_agent_question_is_asked_again_for_a_new_target(monkeypatch, put):
    from agents.data_diagnosis.person_answers import _for_new_target

    given = {"agent:fee": "keep", "agent:tenure": "exclude", "leak:a": "later", "leak:b": "known", "sheet": "S"}
    before = {"questions": [{"id": k, "by_target": k.startswith("leak:")} for k in given]}
    kept = _for_new_target(given, "churn", before)
    assert kept == {"agent:tenure": "exclude", "sheet": "S", "future_cols": ["a"]}


def test_direction_cards_made_for_an_older_diagnosis_are_not_reused():
    pytest.importorskip("fastapi")
    from api.routes.pipeline import _direction_cache_get

    class _Hash:
        def hget(self, key, topic):
            return json.dumps({"status": "done", "topic": topic, "proposals": [1], "mark": "old"})

    assert _direction_cache_get(_Hash(), JOB, "주제", "old")["proposals"] == [1]
    assert _direction_cache_get(_Hash(), JOB, "주제", "new") is None


# ---------------------------------------------------------------------------
# AI 가 알아낸 것이 진단서까지 남는지
# ---------------------------------------------------------------------------
async def test_late_column_the_agent_found_reaches_the_person(monkeypatch, put):
    """AI 가 '결과가 나온 뒤의 값' 이라고 본 열은 점수가 낮아도 질문이 되고, 빼면 학습 자료에서 사라진다."""
    late = {**FINISH, "finish": {**FINISH["finish"], "late_columns": [{"column": "fee", "why": "해지 뒤 정산한 요금"}]}}
    agent, _ = _agent(monkeypatch, [LOOK, late])
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    q = next(q for q in saved_diagnosis(out)["questions"] if q["id"] == "leak:fee")
    assert q["blocking"] and "해지 뒤 정산한 요금" in q["why"]
    out = await agent(_reply(out, {"leak:fee": "later", "leak:close_code": "later"}))
    assert out.current_gate is None and "fee" not in load_dataframe_from_state(out).columns


async def test_agent_is_made_to_say_when_strong_columns_are_written(monkeypatch, put):
    """답을 잘 맞히는 열은 언제 적히는 값인지 하나씩 답하게 하고, 일이 끝나야 적히는 열은 사람에게 묻는다."""
    when = {"tenure": "가입하면 바로 세는 값 → before", "fee": "해지 뒤 정산한 금액 → after(일이 끝나야 적힘)"}
    agent, prompts = _agent(monkeypatch, [LOOK, {**FINISH, "finish": {**FINISH["finish"], "when_known": when}}])
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    assert "when_known" in prompts[0]
    questions = {q["id"]: q for q in saved_diagnosis(out)["questions"]}
    assert "해지 뒤 정산한 금액" in questions["leak:fee"]["why"]
    assert "after" not in questions["leak:fee"]["why"]
    assert "leak:tenure" not in questions


async def test_agent_cannot_finish_without_looking(monkeypatch, put):
    agent, prompts = _agent(monkeypatch, [FINISH, LOOK, FINISH])
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    assert "도구로 확인한 것이 없습니다" in prompts[1] and saved_diagnosis(out)["agent"]["status"] == "done"
    agent, _ = _agent(monkeypatch, [FINISH] * 20)  # 끝까지 보지 않고 답만 되풀이한다
    out = await _start(agent, _state(put(_frame(901).to_csv(index=False).encode())))
    assert saved_diagnosis(out)["agent"]["status"] == "failed"


@pytest.mark.parametrize("late", [None, [{"name": "fee", "why": "해지 뒤 정산"}], [1], ["없는 열"]])
async def test_agent_must_say_whether_there_are_late_columns(monkeypatch, put, late):
    silent = {**FINISH, "finish": {**FINISH["finish"], "late_columns": late}}
    agent, prompts = _agent(monkeypatch, [LOOK, silent, FINISH])
    await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    assert len(prompts) == 3 and "late_columns" in prompts[2].split("마지막 답을 고쳐야")[1]


async def test_description_the_person_rejects_is_not_passed_on(monkeypatch, put):
    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    assert any(q["id"] == "understanding" and "고객별 해지" in q["why"] for q in saved_diagnosis(out)["questions"])
    out = await agent(_reply(out, {"understanding": "wrong", "leak:close_code": "later"}))
    assert out.current_gate is None
    assert "고객별 해지" not in json.dumps([out.data_card, out.data_profile], ensure_ascii=False, default=str)


async def test_questions_known_by_calculation_are_asked_before_the_agent_starts(monkeypatch, put):
    """예측할 열과 날짜 순서는 계산만으로 아는 질문이다. 몇 분 걸리는 조사 전에 묻고, 다시 묻지 않는다."""
    df = _frame()
    df["visit"] = [f"{i % 12 + 1:02d}/{i % 11 + 1:02d}/2025" for i in range(len(df))]
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.current_gate == "G1" and not prompts and d["before_ai"]
    assert [q["id"] for q in d["questions"]] == ["target", "dateorder:visit"]
    assert d["questions"][0]["default"] == "churn" and d["questions"][0]["options"][-1]["value"] == "unknown"
    out = await agent(_reply(out, {"target": "churn", "dateorder:visit": d["questions"][1]["options"][0]["value"]}))
    d = saved_diagnosis(out)
    assert len(prompts) == 2 and "이미 'churn' (으)로 정해졌습니다" in prompts[0] and not d.get("before_ai")
    assert {q["id"] for q in d["questions"] if q["blocking"] and q["answer"] is None} == {"leak:close_code"}


async def test_target_chosen_at_upload_is_not_asked_again(monkeypatch, put):
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="churn"))
    assert len(prompts) == 2 and saved_diagnosis(out)["agent"]["status"] == "done"


async def test_question_found_during_the_investigation_is_shown_at_once(monkeypatch, put):
    import orchestrator.runner as runner

    shown: list[dict] = []
    monkeypatch.setattr(runner, "publish_stage_partial", lambda job, part: shown.append(part))
    ask = {"tool": "ask_person", "args": {"column": "fee", "doubt": "late", "why": "해지 뒤 정산"}}
    agent, _ = _agent(monkeypatch, [{"thought": "묻는다", "actions": [ask]}, LOOK, FINISH])
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="churn"))
    live = [p["diagnosis_questions"] for p in shown if "diagnosis_questions" in p]
    assert [{q["id"] for q in x["items"]} for x in live] == [{"leak:close_code"}, {"leak:close_code", "leak:fee"}]
    assert {x["round"] for x in live} == {saved_diagnosis(out)["round"]}


async def test_the_agent_starts_when_the_person_does_not_know_the_target(monkeypatch, put):
    """이름으로 짐작할 수 없는 자료에서 '모르겠습니다'를 고르면, 다시 묻지 않고 조사를 시작한다."""
    import orchestrator.runner as runner

    shown: list[dict] = []
    monkeypatch.setattr(runner, "publish_stage_partial", lambda job, part: shown.append(part))
    df = _frame().rename(columns={"churn": "c9", "close_code": "c7"})
    ask = {"tool": "ask_person", "args": {"column": "fee", "doubt": "wrong", "why": "0원이 많다"}}
    late = {"tool": "ask_person", "args": {"column": "c7", "doubt": "late", "why": "나중에 적는 코드"}}
    done = {**FINISH, "finish": {**FINISH["finish"], "target": "c9"}}
    agent, prompts = _agent(monkeypatch, [{"thought": "묻는다", "actions": [ask, late]}, _look("c9"), done])
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    first = saved_diagnosis(out)["questions"][0]
    assert first["id"] == "target" and first["default"] is None and not prompts
    out = await agent(_reply(out, {"target": "unknown"}))
    d = saved_diagnosis(out)
    assert len(prompts) == 3 and d["agent"]["status"] == "done" and d["target"]["name"] == "c9"
    # 예측할 열이 정해지기 전에는 그 열에 달리지 않은 질문만 먼저 띄운다
    live = [[q["id"] for q in p["diagnosis_questions"]["items"]] for p in shown if "diagnosis_questions" in p]
    assert live and all(ids == ["agent:fee"] for ids in live)


async def test_columns_removed_for_the_old_target_are_shown_again(monkeypatch, put):
    """앞 타깃에서 뺀 열은 조용히 따라오지 않는다. 골라 둔 채로 한 번 보여 준다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH] * 3)
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    out = await agent(_reply(out, {"leak:close_code": "later"}))
    assert out.current_gate is None
    out = await agent(out.with_update(target_column="spend"))
    q = next(q for q in saved_diagnosis(out)["questions"] if q["id"] == "future_cols")
    assert out.current_gate == "G1" and q["confirm"] and q["answer"] == ["close_code"]
    out = await agent(_reply(out, {"future_cols": []}))
    assert "close_code" not in saved_diagnosis(out)["plan"]["exclude"]


async def test_target_left_to_the_agent_is_not_fixed_by_a_lost_connection(monkeypatch, put):
    """'모르겠습니다' 뒤 AI 연결이 끊겨도, 다시 연결되면 이름으로 짐작한 열이 아니라 AI 가 권한 열을 쓴다."""
    agent, _ = _agent(monkeypatch)
    out = await _start(agent, _state(put(_frame().to_csv(index=False).encode())))
    out = await agent(_reply(out, {}))
    d = saved_diagnosis(out)
    assert d["agent"]["status"] == "offline" and d["target"] is None
    assert not any(q["by_target"] for q in d["questions"])  # 짐작한 열에 단 답이 다른 열에 쓰이지 않게 묻지 않는다
    assert len(d["verdict"]["reasons"]) == 1 and "AI 진단" in d["verdict"]["reasons"][0]
    agent, prompts = _agent(monkeypatch, [LOOK, {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}])
    out = await agent(_reply(out, {}))
    assert saved_diagnosis(out)["target"]["name"] == "spend" and len(prompts) == 2


# ---------------------------------------------------------------------------
# 어느 표인지 → 무엇을 맞힐지 → 정답의 뜻 → 조사
# ---------------------------------------------------------------------------
def _ids(out, answered=False):
    return [q["id"] for q in saved_diagnosis(out)["questions"] if (q["answer"] is not None) == answered]


async def test_table_then_target_then_its_meaning_then_the_agent(monkeypatch, put):
    """두 표가 붙은 파일 — 한 차례에 한 가지씩 묻고, 다 답한 뒤에야 AI 가 조사한다. 뒤 단계도 고른 표를 읽는다."""
    df = _frame().drop(columns=["close_code", "customer_name"])
    df["churn"] = df["churn"].map({1: "Y", 0: ""})
    other = pd.DataFrame({"설비": [f"M{i}" for i in range(400)], "온도": range(400), "압력": range(400, 800)})
    body = (other.to_csv(index=False) + "\n" + df.to_csv(index=False)).encode()
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(body)))
    assert _ids(out) == ["sheet"] and not prompts and saved_diagnosis(out)["waiting_table"]
    out = await agent(_reply(out, {"sheet": "표 2"}))
    assert _ids(out) == ["target"] and not prompts
    out = await agent(_reply(out, {"target": "churn"}))
    assert _ids(out) == ["target_blank"] and "sheet" in _ids(out, answered=True) and not prompts
    out = await agent(_reply(out, {"target_blank": "no"}))
    assert len(prompts) == 2 and saved_diagnosis(out)["agent"]["status"] == "done"
    out = await agent(_reply(out, _answer_all(out)))
    assert out.current_gate is None and out.target_column == "churn"
    table = load_dataframe_from_state(out)
    assert len(table) == 900 and set(table["churn"]) == {"Y", "N"} and "tenure" in table.columns


async def test_target_chosen_at_upload_survives_the_table_question(monkeypatch, put):
    df = _frame().drop(columns=["close_code"])
    body = (df.to_csv(index=False) + "\n" + df.rename(columns=lambda c: c + "_b").to_csv(index=False)).encode()
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(body), target_column="churn"))
    assert _ids(out) == ["sheet"]
    out = await agent(_reply(out, {"sheet": "표 1"}))
    assert len(prompts) == 2 and saved_diagnosis(out)["plan"]["target"] == "churn"


async def test_an_answer_that_stops_the_analysis_does_not_start_the_agent(monkeypatch, put):
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(_frame().drop(columns=["close_code"]).to_csv(index=False).encode())))
    out = await agent(_reply(out, {"target": "__none__"}))
    d = saved_diagnosis(out)
    assert d["stopped_by_answer"] and d["verdict"]["level"] == "hold" and not prompts and out.current_gate == "G1"
    assert next(q for q in d["questions"] if q["id"] == "target")["answer"] == "__none__"
    out = await agent(_reply(out, {"target": "churn"}))  # 답을 바꾸면 이어서 조사한다
    assert len(prompts) == 2 and saved_diagnosis(out)["plan"]["target"] == "churn"


async def test_rejected_table_lets_the_person_pick_another(monkeypatch, put):
    df = _frame().drop(columns=["close_code"])
    small = pd.DataFrame({"a": [f"k{i}" for i in range(60)], "b": range(60), "c": range(60), "d": range(60),
                          "e": range(60), "f": range(60), "g": range(60)})  # fmt: skip
    body = (df.head(150).iloc[:, :3].to_csv(index=False) + "\n" + small.to_csv(index=False)).encode()
    agent, _ = _agent(monkeypatch, [])
    out = await agent(_state(put(body)))
    out = await agent(_reply(out, {"sheet": "표 2"}))
    d = saved_diagnosis(out)
    assert d["verdict"]["level"] == "hold" and _ids(out) == ["sheet"] and "60개뿐" in d["questions"][0]["why"]


async def test_meaning_of_the_old_target_is_not_used_for_a_new_one(monkeypatch, put):
    df = _frame().drop(columns=["close_code", "customer_name"])
    df["등급"] = pd.qcut(df["spend"], 4, labels=list("ABCD")).astype(str)
    df["churn"] = df["churn"].map({1: "Y", 0: ""})
    agent, _ = _agent(monkeypatch, [LOOK, FINISH, LOOK, {**FINISH, "finish": {**FINISH["finish"], "target": "등급"}}])
    out = await agent(_state(put(df.to_csv(index=False).encode()), target_column="churn"))
    out = await agent(_reply(out, {"target_blank": "no"}))
    out = await agent(_reply(out, _answer_all(out)))
    assert out.current_gate is None
    out = await agent(_reply(out.with_update(target_column="등급"), {}))
    d = saved_diagnosis(out)
    assert d["plan"]["target"] == "등급" and "target_blank" not in d["answers"] and not d["plan"]["target_rule"]


async def test_agent_may_say_another_analysis_fits(monkeypatch, put):
    done = {**FINISH, "finish": {**FINISH["finish"], "target": None, "analysis": "cluster(묶기)"}}
    agent, _ = _agent(monkeypatch, [_look("tenure"), done])
    df = _frame().drop(columns=["close_code"]).rename(columns={"churn": "flag"})
    out = await _start(agent, _state(put(df.to_csv(index=False).encode())))
    assert "purpose" in _ids(out)


async def test_real_target_values_are_not_kept_in_past_cases(monkeypatch, put):
    from agents.data_diagnosis.saved_diagnosis import case_summary

    df = _frame().drop(columns=["close_code"])
    df["churn"] = np.where(df["churn"] == 1, "비밀값;공개값", "공개값")
    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(df.to_csv(index=False).encode()), target_column="churn"))
    assert _ids(out) == ["target_tags"]
    out = await agent(_reply(out, {"target_tags": "has:0"}))
    d = saved_diagnosis(out)
    assert "비밀값" not in case_summary({**d, "answers": d["answers"]})
