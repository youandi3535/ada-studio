"""1단계 데이터 진단 에이전트 — 스스로 정하기 · 멈춤 · 답 · 재판정 · 통과 · 타깃 변경."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from ada.core.state import PipelineState
from agents.data_diagnosis.ai_report import NO_END, read_ranges
from agents.data_diagnosis.column_meanings import ABOUT_TASK, COLUMNS_TASK, REVISE_TASK, SHORT_TASK
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.investigation_prompt import RANGE_RULES
from agents.data_diagnosis.own_decisions import (
    HOW,
    JUDGE_RULES,
    RECHECK_TASK,
    TARGET_TASK,
    WHEN_TASK,
)
from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from agents.data_diagnosis.topic_choice import READ_TASK, SUGGEST_TASK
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


def _say_when(text, late=()):
    """언제 적히는 값인지 묻는 질문의 답. late 에 적은 열만 나중에 적힌다."""
    asked = re.findall(r"^(\d+)\) '(.+?)' — ", text.split("[따질 열]\n")[-1], re.M)
    return {i: {"fixed": "해지 뒤에 적는다", "when": "after" if c in late else "before"} for i, c in asked}


def _asks(task, text):
    """이 질문인지. 답 예시는 목록 길이에 맞춰 짧아지므로 그 앞까지만 견준다."""
    return task.split("\n답:")[0] in text


ABOUT = {"domain": "통신", "what": "고객별 해지 기록", "row": "고객 한 명", "who": None, "purpose": None}
MEANINGS = {
    "tenure": "가입 기간", "fee": "요금", "churn": "떠난 고객인지", "spend": "쓴 금액", "close_code": "마감 코드",
}  # fmt: skip


def _say_meanings(text, known):
    """열의 뜻을 묻는 질문의 답. 적어 두지 않은 열은 모른다고 한다."""
    asked = re.findall(r"^(\d+)\) '(.+?)' — (\w+)", text.split("\n[열]\n")[-1], re.M)
    return {
        i: {"meaning": known.get(c), "unit": None, "type": "amount" if kind == "number" else kind, "from": "name"}
        for i, c, kind in asked
    }


def _agrees_nothing_is_late(d):
    guess = ((d.get("decided") or {}).get("future_cols") or {}).get("guess")
    waiting = any(q["id"] == "future_cols" and q["answer"] is None for q in d.get("questions") or [])
    return {"future_cols": guess} if guess and waiting else {}


def _said(d):
    """나중에 아는 열이 없다고 확인해 준 것 말고 사람이 한 답."""
    return {k: v for k, v in d["answers"].items() if k not in ("future_cols", "future_shown")}


class _ConfirmsMeanings(DataDiagnosisAgent):
    """열의 뜻을 묻는 곳에서 짐작이 있으면 '맞습니다', 없으면 비워 두는 사람까지 흉내 낸다.

    나중에 아는 열이 없다는 AI 의 짐작에도 '없습니다'라고 확인해 준다.
    """

    async def __call__(self, state):
        out = await super().__call__(state)
        asked = [q for q in (saved_diagnosis(out) or {}).get("questions") or [] if q["group"] == "meaning"]
        said = {
            q["id"]: (q["options"] or [{"value": "unknown"}])[0]["value"]
            for q in asked
            if q["blocking"] and q["answer"] is None
        }
        said |= _agrees_nothing_is_late(saved_diagnosis(out) or {})
        if not said or out.current_gate != "G1":
            return out
        return await super().__call__(_reply(out, said))


class _PicksFirstTopic(_ConfirmsMeanings):
    """주제를 묻는 곳에서 늘 첫째를 고르는 사람까지 흉내 낸다 — 주제가 아닌 것을 시험할 때 쓴다."""

    async def __call__(self, state):
        out = await super().__call__(state)
        if not saved_diagnosis(out).get("waiting_topic"):
            return out
        return await super().__call__(_reply(out, {}, topic={"pick": 1}))


_PicksFirstTopic.__name__ = _ConfirmsMeanings.__name__ = "DataDiagnosisAgent"


def _agent(
    monkeypatch, replies=None, ranges=None, *, target="churn", late=(), picks=None,
    about=None, meanings=None, revised=None, topics=None, read=None, pick_topic=True, recheck=None,
):  # fmt: skip
    """replies=None 이면 LLM 이 연결되지 않은 상태. replies 는 조사하는 차례의 답만 적는다.

    ranges: 조사 끝에 따로 묻는 '있을 수 있는 범위' 의 답.
    target: 스스로 고르는 예측할 열. 목록이면 물을 때마다 차례로 답한다.
    late: 결과가 나온 뒤에 적힌다고 답할 열. picks: {질문 제목의 일부: 고를 보기의 일부, 목록이면 차례로}.
    적지 않은 질문에는 답하지 못한다 — 스스로 정하지 못해 사람에게 넘어간다.
    about·meanings·revised·topics·read: 자료 파악, 열의 뜻, 글을 읽고 고친 뜻, 권하는 주제, 직접 적은 주제의 답.
        함수면 물은 글을 넣어 부른다. pick_topic=False 면 주제를 묻는 곳에서 멈춘다.
    """
    agent = _PicksFirstTopic() if pick_topic else _ConfirmsMeanings()
    agent.understanding = []  # 자료를 파악하고 주제를 정하며 물은 글
    others = {
        ABOUT_TASK: about or ABOUT, REVISE_TASK: revised or {}, SUGGEST_TASK: {"topics": topics or []},
        READ_TASK: read or {"target": None, "why": "그 답이 든 열이 없습니다"},
        COLUMNS_TASK: lambda text: _say_meanings(text, MEANINGS if meanings is None else meanings),
        SHORT_TASK: lambda text: {i: "뜻" for i in re.findall(r"^(\d+)\) '", text.split("\n[열]\n")[-1], re.M)},
        **({COLUMNS_TASK: meanings} if callable(meanings) else {}),
    }  # fmt: skip
    prompts: list[str] = []
    queue = list(replies or [])
    agent.decisions = []
    turns: dict[str, int] = {}

    def in_turn(key, said):
        if not isinstance(said, list):
            return said
        turns[key] = turns.get(key, -1) + 1
        return said[min(turns[key], len(said) - 1)]

    def choose(text):
        out = {}
        for n, title, body in re.findall(r"\[질문 (\d+)\] ([^\n]*)\n(.*?)(?=\n\[질문|\Z)", text, re.S):
            want = next((in_turn(k, v) for k, v in (picks or {}).items() if k in title), None)
            at = next((i for i, label in re.findall(r"^  (\d+)\) (.*)$", body, re.M) if want and want in label), None)
            out[n] = {"why": f"{want} 라고 보았다", "answer": at and int(at)}
        return out

    async def fake(self, **kw):
        if replies is None:
            raise RuntimeError("no llm")
        rules, text = kw["system_prompt"], kw["user_prompt"]
        if rules == RANGE_RULES:
            agent.range_question = text
            return json.dumps(ranges or {}, ensure_ascii=False)
        talk = [part for turn in kw.get("earlier", ()) for part in turn]
        if "[목표]" in "".join([*talk, text]):  # 조사 — 앞에서 주고받은 말까지 모델이 본 글 전체
            prompts.append("\n".join([rules, *talk, text]))
            return json.dumps(queue.pop(0), ensure_ascii=False)
        task = next((t for t in others if _asks(t, text)), None)
        if task:
            agent.understanding.append(text)
            said = others[task](text) if callable(others[task]) else others[task]
            return said if isinstance(said, str) else json.dumps(said, ensure_ascii=False)
        agent.decisions.append(text)
        if _asks(TARGET_TASK, text):
            said = {"why": "해지가 결과다", "target": in_turn("target", target)}
        elif _asks(RECHECK_TASK, text):
            said = {"why": "다시 보니", **(recheck or {})}
        elif _asks(WHEN_TASK, text):
            said = _say_when(text, late)
        else:
            said = choose(text)
        return json.dumps(said, ensure_ascii=False)

    monkeypatch.setattr(DataDiagnosisAgent, "_call_llm", fake)
    return agent, prompts


def _reply(state, answers, topic=None):
    """runner._resume 이 하는 일 — 답을 넣고 처음부터 다시 실행한다."""
    choice = {"answers": answers, **({"topic": topic} if topic else {})}
    response = {**state.gate_responses.get("G1", {}), "user_choice": choice}
    return state.with_update(gate_responses={**state.gate_responses, "G1": response}, current_gate=None)


def _open(out):
    """사람이 답해야 하는 질문."""
    return [q["id"] for q in saved_diagnosis(out)["questions"] if q["blocking"] and q["answer"] is None]


LOOK = {"thought": "열부터 본다", "actions": [{"tool": "look_at_columns", "args": {"names": ["tenure", "churn"]}}]}


def _look(*names):
    return {"thought": "열부터 본다", "actions": [{"tool": "look_at_columns", "args": {"names": list(names)}}]}


FINISH = {
    "thought": "확인 끝",
    "finish": {
        "target": "churn",
        "target_reason": "해지 여부",
        "late_columns": [],
        "fixed_meanings": {},
        "past_cases": ["없는 번호"],
    },
}


async def test_run_stops_only_for_what_the_ai_cannot_settle(monkeypatch, put):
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
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.error is None and out.current_gate == "G1"
    assert d["verdict"]["level"] == "hold" and _open(out) == ["leak:close_code"]
    assert d["agent"]["status"] == "done" and len([s for s in d["agent"]["steps"] if s["step"]]) == 3
    assert d["agent"]["report"]["domain"] == "통신" and d["agent"]["past_cases"] == []
    assert any("해지 뒤에" in f["text"] for f in d["findings"])
    assert out.data_profile is None  # 확정 전에는 다음 단계로 넘길 자료를 만들지 않는다
    json.dumps(out.model_dump(), default=str)
    # 개인정보는 LLM 에도, 저장되는 진단 결과에도 나오지 않는다
    for name in df["customer_name"].unique():
        assert not any(name in p for p in [*prompts, *agent.decisions, *agent.understanding])
        assert name not in json.dumps(d, ensure_ascii=False)


async def test_without_llm_it_still_judges_and_says_so(monkeypatch, put):
    agent, _ = _agent(monkeypatch)
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="churn"))
    d = saved_diagnosis(out)
    assert d["agent"]["status"] == "offline" and out.current_gate == "G1"
    assert d["target"]["name"] == "churn"


def _first_choice(q):
    """맨 앞 보기. 여러 개를 고르는 질문은 "없습니다", 적는 질문은 모른다고 답한다."""
    if q["kind"] == "multi":
        return ["__none__"]
    if q["kind"] == "text":
        return "unknown"
    return next(o["value"] for o in q["options"] if o["value"] != "unknown")


def _answer_all(out):
    d = saved_diagnosis(out)
    return {q["id"]: _first_choice(q) for q in d["questions"] if q["blocking"] and q["answer"] is None}


async def test_stage_two_is_closed_until_the_agent_has_looked(monkeypatch, put):
    """AI 연결이 안 되면 사람이 다 답해도 넘어가지 않고, 연결되면 조사부터 한 뒤 넘어간다."""
    agent, _ = _agent(monkeypatch)
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="churn"))
    for _ in range(2):
        out = await agent(_reply(out, _answer_all(out)))
        d = saved_diagnosis(out)
        assert out.current_gate == "G1" and out.data_profile is None
        assert d["verdict"]["level"] == "hold" and any("AI 진단" in r for r in d["verdict"]["reasons"])
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_reply(out, {}))
    assert len(prompts) == 2 and out.current_gate is None and out.next_agent == "gate_direction"


async def test_a_broken_investigation_does_not_count_as_a_diagnosis(monkeypatch, put):
    """조사가 중간에 끊기면 진단으로 치지 않는다."""
    look = {"thought": "타깃부터", "actions": [{"tool": "check_target", "args": {"name": "churn"}}]}
    agent, _ = _agent(monkeypatch, [look])  # 두 번째 차례부터 답이 없다
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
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
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    out = await agent(_reply(out, _answer_all(out)))
    d = saved_diagnosis(out)
    assert d["agent"]["status"] == "failed" and d["verdict"]["level"] == "hold" and out.current_gate == "G1"


@pytest.mark.parametrize("old", [None, "offline", "failed"])
async def test_a_pass_from_before_this_rule_is_investigated_first(monkeypatch, put, old):
    """AI 없이 통과해 둔 옛 진단은 조사부터 다시 한 뒤에 넘어간다."""
    _, _, out = await _passed(monkeypatch, put)
    tabular = out.category_extras["tabular"]
    d = tabular["diagnosis"]
    d = {**d, "agent": {**d["agent"], "status": old} if old else None}
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(out.with_update(category_extras={"tabular": {**tabular, "diagnosis": d}}))
    assert len(prompts) == 2 and out.next_agent == "gate_direction"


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
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    answers = {"leak:close_code": "later"}
    answers |= {
        q["id"]: _first_choice(q)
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
    out = await agent(_state(put(b"\x00\x01\x02" * 200)))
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
    out = await agent(_state(put(df.to_csv(index=False).encode())))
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
        "few_rows": _frame().head(40),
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
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="spend"))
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
            "target": ["churn"],
            "fixed_meanings": ["tenure"],
            "past_cases": {"a": 1},
        },
    }
    agent, _ = _agent(monkeypatch, [LOOK, *[odd] * 10])
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.error is None and out.current_gate == "G1"
    said = d["agent"]["report"]
    assert said["summary"] == "고객별 해지 기록." and said["target"] is None
    assert said["column_meanings"]["tenure"] == "가입 기간"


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
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert set(d["pii"]) == {"휴대폰", "비고"} and len(prompts) == 2
    everything = " ".join(prompts) + json.dumps(d, ensure_ascii=False, default=str)
    for v in [*df["휴대폰"], *df["비고"]]:
        assert str(v) not in everything


async def test_column_the_person_removed_stays_removed_after_changing_target(monkeypatch, put):
    ask = {
        "tool": "note_doubt",
        "args": {"column": "fee", "doubt": "wrong", "why": "0원"},
    }
    agent, _ = _agent(monkeypatch, [{"thought": "묻는다", "actions": [ask]}, FINISH])
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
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
    out = await agent(_state(put(df.to_csv(index=False).encode())))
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
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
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
    await agent(_state(put(df.to_csv(index=False).encode())))
    assert len(prompts) == 2
    for i in range(0, 1200, 100):
        assert f"{1000 + i}-{2000 + i}" not in " ".join(prompts)


async def test_answers_of_the_wrong_shape_are_ignored(monkeypatch, put):
    agent, _ = _agent(monkeypatch)
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="churn"))
    out = await agent(_reply(out, {"target": ["fee"], "leak:close_code": {"a": 1}, "future_cols": [1]}))
    assert out.error is None and saved_diagnosis(out)["target"]["name"] == "churn"


async def test_late_llm_does_not_change_the_target_the_person_saw(monkeypatch, put):
    """첫 조사 때 AI 연결이 안 됐다가 답을 낸 뒤 연결돼도, 사람이 고른 타깃은 그대로다."""
    agent, _ = _agent(monkeypatch)
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="churn"))
    assert saved_diagnosis(out)["target"]["name"] == "churn"
    other = {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}
    agent, prompts = _agent(monkeypatch, [LOOK, other])
    out = await agent(_reply(out, {"leak:close_code": "later"}))
    d = saved_diagnosis(out)
    assert len(prompts) == 2 and d["agent"]["status"] == "done"
    assert "이미 'churn' (으)로 정해졌습니다" in prompts[0]
    assert d["plan"]["target"] == "churn"
    assert out.current_gate is None and out.target_column == "churn"


async def test_keep_answer_to_agent_question_is_asked_again_for_a_new_target(monkeypatch, put):
    from agents.data_diagnosis.person_answers import _reset_for_new_target
    from pipelines.tabular_ml.diagnosis.diagnosis_report import CARRIED

    given = {"agent:fee": "keep", "agent:tenure": "exclude", "leak:a": "later", "leak:b": "known", "sheet": "S"}
    before = {"questions": [{"id": k, "by_target": k.startswith("leak:")} for k in given]}
    kept = _reset_for_new_target(given, "churn", before)
    # 옮겨 온 답에는 표시가 붙는다 — 새 맞힐 값을 두고 사람이 직접 확인한 답으로 세지 않는다
    assert kept == {"agent:tenure": "exclude", "sheet": "S", "future_cols": ["a", CARRIED]}


def test_what_was_settled_about_the_old_investigation_is_settled_again():
    """다시 조사하면 짚는 값과 범위가 달라진다. 번호가 같아도 앞의 답을 쓰지 않는다."""
    from agents.data_diagnosis.person_answers import keep_valid_decisions

    decided = {k: {"value": "missing"} for k in ("range:age=meaning", "agent:fee", "range:age", "code:fee=-1")}
    previous = {"decided": decided, "by_target": []}
    assert set(keep_valid_decisions(previous, {}, target_changed=True)) == {"range:age", "code:fee=-1"}
    assert set(keep_valid_decisions(previous, {}, target_changed=False)) == set(decided)
    again = keep_valid_decisions(previous, {}, target_changed=False, look_again=True)
    assert set(again) == {"range:age", "code:fee=-1"}, "마치지 못한 조사를 다시 할 때도 같다"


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
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    q = next(q for q in saved_diagnosis(out)["questions"] if q["id"] == "future_cols")
    assert q["blocking"] and "해지 뒤 정산한 요금" in q["why"]
    assert q["options"][1]["value"] == "fee" and "의심됨" in q["options"][1]["label"], "의심한 열을 맨 앞에 보인다"
    out = await agent(_reply(out, {"future_cols": ["fee"], "leak:close_code": "later"}))
    assert out.current_gate is None and "fee" not in load_dataframe_from_state(out).columns


async def test_agent_cannot_finish_without_looking(monkeypatch, put):
    agent, prompts = _agent(monkeypatch, [FINISH, LOOK, FINISH])
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert "도구로 확인한 것이 없습니다" in prompts[1] and saved_diagnosis(out)["agent"]["status"] == "done"
    agent, _ = _agent(monkeypatch, [FINISH] * 20)  # 끝까지 보지 않고 답만 되풀이한다
    out = await agent(_state(put(_frame(901).to_csv(index=False).encode())))
    assert saved_diagnosis(out)["agent"]["status"] == "failed"


@pytest.mark.parametrize("late", [None, [{"name": "fee", "why": "해지 뒤 정산"}], [1], ["없는 열"]])
async def test_agent_must_say_whether_there_are_late_columns(monkeypatch, put, late):
    silent = {**FINISH, "finish": {**FINISH["finish"], "late_columns": late}}
    agent, prompts = _agent(monkeypatch, [LOOK, silent, FINISH])
    await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert len(prompts) == 3 and "late_columns" in prompts[2].split("마지막 답을 고쳐야")[1]


async def test_description_the_person_rejects_is_not_passed_on(monkeypatch, put):
    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert any(q["id"] == "understanding" and "고객별 해지" in q["why"] for q in saved_diagnosis(out)["questions"])
    out = await agent(_reply(out, {"understanding": "wrong", "leak:close_code": "later"}))
    assert out.current_gate is None
    assert "고객별 해지" not in json.dumps([out.data_card, out.data_profile], ensure_ascii=False, default=str)
    from ada.core.stage_records import records_before

    record = dict(records_before(out, 2))[1]["description"]
    assert not record["what"] and any(c["meaning"] for c in record["columns"])
    # 틀린 것은 자료의 설명이다. 열의 뜻은 남기되, 그 설명을 보고 짐작한 것이라고 적는다
    meanings = out.data_profile["domain_analysis"]["column_meanings"]
    assert meanings and all(m.endswith("(추측)") for m in meanings.values())


async def test_next_stage_reads_the_meanings_and_the_notes(monkeypatch, put):
    from agents.gates.analysis_proposer import AnalysisProposerAgent

    asked = []

    async def llm(self, **kw):
        asked.append(kw["user_prompt"])
        return "[]"

    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), user_question="떠날 고객을 미리 알고 싶다"))
    out = await agent(_reply(out, {"understanding": "right", "leak:close_code": "later"}))
    assert out.current_gate is None
    monkeypatch.setattr(AnalysisProposerAgent, "_call_llm", llm)
    await AnalysisProposerAgent().propose_directions_with_topic(out, "떠날 고객 찾기")
    known = json.loads(asked[0][asked[0].index("{") :])
    assert "떠날 고객을 미리" in known["person_notes"]
    assert next(iter(known["column_meanings"])) == "churn"  # 맞힐 열부터


async def test_what_the_person_wrote_is_not_overruled_by_the_ai(monkeypatch, put):
    """적어 준 목적과 다르게 진행하는 일은 AI 가 정하지 않고, 몇 분 걸리는 조사 전에 그것만 묻는다."""
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], picks={"꼭 필요한가요": "예측으로 진행"})
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), user_question="비슷한 고객끼리 묶어줘"))
    d = saved_diagnosis(out)
    assert out.current_gate == "G1" and not prompts and d["before_ai"] and _open(out)[0] == "purpose"
    assert not any("꼭 필요한가요" in x for x in agent.decisions)
    out = await agent(_reply(out, {"purpose": "predict"}))
    d = saved_diagnosis(out)
    assert len(prompts) == 2 and "이미 'churn' (으)로 정해졌습니다" in prompts[0] and not d.get("before_ai")
    assert _open(out) == ["leak:close_code"] and _said(d) == {"purpose": "predict"}


async def test_target_chosen_at_upload_is_not_asked_again(monkeypatch, put):
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="churn"))
    assert len(prompts) == 2 and saved_diagnosis(out)["agent"]["status"] == "done"


async def test_what_the_ai_settles_is_shown_as_it_happens(monkeypatch, put):
    import orchestrator.runner as runner

    shown: list[dict] = []
    monkeypatch.setattr(runner, "publish_stage_partial", lambda job, part: shown.append(json.loads(json.dumps(part))))
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"close_code": "나중에"})
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert out.current_gate is None
    kept = [s["thought"] for s in saved_diagnosis(out)["agent"]["steps"]]
    assert "무엇을 예측할까요? → churn" in kept[0] and any("나중에 적습니다" in x for x in kept)
    seen = [s["id"] for s in shown[-1]["diagnosis_scenes"]]
    assert seen[:5] == ["open", "size", "missing", "odd", "meaning"] and {"target", "decide", "verdict"} <= set(seen)
    doing = [part.get("diagnosis_doing") for part in shown]
    assert "애매한 것을 정하는 중 (1개 중 0개)" in doing


async def test_columns_removed_for_the_old_target_are_shown_again(monkeypatch, put):
    """앞 타깃에서 뺀 열은 조용히 따라오지 않는다. 골라 둔 채로 한 번 보여 준다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH] * 3)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    out = await agent(_reply(out, {"leak:close_code": "later"}))
    assert out.current_gate is None
    out = await agent(out.with_update(target_column="spend"))
    q = next(q for q in saved_diagnosis(out)["questions"] if q["id"] == "future_cols")
    assert out.current_gate == "G1" and q["confirm"] and q["answer"] == ["close_code"]
    out = await agent(_reply(out, {"future_cols": ["__none__"]}))
    assert "close_code" not in saved_diagnosis(out)["plan"]["exclude"]


async def test_target_guessed_by_name_is_not_fixed_by_a_lost_connection(monkeypatch, put):
    """AI 연결이 끊겨도, 다시 연결되면 이름으로 짐작한 열이 아니라 AI 가 권한 열을 쓴다."""
    agent, _ = _agent(monkeypatch)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    out = await agent(_reply(out, {}))
    d = saved_diagnosis(out)
    assert d["agent"]["status"] == "offline" and d["target"] is None
    assert not any(q["by_target"] for q in d["questions"])  # 짐작한 열에 단 답이 다른 열에 쓰이지 않게 묻지 않는다
    assert len(d["verdict"]["reasons"]) == 1 and "AI 진단" in d["verdict"]["reasons"][0]
    agent, prompts = _agent(
        monkeypatch, [LOOK, {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}], target="spend"
    )
    out = await agent(_reply(out, {}))
    assert saved_diagnosis(out)["target"]["name"] == "spend" and len(prompts) == 2


# ---------------------------------------------------------------------------
# 어느 표인지 → 무엇을 맞힐지 → 정답의 뜻 → 조사
# ---------------------------------------------------------------------------
def _ids(out, answered=False):
    return [q["id"] for q in saved_diagnosis(out)["questions"] if (q["answer"] is not None) == answered]


async def test_table_then_target_then_its_meaning_then_the_agent(monkeypatch, put):
    """두 표가 붙은 파일 — AI 가 정하지 못한 것을 차례로 묻고, 답한 뒤에야 조사한다. 뒤 단계도 고른 표를 읽는다."""
    df = _frame().drop(columns=["close_code", "customer_name"])
    df["churn"] = df["churn"].map({1: "Y", 0: ""})
    other = pd.DataFrame({"설비": [f"M{i}" for i in range(400)], "온도": range(400), "압력": range(400, 800)})
    body = (other.to_csv(index=False) + "\n" + df.to_csv(index=False)).encode()
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(body)))
    assert _ids(out) == ["sheet"] and not prompts and saved_diagnosis(out)["waiting_table"]
    out = await agent(_reply(out, {"sheet": "표 2"}))
    assert _open(out) == ["target_blank"] and "sheet" in _ids(out, answered=True) and not prompts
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
    body = _frame().drop(columns=["close_code"]).to_csv(index=False).encode()
    out = await agent(_state(put(body), user_question="비슷한 고객끼리 묶어줘"))
    out = await agent(_reply(out, {"purpose": "predict", "target": "__none__"}))
    assert not prompts
    d = saved_diagnosis(out)
    assert d["stopped_by_answer"] and d["verdict"]["level"] == "hold" and out.current_gate == "G1"
    assert next(q for q in d["questions"] if q["id"] == "target")["answer"] == "__none__"
    out = await agent(_reply(out, {"target": "churn"}))  # 답을 바꾸면 이어서 조사한다
    assert len(prompts) == 2 and saved_diagnosis(out)["plan"]["target"] == "churn"


async def test_rejected_table_lets_the_person_pick_another(monkeypatch, put):
    df = _frame().drop(columns=["close_code"])
    small = pd.DataFrame({"a": [f"k{i}" for i in range(40)], "b": range(40), "c": range(40), "d": range(40),
                          "e": range(40), "f": range(40), "g": range(40)})  # fmt: skip
    body = (df.head(150).iloc[:, :3].to_csv(index=False) + "\n" + small.to_csv(index=False)).encode()
    agent, _ = _agent(monkeypatch, [])
    out = await agent(_state(put(body)))
    out = await agent(_reply(out, {"sheet": "표 2"}))
    d = saved_diagnosis(out)
    assert d["verdict"]["level"] == "hold" and _ids(out) == ["sheet"] and "40개뿐" in d["questions"][0]["why"]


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
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    assert "purpose" in _ids(out)


async def test_real_target_values_are_not_kept_in_past_cases(monkeypatch, put):
    from agents.data_diagnosis.saved_diagnosis import case_summary

    df = _frame().drop(columns=["close_code", "customer_name"])
    df["churn"] = np.where(df["churn"] == 1, "비밀값;공개값", "공개값")
    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put(df.to_csv(index=False).encode()), target_column="churn"))
    assert _open(out) == ["target_tags"]
    out = await agent(_reply(out, {"target_tags": "has:0"}))
    d = saved_diagnosis(out)
    assert "비밀값" not in case_summary({**d, "answers": d["answers"]})


async def test_range_the_ai_gives_becomes_a_question(monkeypatch, put):
    """AI 가 뜻을 보고 '0~60 이어야 한다'고 하면, 벗어난 값을 사람에게 묻는다. 글로 적은 범위도 읽는다."""
    df = _frame()
    df.loc[[3, 9], "fee"] = df["fee"].max() + 9
    limit = float(df["fee"].nlargest(3).iloc[-1])
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], ranges={"fee": f"[0, {limit}]", "tenure": None})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    q = next(q for q in saved_diagnosis(out)["questions"] if q["id"].startswith("range:fee"))
    assert q["blocking"] and "AI" in q["why"]
    assert "fee: 요금" in agent.range_question and f"{df['fee'].max():g}" not in agent.range_question
    endless = {"a": [0, float("inf")], "b": [0, 10**400], "c": [float("nan"), 5], "d": [float("-inf"), float("inf")]}
    assert [(x["column"], x["low"], x["high"]) for x in read_ranges(endless)] == [
        ("a", 0.0, NO_END), ("b", 0.0, NO_END), ("c", -NO_END, 5.0),
    ]  # fmt: skip
    assert read_ranges({"a": "0 ~ 24", "b": [1, None], "c": "모름", "d": [None, None], "e": "[-5.5, 3]"}) == [
        {"column": "a", "doubt": "range", "why": "", "low": 0.0, "high": 24.0},
        {"column": "b", "doubt": "range", "why": "", "low": 1.0, "high": NO_END},
        {"column": "e", "doubt": "range", "why": "", "low": -5.5, "high": 3.0},
    ]


# ---------------------------------------------------------------------------
# AI 가 먼저 정하고, 정하지 못한 것만 사람에게
# ---------------------------------------------------------------------------
def _question(out, qid):
    return next(q for q in saved_diagnosis(out)["questions"] if q["id"] == qid)


async def test_table_the_ai_can_settle_goes_on_without_stopping(monkeypatch, put):
    """나중에 아는 열이 없는지만 확인받고 다음 단계까지 간다. AI 가 정한 것은 사람의 답으로 적지 않는다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"close_code": "나중에"})
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.error is None and out.current_gate is None and out.next_agent == "gate_direction", d["verdict"]
    assert out.target_column == "churn" and "close_code" not in load_dataframe_from_state(out).columns
    assert _said(d) == {} and d["decided"]["leak:close_code"]["value"] == "later"
    assert d["answers"]["future_cols"] == ["__none__"] and _question(out, "future_cols")["by"] == "person"
    q = _question(out, "leak:close_code")
    assert q["by"] == "ai" and "나중에" in q["ai_why"]


async def test_column_the_ai_says_comes_later_is_left_out(monkeypatch, put):
    said = {**MEANINGS, "spend": "이번 달 쓴 금액"}
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], late=("spend",), picks={"close_code": "나중에"}, meanings=said)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    # 정답을 절반 넘게 맞히는 열은 AI 가 '나중 값'이라 해도 혼자 빼지 않는다 — 사람이 확인한다(가장 좋은 열을 잃지 않게)
    assert out.current_gate == "G1" and "spend" not in d["plan"]["exclude"]
    assert "spend" in {o["value"] for o in _question(out, "future_cols")["options"]}
    assert "절반 넘게" in d["decided"]["future_cols"]["why"]
    out = await agent(_reply(out, {"future_cols": ["spend"]}))
    assert out.current_gate is None and "spend" in saved_diagnosis(out)["plan"]["exclude"]


async def test_a_column_whose_meaning_is_unknown_is_not_left_out_on_the_ai_word(monkeypatch, put):
    """뜻을 모르는 열은 AI 가 '나중 값'이라고 해도 빼지 않고 사람에게 묻는다. 사람이 고른 대로 한다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH, LOOK, FINISH], late=("spend",), picks={"close_code": "나중에"})
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert "future_cols" in _open(out) and "spend" not in saved_diagnosis(out)["plan"]["exclude"]
    out = await agent(_reply(out, {"future_cols": ["spend"]}))
    assert "spend" in saved_diagnosis(out)["plan"]["exclude"] and "future_cols" not in _open(out)


async def test_split_answers_are_weighed_once_more(monkeypatch, put):
    """두 답이 엇갈리면 두 근거를 놓고 한 번 더 따진다. 그래도 못 정하면 사람에게 간다."""
    body = _frame().to_csv(index=False).encode()
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"close_code": ["미리", "나중에", "나중에"]})
    out = await agent(_state(put(body)))
    assert out.current_gate is None and "close_code" in saved_diagnosis(out)["plan"]["exclude"]
    assert any("근거: 미리 라고 보았다" in x and "근거: 나중에 라고 보았다" in x for x in agent.decisions)
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"close_code": ["미리", "나중에", "사람만 안다"]})
    out = await agent(_state(put(body)))
    assert out.current_gate == "G1" and _open(out) == ["leak:close_code"]
    q = _question(out, "leak:close_code")
    assert q["by"] is None and "미리 라고 보았다" in q["ai_why"] and "나중에 라고 보았다" in q["ai_why"]


async def test_person_can_change_what_the_ai_settled(monkeypatch, put):
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], picks={"close_code": "나중에"})
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    asked = len(agent.decisions)
    out = await agent(_reply(out, {"leak:close_code": "known"}))
    d = saved_diagnosis(out)
    assert "close_code" not in d["plan"]["exclude"] and _question(out, "leak:close_code")["by"] == "person"
    assert _said(d) == {"leak:close_code": "known"} and len(prompts) == 2 and len(agent.decisions) == asked


async def test_target_the_ai_is_unsure_of_is_settled_by_looking(monkeypatch, put):
    """예측할 열이 엇갈리면 조사해서 정한다(세 번에 두 번). 조사한 결과가 또 다르면 사람에게 묻는다."""
    body = _frame().drop(columns="close_code").to_csv(index=False).encode()
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], target=["spend", "churn"])
    out = await agent(_state(put(body)))
    assert out.current_gate is None and out.target_column == "churn" and len(prompts) == 2
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], target=["spend", "fee"])
    out = await agent(_state(put(body)))
    assert out.current_gate == "G1" and "target" in _open(out)
    out = await agent(_reply(out, {"target": "churn"}))
    assert saved_diagnosis(out)["plan"]["target"] == "churn"


async def test_answer_of_the_ai_alone_never_stops_or_refuses(monkeypatch, put):
    """그 답이면 분석을 멈춰야 하는 답을 AI 가 고르면, AI 가 정하지 않고 사람에게 묻는다."""
    g = np.random.default_rng(3)
    df = _frame().drop(columns=["close_code", "customer_name"])
    df["grade"] = np.where(np.arange(900) < 2, "Z", g.choice(["A", "B", "C"], 900))  # Z 는 2건뿐이다
    agent, prompts = _agent(monkeypatch, [], target="grade", picks={"드문 종류": "더 모아"})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.current_gate == "G1" and not d["stopped_by_answer"] and "rare" in _open(out) and not prompts
    assert "더 모아" in _question(out, "rare")["ai_why"]


async def test_ai_picks_the_table_in_a_file(monkeypatch, put):
    df = _frame().drop(columns=["close_code", "customer_name"])
    other = pd.DataFrame({"설비": [f"M{i}" for i in range(400)], "온도": range(400), "압력": range(400, 800)})
    body = (other.to_csv(index=False) + "\n" + df.to_csv(index=False)).encode()
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"어느 표": "표 2"})
    out = await agent(_state(put(body)))
    d = saved_diagnosis(out)
    assert out.current_gate is None and out.target_column == "churn" and d["decided"]["sheet"]["value"] == "표 2"
    assert len(load_dataframe_from_state(out)) == 900 and _question(out, "sheet")["by"] == "ai"
    assert "tenure" in agent.decisions[0], "표마다 열 이름을 보고 고른다"


async def test_new_target_drops_what_the_ai_settled_for_the_old_one(monkeypatch, put):
    # 나중 값이라는 AI 의 말만으로는 빼지 않고, 사람이 닫는 질문에 까닭과 함께 보인다
    said = {**MEANINGS, "monthly_fee": "매달 내는 이용 요금"}
    body = _frame().rename(columns={"fee": "monthly_fee"}).to_csv(index=False).encode()
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], late=("monthly_fee",), picks={"close_code": "나중에"}, meanings=said)
    out = await agent(_state(put(body)))
    first = saved_diagnosis(out)
    assert "close_code" in first["plan"]["exclude"] and "monthly_fee" not in first["plan"]["exclude"]
    labels = {o["value"]: o["label"] for o in _question(out, "future_cols")["options"]}
    assert "나중 값으로 봄" in labels["monthly_fee"] and first["decided"]["future_cols"]["value"] is None
    out = await agent(_reply(out, {"future_cols": ["__none__"]}))
    assert out.current_gate is None and "monthly_fee" not in saved_diagnosis(out)["plan"]["exclude"]
    moved = {**FINISH, "finish": {**FINISH["finish"], "target": "spend"}}
    agent, prompts = _agent(monkeypatch, [LOOK, moved], meanings=said)
    out = await agent(out.with_update(target_column="spend"))
    d = saved_diagnosis(out)
    assert len(prompts) == 2 and d["plan"]["target"] == "spend" and "leak:monthly_fee" not in d["decided"]
    assert "monthly_fee" not in d["plan"]["exclude"], "앞 열 때문에 뺀 것은 AI 가 새 열을 보고 다시 정한다"


async def test_ai_settled_things_are_marked_in_past_cases(monkeypatch, put):
    from agents.data_diagnosis.saved_diagnosis import case_summary

    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"close_code": "나중에"})
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    text = json.dumps(case_summary(saved_diagnosis(out)), ensure_ascii=False)
    assert "사람이 확인하지 않음" in text


async def test_no_question_goes_to_the_model_with_personal_values(monkeypatch, put):
    df = _frame(1200)
    df["close_code"] = [f"010-{1000 + i}-{2000 + i}" if c else "없음" for i, c in enumerate(df["churn"])]
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH])
    await agent(_state(put(df.to_csv(index=False).encode())))
    said = " ".join([*prompts, *agent.decisions])
    assert agent.decisions and not any(
        v in said for v in [*df["customer_name"].unique(), *df["close_code"].unique()[1:]]
    )


def _failing(monkeypatch, *words):
    """이 낱말이 든 질문에서만 연결이 끊긴다. 목록을 비우면 다시 이어진다."""
    down, answer = list(words), DataDiagnosisAgent._call_llm

    async def flaky(self, **kw):
        if any(w in kw["user_prompt"] for w in down):
            raise TimeoutError("끊김")
        return await answer(self, **kw)

    monkeypatch.setattr(DataDiagnosisAgent, "_call_llm", flaky)
    return down


@pytest.mark.parametrize("task", [TARGET_TASK, WHEN_TASK, COLUMNS_TASK, ABOUT_TASK])
async def test_a_step_the_ai_could_not_answer_never_passes_quietly(monkeypatch, put, task):
    """어느 차례에서 AI 연결이 끊겨도 통과로 넘어가지 않는다 — 사람에게 묻거나, 왜 멈췄는지 적고 보류한다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], target=None)
    _failing(monkeypatch, task[:30])
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert d["verdict"]["level"] == "hold" and (_open(out) or d["verdict"]["reasons"])


async def test_order_of_dates_is_not_guessed(monkeypatch, put):
    """값만으로는 알 수 없는 날짜 순서 — AI 가 가릴 수 없다고 하면 그 열을 빼고, 정했으면 그렇게 읽었다고 알린다."""
    df = _frame().drop(columns="close_code")
    df["visit"] = [f"{i % 12 + 1:02d}/{i % 11 + 1:02d}/2025" for i in range(len(df))]
    body = df.to_csv(index=False).encode()
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"어떤 순서": "만든 사람만 안다"})
    out = await agent(_state(put(body)))
    d = saved_diagnosis(out)
    assert out.current_gate is None and "visit" in d["plan"]["exclude"]
    assert sum("어떤 순서" in x for x in agent.decisions) == 2, "처음부터 '가릴 수 없다'를 고를 수 있다"
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"어떤 순서": "일/월/년"})
    out = await agent(_state(put(body)))
    d = saved_diagnosis(out)
    assert "visit" not in d["plan"]["exclude"] and any("일/월/년 순서로 읽었습니다" in a for a in d["assumptions"])


async def test_target_missed_before_the_investigation_is_voted_on_after_it(monkeypatch, put):
    """예측할 열을 정하다 연결이 잠깐 끊겼어도, 조사에서 한 번 고른 열로 조용히 정하지 않는다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], target="spend", picks={"close_code": "나중에"})
    down = _failing(monkeypatch, TARGET_TASK)
    look = DataDiagnosisAgent._look_around

    async def back(self, *args, **kw):
        down.clear()
        return await look(self, *args, **kw)

    monkeypatch.setattr(DataDiagnosisAgent, "_look_around", back)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert d["agent"]["report"]["target"] == "churn" and d["decided"]["target"]["value"] == "spend"
    assert d["plan"]["target"] == "spend"


async def test_lost_connection_is_not_handed_to_the_person(monkeypatch, put):
    """조사를 마친 뒤 연결이 끊기면 사람에게 떠넘기지 않고 보류한다. 다시 진단하면 남은 것만 이어서 정한다."""
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], picks={"close_code": "나중에"})
    down = _failing(monkeypatch, "close_code' 은(는) 예측하기 전에")
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.current_gate == "G1" and d["agent"]["status"] == "done" and d["agent"]["cut"]
    assert any("AI 진단을 마치지 못했습니다" in x for x in d["verdict"]["reasons"])
    out = await agent(_reply(out, {}))
    assert out.current_gate == "G1" and saved_diagnosis(out)["agent"]["cut"], "아직 끊겨 있으면 그대로 보류다"
    down.clear()
    out = await agent(_reply(out, {}))
    assert out.current_gate is None and len(prompts) == 2 and "cut" not in saved_diagnosis(out)["agent"]


async def test_target_never_voted_on_is_still_voted_on_after_a_cut(monkeypatch, put):
    """예측할 열을 정하기 전에 끊겼으면, 다시 진단할 때 조사에서 한 번 고른 열을 정한 열로 읽지 않는다."""
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], target="spend", picks={"close_code": "나중에"})
    down = _failing(monkeypatch, TARGET_TASK)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert d["agent"]["cut"] and "target" not in d["decided"]
    down.clear()
    out = await agent(_reply(out, {}))
    d = saved_diagnosis(out)
    assert d["decided"]["target"]["value"] == "spend" and d["plan"]["target"] == "spend"


async def test_a_table_with_nothing_to_predict_asks_before_looking(monkeypatch, put):
    """맞힐 결과가 없는 자료는 몇 분 조사하기 전에 묻고, 사람이 고르면 그 열로 조사한다."""
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], picks={"close_code": "나중에"})
    say = agent._call_llm

    async def no_outcome(**kw):
        return '{"target": null, "why": "기록"}' if TARGET_TASK in kw["user_prompt"] else await say(**kw)

    monkeypatch.setattr(agent, "_call_llm", no_outcome)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert out.current_gate == "G1" and "target" in _open(out) and not prompts and d["plan"]["target"] is None
    assert "결과 열을 찾지 못했습니다" in _question(out, "target")["ai_why"]
    out = await agent(_reply(out, {"target": "churn"}))
    assert saved_diagnosis(out)["plan"]["target"] == "churn" and prompts


@pytest.mark.parametrize(("looked", "target"), [("churn", "churn"), ("tenure", None)])
async def test_vote_split_after_the_investigation_counts_what_it_chose(monkeypatch, put, looked, target):
    """조사 뒤에 처음 정하다 엇갈리면 조사에서 고른 열을 세 번째 표로 센다. 두 후보에 없으면 사람에게 묻는다."""
    found = {**FINISH, "finish": {**FINISH["finish"], "target": looked}}
    agent, _ = _agent(monkeypatch, [LOOK, found], target=["spend", "churn"], picks={"close_code": "나중에"})
    down = _failing(monkeypatch, TARGET_TASK)
    look = DataDiagnosisAgent._look_around

    async def back(self, *args, **kw):
        down.clear()
        return await look(self, *args, **kw)

    monkeypatch.setattr(DataDiagnosisAgent, "_look_around", back)
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert saved_diagnosis(out)["decided"]["target"]["value"] == target
    assert ("target" in _open(out)) == (target is None)


def test_question_from_an_unfinished_investigation_waits_for_the_next_one():
    """마치지 못한 조사가 말한 범위는 다시 조사하기 전에 정하지 않는다."""
    from agents.data_diagnosis.own_decisions import next_questions
    from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table

    said = [{"column": "fee", "doubt": "range", "why": "", "low": 50.0, "high": 70.0}]
    report = diagnose_table(_frame(), {}, target="churn", extra_questions=said)
    asked = {b: {q["id"] for q in next_questions(report, {}, before=b, target_set=True)} for b in (True, False)}
    assert "range:fee=meaning" not in asked[True] and "range:fee=meaning" in asked[False]


async def test_names_under_an_unclear_title_are_never_shown_by_the_ai(monkeypatch, put):
    """AI 는 값을 보지 못한다 — 값의 모양이 사람 이름이면 AI 가 '분류 값'이라고 풀 수 없다."""
    df = _frame().rename(columns={"customer_name": "담당자"}).drop(columns="close_code")
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], picks={"담당자": "분류 값"})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    assert out.current_gate is None and "담당자" in saved_diagnosis(out)["pii"]
    assert "담당자" not in load_dataframe_from_state(out).columns
    assert not any(v in x for v in df["담당자"].unique() for x in [*prompts, *agent.decisions])


@pytest.mark.parametrize(
    ("title", "values", "hidden"),
    [
        ("담당자", ["Kevin", "Amy", "Marco", "Lena", "Tom"], True),
        ("name", ["John Smith", "Mary Jones", "Peter Brown", "Anna Lee", "Zed Quill"], True),
        ("name", ["Braund, Mr. Owen", "Heikkinen, Miss. Laina", "Allen, Mr. William", "Moran, Mr. James"], True),
        ("address", ["12 Baker Street, London", "7 Elm Road, Leeds", "3 Oak Ave", "Hauptstraße 5"], True),
        ("name", ["Latte", "Mocha", "Green Tea", "Orange Juice", "Iced Cocoa"], False),
        ("address", ["North", "South", "East", "West"], False),
    ],
)
async def test_people_written_in_latin_are_not_lifted_by_the_ai(monkeypatch, put, title, values, hidden):
    """AI 는 값을 보지 못한다 — 로마자로 적어도 사람 이름이나 집 주소 같으면 풀지 못한다. 상품 이름은 푼다."""
    df = _frame().drop(columns=["customer_name", "close_code"])
    df[title] = [values[i % len(values)] for i in range(len(df))]
    agent, prompts = _agent(monkeypatch, [LOOK, FINISH], picks={title: "분류 값"})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    assert out.current_gate is None and (title in saved_diagnosis(out)["pii"]) == hidden
    assert not hidden or not any(v in x for v in values for x in [*prompts, *agent.decisions])


async def test_person_may_still_say_another_analysis_is_needed(monkeypatch, put):
    """AI 가 예측할 열을 정했어도, 다른 분석이 꼭 필요하다는 사람의 답은 그대로 듣는다."""
    wish = {**FINISH, "finish": {**FINISH["finish"], "analysis": "cluster"}}
    for picks in ({"close_code": "나중에"}, {"close_code": "나중에", "꼭 필요한가요": "예측으로"}):
        agent, _ = _agent(monkeypatch, [LOOK, wish], picks=picks)
        out = await agent(_state(put(_frame().to_csv(index=False).encode())))
        assert (out.current_gate == "G1") == (len(picks) == 1)
        out = await agent(_reply(out, {"purpose": "other"}))
        d = saved_diagnosis(out)
        assert out.current_gate == "G1" and d["answers"]["purpose"] == "other" and d["stopped_by_answer"]


async def test_wish_for_another_analysis_is_heard_with_a_target(monkeypatch, put):
    """두 질문이 함께 열려 예측할 열까지 골랐어도, 다른 분석이 꼭 필요하다는 답은 버리지 않는다."""
    wish = {**FINISH, "finish": {**FINISH["finish"], "analysis": "cluster"}}
    agent, _ = _agent(monkeypatch, [LOOK, wish], target=["spend", "fee"], picks={"close_code": "나중에"})
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert {"purpose", "target"} <= set(_open(out))
    out = await agent(_reply(out, {"purpose": "other", "target": "churn"}))
    assert out.current_gate == "G1" and saved_diagnosis(out)["stopped_by_answer"]


async def test_target_chosen_at_upload_survives_a_cut(monkeypatch, put):
    """올릴 때 고른 열은, 조사한 뒤 연결이 끊겼다 다시 진단해도 AI 가 다른 열로 바꾸지 못한다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], target="churn", picks={"close_code": "이미 적혀"})
    down = _failing(monkeypatch, WHEN_TASK)
    out = await agent(_state(put(_frame().to_csv(index=False).encode()), target_column="spend"))
    assert saved_diagnosis(out)["agent"]["cut"]
    down.clear()
    out = await agent(_reply(out, {}))
    assert saved_diagnosis(out)["plan"]["target"] == "spend" and "target" not in saved_diagnosis(out)["decided"]


async def test_few_subjects_with_one_answer_each_go_to_the_person(monkeypatch, put):
    """환자 30명을 30번씩 적고 정답이 환자마다 하나면, 사례가 모자란지는 AI 가 풀어 주지 않는다."""
    df = _frame().drop(columns=["customer_name", "close_code"])
    who = np.arange(len(df)) % 30
    df.insert(0, "patient_id", [f"P{w:03d}" for w in who])
    df["churn"] = who % 2
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"patient_id": "소속이나 분류"})
    out = await agent(_state(put(df.to_csv(index=False).encode()), target_column="churn"))
    assert out.current_gate == "G1" and "entity:patient_id" in _open(out)


async def test_new_target_goes_on_when_nothing_was_removed(monkeypatch, put):
    """예측할 열을 사람이 골라도, 앞에서 뺀 열이 없으면 다시 확인받으려고 멈추지 않는다."""
    df = _frame().drop(columns="close_code")
    agent, _ = _agent(monkeypatch, [LOOK, FINISH, LOOK, FINISH], target=["tenure", "fee"], picks={"'churn'": "나중에"})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    assert "target" in _open(out)
    out = await agent(_reply(out, {"target": "spend"}))
    assert out.current_gate is None and saved_diagnosis(out)["plan"]["target"] == "spend"
    # 앞서 맞힐 열로 보았던 churn 은 새 맞힐 열과 함께 정해지는 값인지 꼭 짚어 묻는다
    # AI 가 두 번 같게 '나중'이라 하면 뺀다
    assert _question(out, "leak:churn")["by"] == "ai" and "churn" in saved_diagnosis(out)["plan"]["exclude"]


async def test_odd_digits_in_an_answer_are_unread_not_an_error(monkeypatch, put):
    from agents.data_diagnosis.own_decisions import _read_picked_option

    assert [_read_picked_option({"answer": x}, ["a", "b"])[0] for x in ("②", "²", "2", 1)] == [None, None, "b", "a"]


async def test_ai_does_not_decide_when_copies_would_leave_too_few_rows(monkeypatch, put):
    """복사된 행을 빼면 50행이 안 되는 자료는, AI 가 '따로 일어난 일'이라고 해도 사람에게 묻는다."""
    df = pd.concat([_frame(45).drop(columns="close_code")] * 10, ignore_index=True)
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"실제로 따로": "모두 따로"})
    out = await agent(_state(put(df.to_csv(index=False).encode()), target_column="churn"))
    assert out.current_gate == "G1" and "copies" in _open(out)


async def test_unread_answer_about_a_column_is_asked_again(monkeypatch, put):
    """언제 적히는 값인지 알아들을 수 없게 답하면 '미리 안다'로 치지 않고, 사람에게 넘기기 전에 다시 묻는다."""
    for pick, left in (("이미 적혀", False), ("나온 뒤에야", True)):
        agent, _ = _agent(monkeypatch, [LOOK, FINISH], late=(), picks={"close_code": "나중에", "spend": pick, "tenure":
                          "이미 적혀", "fee": "이미 적혀"})  # fmt: skip
        monkeypatch.setitem(globals(), "_say_when", lambda text, late: {"1": "모르겠다"})
        out = await agent(_state(put(_frame().to_csv(index=False).encode())))
        d = saved_diagnosis(out)
        assert "spend" not in d["plan"]["exclude"]  # '미리 안다'면 남기고, '나중'이어도 강한 열은 혼자 빼지 않는다
        assert out.current_gate == ("G1" if left else None)
        if left:
            assert "spend" in d["decided"]["future_cols"]["seen"]


async def test_column_without_a_meaningful_name_is_not_judged_by_its_name(monkeypatch, put):
    """이름으로 뜻을 알 수 없으면 언제 적히는 값인지 지어내지 않고, 그렇게 두었다고 알린다."""
    df = _frame().drop(columns=["close_code", "customer_name"]).rename(columns={"tenure": "V1", "fee": "V2"})
    done = {**FINISH, "finish": {**FINISH["finish"], "column_meanings": {}}}
    agent, _ = _agent(monkeypatch, [_look("V1"), done], late=("V1", "V2"))
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert d["plan"]["exclude"] == []
    asked = next(x for x in agent.decisions if _asks(WHEN_TASK, x)).split("[따질 열]\n")[-1]
    assert "'spend'" in asked and "'V1'" not in asked
    # 정답을 잘 맞히는데 뜻을 몰라 따질 수 없는 열은 '없다'로 풀지 않고 사람에게 보인다 — 조용히 남기지 않는다
    assert out.current_gate == "G1" and "future_cols" in _open(out)
    assert "V1" in _question(out, "future_cols")["ai_why"]


async def test_another_analysis_is_asked_about_even_when_the_ai_chose_the_target(monkeypatch, put):
    """예측할 열을 AI 가 골랐으면, 조사하고 '묶기가 맞다'고 한 것을 흘려버리지 않는다."""
    done = {**FINISH, "finish": {**FINISH["finish"], "analysis": "cluster"}}
    body = _frame().drop(columns="close_code").to_csv(index=False).encode()
    agent, _ = _agent(monkeypatch, [LOOK, done], picks={"꼭 필요한가요": "꼭 필요합니다"})
    out = await agent(_state(put(body)))
    assert _open(out) == ["purpose"] and not saved_diagnosis(out)["stopped_by_answer"]
    agent, _ = _agent(monkeypatch, [LOOK, done])
    out = await agent(_state(put(body), target_column="churn"))
    assert "purpose" not in _ids(out) + _ids(out, answered=True), "사람이 고른 열이 먼저다"


async def test_target_settled_by_looking_never_stops_the_analysis(monkeypatch, put):
    """조사해서 정한 예측할 열이 앞에서 정한 답과 부딪혀 멈추게 되면, 그 열은 사람에게 묻는다."""
    df = _frame().drop(columns=["close_code", "customer_name"])
    df["patient_id"] = [f"P{i % 150:03d}" for i in range(900)]
    df["flag"] = np.where((np.arange(900) % 150 < 5) & (np.arange(900) % 2 == 0), "Y", "N")  # 환자 5명에게만 있다
    done = {**FINISH, "finish": {**FINISH["finish"], "target": "flag"}}
    agent, _ = _agent(monkeypatch, [LOOK, done], target=["churn", "flag"], picks={"patient_id": "처음 보는 대상"})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert _question(out, "entity:patient_id")["answer"] == "new", d["decided"]
    assert out.current_gate == "G1" and not d["stopped_by_answer"] and "target" in _open(out)


async def test_tables_that_cannot_be_analyzed_are_not_offered_to_the_ai(monkeypatch, put):
    df = _frame(300).drop(columns=["close_code", "customer_name"])
    small = pd.DataFrame({c: range(i, 49 + i) for i, c in enumerate(("설비", "온도", "압력", "속도", "전류"))})
    agent, _ = _agent(monkeypatch, [LOOK, FINISH])
    out = await agent(_state(put((small.to_csv(index=False) + "\n" + df.to_csv(index=False)).encode())))
    d = saved_diagnosis(out)
    assert d["decided"]["sheet"]["value"] and d["table"]["rows"] == 300
    assert not any("어느 표" in x for x in agent.decisions)


def test_every_question_has_a_way_for_the_ai_to_judge():
    """새 질문을 만들면, AI 가 어떻게 판단할지를 적거나 질문에 적힌 이유만으로 된다고 여기에 밝힌다."""
    from pathlib import Path

    enough = {  # 질문에 적힌 이유와 보기만으로 판단한다
        "agent", "comma", "datemixed", "datenumber", "fill", "first_row", "future", "grid", "header_row",
        "hidden_totals", "independent", "long_table", "merged_numbers", "only_ids", "only_time", "rare", "reversed",
        "scale", "side_by_side", "survival", "target_blank", "target_kind", "target_many", "target_tags", "total_rows",
        "unit", "wide_series",
    }  # fmt: skip
    own_way = {"sheet", "target", "future_cols", "meaning", "nameless"}  # 따로 묻는 길이 있는 것
    person_only = {
        "row_date",
        "summary_table",
        "test_rows",
        "shifted_rows",
        "reversals",
    }  # 표를 만든 사람만 안다(for_person)
    not_must = {"understanding", "collection", "blank_words", "target_spelling", "censoring"}  # 기본값으로 두는 것
    found = set()
    for f in Path("pipelines/tabular_ml/diagnosis").glob("*.py"):
        text = f.read_text(encoding="utf-8")
        found |= set(re.findall(r"\.ask_question\(\s*f?\"([a-z_]+)[:\"]", text))
        found |= set(re.findall(r"^    \(\n        \"\w+\", \"(\w+)\"", text, re.M))
    assert len(found) > 30 and found - enough - own_way - person_only - not_must - set(HOW) == set()


def test_safe_answer_must_be_one_of_the_choices():
    from pipelines.tabular_ml.diagnosis.diagnosis_report import DiagnosisReport

    with pytest.raises(ValueError, match="안전한 답"):
        DiagnosisReport({}).ask_question("x", "x", "x", [("a", "A")], blocking=True, safe="b")


def _no_names(n=500):
    """이름도 값도 뜻을 말해 주지 않는 표."""
    rng = np.random.default_rng(5)
    df = pd.DataFrame(rng.normal(size=(n, 6)).round(2), columns=[f"열{i}" for i in range(1, 7)])
    return df.assign(열7=(df["열1"] + rng.normal(size=n) > 0).astype(int))


async def test_a_table_that_says_nothing_is_asked_about_with_one_question(monkeypatch, put):
    """실마리가 없으면 조사를 시작하기 전에 '어떤 자료인가요?' 하나만 묻고, 답을 들으면 그 글로 처음부터 다시 본다."""
    look, done = _look("열1", "열7"), {**FINISH, "finish": {**FINISH["finish"], "target": "열7"}}
    agent, prompts = _agent(monkeypatch, [look, done], target="열7", meanings={})
    out = await agent(_state(put(_no_names().to_csv(index=False).encode())))
    assert (
        _open(out) == ["about_data"]
        and saved_diagnosis(out)["verdict"]["reasons"] == ["어떤 자료인가요?"]
        and not prompts
        and "target" not in saved_diagnosis(out)["decided"]  # 답을 듣기 전에는 맞힐 열을 짐작하지 않는다
        and saved_diagnosis(out)["before_ai"]
    )
    told = "설비 점검 기록이고 열7 은 고장 여부입니다. " + "설비마다 온도와 압력을 적었습니다. " * 4
    agent.understanding.clear()
    out = await agent(_reply(out, {"about_data": told}))
    d = saved_diagnosis(out)
    assert out.error is None and d["target"]["name"] == "열7" and "about_data" not in _open(out)
    assert all("설비 점검 기록이고 열7" in x for x in agent.understanding) and prompts
    assert d["notes"]["about"].startswith("설비 점검 기록") and d["answers"]["about_data"].startswith("설비 점검 기록")
    agent.understanding.clear()
    again = await agent(_reply(out, d["answers"]))  # 같은 답이 또 와도 처음부터 다시 보지 않는다
    assert again.error is None and not any(_asks(COLUMNS_TASK, x) for x in agent.understanding)


async def test_a_field_guessed_only_from_short_names_is_asked_with_the_guesses(monkeypatch, put):
    """lfp · k5 처럼 줄임말뿐이면, 짐작한 자료들을 보기로 보이고 조사 전에 묻는다. 고른 답으로 처음부터 다시 본다."""
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"lfp": rng.integers(0, 2, 400), "k5": rng.integers(0, 3, 400), "wc": rng.integers(0, 2, 400),
                       "lwg": rng.normal(1, 0.5, 400).round(3), "inc": rng.normal(20, 9, 400).round(2)})  # fmt: skip
    about = {"domain": "의료", "what": "유전자 임상 자료", "row": "환자", "who": None, "other": "기혼 여성 노동 조사"}
    done = {**FINISH, "finish": {**FINISH["finish"], "target": "lfp"}}
    agent, prompts = _agent(monkeypatch, [_look("lfp"), done], target="lfp", about=about, meanings={})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    q = next(q for q in saved_diagnosis(out)["questions"] if q["id"] == "about_data")
    assert _open(out) == ["about_data"] and not prompts, "조사하기 전에 묻는다"
    assert [o["value"] for o in q["options"]] == ["유전자 임상 자료", "기혼 여성 노동 조사"]
    agent.understanding.clear()
    out = await agent(_reply(out, {"about_data": "기혼 여성 노동 조사"}))
    d = saved_diagnosis(out)
    assert out.error is None and "about_data" not in _open(out) and d["target"]["name"] == "lfp"
    assert all("기혼 여성 노동 조사" in x for x in agent.understanding), "고른 답으로 열의 뜻을 다시 읽는다"


async def test_ranges_that_could_not_be_weighed_are_said_so(monkeypatch, put):
    """있을 수 있는 값의 범위를 AI 에게 듣지 못하면, 따져 보았다고 넘기지 않고 주의로 남긴다."""
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], ranges={})
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert "따져 보지 못했습니다" in json.dumps(saved_diagnosis(out), ensure_ascii=False)
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], ranges={"fee": "[0, 999]", "tenure": None})
    out = await agent(_state(put(_frame().to_csv(index=False).encode())))
    assert "따져 보지 못했습니다" not in json.dumps(saved_diagnosis(out), ensure_ascii=False)


async def test_not_knowing_what_the_table_is_does_not_block(monkeypatch, put):
    look, done = _look("열1", "열7"), {**FINISH, "finish": {**FINISH["finish"], "target": "열7"}}
    agent, prompts = _agent(monkeypatch, [look, done], target="열7", meanings={})
    out = await agent(_state(put(_no_names().to_csv(index=False).encode())))
    out = await agent(_reply(out, {"about_data": "unknown"}))
    assert prompts and saved_diagnosis(out)["target"]["name"] == "열7" and "about_data" not in _open(out)


async def test_readable_tables_are_never_asked_what_they_are(monkeypatch, put):
    df = _no_names().assign(열7=lambda d: np.where(d["열7"] == 1, "합격", "탈락"))  # 맞힐 값이 스스로 말해 준다
    done = {**FINISH, "finish": {**FINISH["finish"], "target": "열7"}}
    agent, _ = _agent(monkeypatch, [_look("열1", "열7"), done], target="열7", meanings={})
    assert "about_data" not in _open(await agent(_state(put(df.to_csv(index=False).encode()))))


async def test_a_computed_target_is_weighed_once_more(monkeypatch, put):
    rng = np.random.default_rng(6)
    df = pd.DataFrame(
        {"수량": rng.integers(1, 9, 600), "단가": rng.integers(10, 99, 600) * 100, "할인": rng.normal(size=600)}
    )
    df = df.assign(금액=df["수량"] * df["단가"], 재구매=(df["할인"] + rng.normal(size=600) > 0).astype(int))
    done = {**FINISH, "finish": {**FINISH["finish"], "target": "재구매"}}
    agent, prompts = _agent(
        monkeypatch, [_look("수량", "재구매"), done], target="금액", meanings={}, recheck={"target": "재구매"}
    )
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert d["target"]["name"] == "재구매" and sum(_asks(RECHECK_TASK, x) for x in agent.decisions) == 1
    assert "'재구매' (으)로 정해졌습니다" in prompts[0]
    agent, _ = _agent(monkeypatch, [_look("수량"), done], target="금액", meanings={}, recheck={"target": None})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    assert "target" in _open(out)  # 맞힐 값이 없다고 보면 사람에게 묻는다
    for kept in ({"target": "금액"}, None):  # 그대로 두자고 하거나, 다시 따지다 끊겨도 계산의 의심은 사람이 푼다
        agent, _ = _agent(monkeypatch, [_look("수량"), done], target="금액", meanings={}, recheck=kept or {})
        if kept is None:
            _failing(monkeypatch, RECHECK_TASK[:30])
        out = await agent(_state(put(df.to_csv(index=False).encode())))
        assert "target" in _open(out) and saved_diagnosis(out)["verdict"]["level"] == "hold"


async def test_dates_alone_are_known_but_cannot_be_predicted_yet(monkeypatch, put):
    """날짜와 값뿐인 자료 — 파악은 끝내고, 왜 예측할 수 없는지와 바꾸는 방법을 알린다. 사람이 바꿀 수 있다."""
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {"날짜": pd.date_range("2023-01-01", periods=500), "매출": rng.normal(90_000, 9_000, 500).round()}
    )
    done = {**FINISH, "finish": {**FINISH["finish"], "target": "매출"}}
    agent, _ = _agent(monkeypatch, [_look("매출"), done, _look("매출"), done], target="매출", meanings={})
    out = await agent(_state(put(df.to_csv(index=False).encode())))
    assert _open(out) == ["only_time"]
    stopped = await agent(_reply(out, {"only_time": "stop"}))
    d = saved_diagnosis(stopped)
    assert d["beyond"] and d["description"]["ready"] == "known" and "더해 다시 올리면" in d["verdict"]["reasons"][0]
    end = next(s for s in d["scenes"] if s["id"] == "verdict")
    assert "파악은 끝났어요" in end["title"] and any("하루 간격" in x for x in end["data"]["facts"])
    go = saved_diagnosis(await agent(_reply(stopped, {"only_time": "go"})))
    assert not go["beyond"] and not go["stopped_by_answer"]


def _status_copy(n=500):
    """'계정상태' 가 정답(해지여부)을 5% 만 어긋나게 다시 적은 열이다."""
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, n)
    status = np.where((y == 1) ^ (rng.random(n) < 0.05), "해지", "정상")
    return pd.DataFrame({"나이": rng.integers(20, 70, n), "월요금": rng.normal(50, 10, n).round(1),
                         "가입개월": rng.integers(1, 60, n), "계정상태": status, "해지여부": y})  # fmt: skip


def _plain_names(text):
    """이름이 그대로 뜻인 열 — '확인됨' 이 되어도 정답이 새는지는 따로 확인해야 한다."""
    asked = re.findall(r"^(\d+)\) '(.+?)'", text.split("\n[열]\n")[-1], re.M)
    kinds = {"계정상태": "category", "해지여부": "yesno"}
    return {
        i: {"meaning": c.replace("상태", " 상태"), "type": kinds.get(c, "amount"), "from": "name"} for i, c in asked
    }


async def test_a_column_that_nearly_repeats_the_answer_is_not_let_go_by_the_ai(monkeypatch, put):
    """뜻이 분명한 열이라도, 혼자서 정답을 거의 맞히면 AI 가 '미리 안다'고 해서 넘어가지 않는다 — 사람에게 묻는다."""
    check = {"thought": "타깃부터", "actions": [{"tool": "check_target", "args": {"name": "해지여부"}}]}
    finish = {**FINISH, "finish": {**FINISH["finish"], "target": "해지여부"}}
    agent, _ = _agent(monkeypatch, [check, finish], target="해지여부", meanings=_plain_names,
                      picks={"예측하기 전에": "미리 압니다"}, pick_topic=False)  # fmt: skip
    out = await agent(_state(put(_status_copy().to_csv(index=False).encode())))
    d = saved_diagnosis(out)
    assert d["understood"]["columns"]["계정상태"]["state"] == "sure"
    assert d["verdict"]["level"] == "hold" and "leak:계정상태" in _open(out)


_ABOUT_NOTE = "병원 퇴원 환자의 30일 안 재입원 기록입니다"
_TOLD = {"열1": "입원 일수", "열2": "나이", "열3": "이전 입원 횟수", "열4": "당화혈색소", "열5": "30일 안 재입원 여부"}


def _readmissions(n=600):
    rng = np.random.default_rng(5)
    days, age, before = rng.integers(1, 20, n), rng.integers(20, 90, n), rng.integers(0, 6, n)
    y = (0.15 * days + 0.6 * before + rng.normal(0, 1.5, n) > 3).astype(int)
    return pd.DataFrame({"a": days, "b": age, "c": before, "d": rng.normal(7, 1, n).round(1), "e": y})


async def test_a_note_written_during_the_run_fills_the_columns_that_had_no_name(monkeypatch, put):
    """제목 줄이 없는 표 — 처음에는 실마리가 없어 묻지 않은 열도, 진단 중에 적어 준 글로 다시 파악한다."""
    import agents.data_diagnosis.data_diagnosis_agent as module
    from tools.person_notes import PersonNotes

    def meanings(text):
        asked = re.findall(r"^(\d+)\) '(.+?)'", text.split("\n[열]\n")[-1], re.M)
        return {i: {"meaning": _TOLD[c] if _ABOUT_NOTE in text else None, "type": "amount", "from": "values"}
                for i, c in asked}  # fmt: skip

    check = {"thought": "타깃부터", "actions": [{"tool": "check_target", "args": {"name": "열5"}}]}
    finish = {**FINISH, "finish": {**FINISH["finish"], "target": "열5"}}
    agent, _ = _agent(monkeypatch, [check, finish], target="열5", meanings=meanings, pick_topic=False)
    heard = []

    def load(job):  # 시작할 때와 뜻을 파악할 때는 아직 글이 없다 — 그 뒤에 도착한다
        heard.append(job)
        return PersonNotes(_ABOUT_NOTE, "", 5) if len(heard) > 2 else PersonNotes()

    monkeypatch.setattr(module, "load_notes", load)
    out = await agent(_state(put(_readmissions().to_csv(index=False, header=False).encode())))
    d = saved_diagnosis(out)
    assert {c: k["meaning"] for c, k in d["understood"]["columns"].items()} == _TOLD
    assert d["plan"]["target"] == "열5" and d["verdict"]["level"] != "hold"
