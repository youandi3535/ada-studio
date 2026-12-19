"""1단계를 실행기(_invoke / _resume)까지 묶어 돌린다 — DB 없이, Redis 는 메모리로, 진단 AI 의 답은 가짜로."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ada.core.state import PipelineState

JOB = "00000000-0000-0000-0000-0000000000e1"


class _MemoryRedis:
    def __init__(self):
        self.data: dict[str, str] = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, **_):
        if _.get("nx") and key in self.data:
            return None
        self.data[key] = value
        return True

    def delete(self, *keys):
        for k in keys:
            self.data.pop(k, None)

    def __getattr__(self, name):
        return lambda *a, **k: None


@pytest.fixture
def redis(monkeypatch):
    pytest.importorskip("langgraph")
    import orchestrator.graph as graph
    import orchestrator.runner as runner
    from agents.base import BaseAgent
    from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent

    r = _MemoryRedis()
    monkeypatch.setattr(runner, "get_redis", lambda: r)

    async def nothing(*a, **k):
        return None

    for name in ("_set_job_terminal", "_finalize_failed", "_stage_eta_now"):
        monkeypatch.setattr(runner, name, nothing)

    async def no_llm(self, **kw):
        raise RuntimeError("no llm")

    monkeypatch.setattr(BaseAgent, "_call_llm", no_llm)

    async def looked(self, **kw):  # 1단계 에이전트만 연결돼 있다 — 행을 한 번 보고 조사를 끝낸다
        if "번째 차례 — 당신]" not in kw["user_prompt"]:
            return json.dumps({"thought": "행부터 본다", "actions": [{"tool": "show_rows", "args": {"start": 0}}]})
        finish = {"summary": "고객 기록", "target": None, "late_columns": [], "column_meanings": {}}
        return json.dumps({"thought": "확인 끝", "finish": finish}, ensure_ascii=False)

    monkeypatch.setattr(DataDiagnosisAgent, "_call_llm", looked)

    class _NoDB:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(graph, "_agent_session_cm", lambda agent: _NoDB())
    return r


def _upload(df: pd.DataFrame, fid: str) -> str:
    from tools.file_store import get_store

    path = get_store().root / "uploads" / fid / "data.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return fid


def _frame(n=900):
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (a + b + rng.normal(0, 1, n) > 0).astype(int)
    return pd.DataFrame({"tenure": (a * 10 + 40).round(1), "fee": (b * 5 + 60).round(2), "churn": y, "closed": y * 3})


async def _start(redis, fid, target="unknown"):
    from orchestrator.runner import _invoke, _resume

    await _invoke(job_id=JOB, state=PipelineState(job_id=JOB, file_id=fid, category="pending"), resume=False)
    gate = json.loads(redis.get(f"ada:gate_data:{JOB}"))
    if gate["diagnosis"].get("before_ai"):  # 예측할 열을 조사 전에 먼저 묻는다
        assert [q["id"] for q in gate["diagnosis"]["questions"]][0] == "target"
        await _resume(job_id=JOB, gate_response={"gate": "G1", "choice": {"answers": {"target": target}}})
    return json.loads(redis.get(f"ada:gate_data:{JOB}")), json.loads(redis.get(f"ada:progress:{JOB}"))


async def test_upload_stops_at_stage_one_then_answer_reaches_stage_two(redis):
    from orchestrator.runner import _resume

    gate, progress = await _start(redis, _upload(_frame(), "e2e1"))
    assert gate["gate"] == "G1" and progress["status"] == "awaiting_user"
    assert gate["diagnosis"]["verdict"]["level"] == "hold"

    # 답을 안 하고 진행하면 다시 1단계에서 멈춘다
    await _resume(job_id=JOB, gate_response={"gate": "G1", "choice": {"answers": {}}})
    gate = json.loads(redis.get(f"ada:gate_data:{JOB}"))
    assert gate["gate"] == "G1"

    await _resume(job_id=JOB, gate_response={"gate": "G1", "choice": {"answers": {"leak:closed": "later"}}})
    gate = json.loads(redis.get(f"ada:gate_data:{JOB}"))
    progress = json.loads(redis.get(f"ada:progress:{JOB}"))
    assert gate["gate"] == "G2", gate.get("diagnosis", {}).get("verdict")
    assert progress["status"] == "awaiting_user"
    full = json.loads(redis.get(f"ada:full_state:{JOB}"))
    assert full["target_column"] == "churn" and "closed" not in full["data_profile"]["columns"]

    # 2단계에서 1단계로 되돌아가 답을 바꿔도 다시 판정한다
    await _resume(job_id=JOB, gate_response={"gate": "G1", "choice": {"answers": {"target": "fee"}}})
    full = json.loads(redis.get(f"ada:full_state:{JOB}"))
    assert full["category_extras"]["tabular"]["diagnosis"]["plan"]["target"] == "fee"


async def test_stage_two_never_opens_without_the_agent(redis, monkeypatch):
    """AI 연결이 안 되면 답을 다 해도 1단계에 머물고, 연결된 뒤 '다시 진단'을 누르면 이어진다."""
    from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
    from orchestrator.runner import _resume

    async def no_llm(self, **kw):
        raise RuntimeError("no llm")

    async def press(answers):
        await _resume(job_id=JOB, gate_response={"gate": "G1", "choice": {"answers": answers}})
        return json.loads(redis.get(f"ada:gate_data:{JOB}"))

    with monkeypatch.context() as offline:
        offline.setattr(DataDiagnosisAgent, "_call_llm", no_llm)
        await _start(redis, _upload(_frame(), "e2e4"), target="churn")
        gate = await press({"leak:closed": "later"})
        assert gate["gate"] == "G1" and gate["diagnosis"]["verdict"]["level"] == "hold"
    gate = await press({})
    assert gate["gate"] == "G1" and gate["diagnosis"]["agent"]["status"] == "done"
    assert (await press({}))["gate"] == "G2"


async def test_rejected_table_waits_at_stage_one(redis):
    gate, progress = await _start(redis, _upload(_frame(50), "e2e2"))
    assert gate["gate"] == "G1" and gate["diagnosis"]["verdict"]["level"] == "reject"
    assert progress["status"] == "awaiting_user"


async def test_stage_two_card_with_another_target_goes_back_to_stage_one_then_on(redis):
    """2단계 카드가 다른 열을 예측하자고 하면 그 열로 다시 진단하고, 3단계까지 그 타깃이 유지된다."""
    from orchestrator.runner import _resume

    df = _frame().drop(columns="closed")
    df["region"] = np.where(df["fee"] > 62, "S", np.where(df["fee"] > 58, "B", "D"))
    df["branch"] = df["region"] + "1"
    await _start(redis, _upload(df, "e2e3"))

    async def answer(gate, choice):
        await _resume(job_id=JOB, gate_response={"gate": gate, "choice": choice})
        return json.loads(redis.get(f"ada:gate_data:{JOB}")), json.loads(redis.get(f"ada:full_state:{JOB}"))

    gate, full = await answer("G1", {"answers": {"target": "churn"}})
    assert gate["gate"] == "G2", gate["diagnosis"]["verdict"]
    cards = [
        {"id": 1, "title": "지역", "target_column": "region"},
        {"id": 2, "title": "가격", "target_column": "price"},
    ]

    def put_cards(full):  # 2단계 카드는 API(/gate/G2/directions)가 만들어 여기에 적는다
        full["gate_responses"]["G2"]["proposals"] = cards
        redis.set(f"ada:full_state:{JOB}", json.dumps(full))

    put_cards(full)
    gate, full = await answer("G2", {"adopted_rank": 1})
    assert gate["gate"] == "G1" and gate["diagnosis"]["target"]["name"] == "region"
    need = [q["id"] for q in gate["diagnosis"]["questions"] if q["blocking"] and q["answer"] is None]
    assert "leak:branch" in need
    gate, full = await answer("G1", {"answers": dict.fromkeys(need, "later")})
    assert gate["gate"] == "G2" and full["target_column"] == "region"
    put_cards(full)
    gate, full = await answer("G2", {"adopted_rank": 2})  # 자료에 없는 열 — 받아들이지 않는다
    assert gate["gate"] == "G3" and full["target_column"] == "region"
