"""여러 파일을 함께 올린 뒤 1단계 전체 — 기준 표 고르기 → 이을지 사람에게 묻기 → 합친 표로 진단 → 뒤 단계도 같은 표."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.saved_diagnosis import saved_diagnosis
from agents.handlers.table_and_chart_io import load_dataframe_from_state
from tests.test_data_diagnosis_agent import FINISH, LOOK, _agent, _first_choice, _frame, _open, _reply, _state
from tools.file_bundle import make_bundle
from tools.table_combine import base_of


@pytest.fixture(autouse=True)
def _no_redis(monkeypatch):
    import orchestrator.runner as runner

    def off():
        raise ConnectionError("redis off")

    monkeypatch.setattr(runner, "get_redis", off)


@pytest.fixture
def put():
    from tools.file_store import get_store

    def _put(body: bytes, name: str) -> str:
        fid = f"f{abs(hash(body)) % 10**10}"
        path = get_store().root / "uploads" / fid / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return fid

    return _put


def _bundle():
    main = _frame().assign(customer_id=np.arange(900) % 300 + 1)
    region = pd.DataFrame({"customer_id": np.arange(1, 301), "region": np.where(np.arange(300) % 2, "서울", "부산")})
    body, _ = make_bundle(
        [("main.csv", main.to_csv(index=False).encode()), ("regions.csv", region.to_csv(index=False).encode())],
        100 * 2**20,
    )
    return body, main, region


async def test_the_join_is_asked_to_the_person_and_every_stage_reads_the_combined_table(monkeypatch, put):
    body, main, region = _bundle()
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"어느 표": "main.csv"})
    out = await agent(_state(put(body, "bundle-2files.zip")))
    d = saved_diagnosis(out)
    assert "combine:regions.csv" in _open(out)  # AI 는 잇기를 정하지 않는다 — 사람에게 남는다
    q = next(q for q in d["questions"] if q["id"] == "combine:regions.csv")
    assert "customer_id" in q["title"] and "100%" in q["why"]
    assert base_of(d["plan"]["sheet"]) == "main.csv"

    answers = {"combine:regions.csv": "join", "leak:close_code": "later"}
    for _ in range(3):  # 이은 뒤 새로 생긴 질문까지 사람이 답한다
        d = saved_diagnosis(out)
        answers |= {
            q["id"]: _first_choice(q)
            for q in d["questions"]
            if q["blocking"] and q["answer"] is None and q["id"] not in answers
        }
        out = await agent(_reply(out, answers))
        if out.current_gate is None:
            break
    d = saved_diagnosis(out)
    assert out.current_gate is None and out.error is None, d["verdict"]
    assert "regions.csv" in d["plan"]["sheet"] and base_of(d["plan"]["sheet"]) == "main.csv"
    table = load_dataframe_from_state(out)  # 뒤 단계가 읽는 표에도 이은 열이 있다(이름은 영어 소문자)
    assert "region" in table.columns and len(table) == len(main)
    assert set(out.data_profile["columns"]) == set(table.columns)


async def test_saying_no_to_the_join_analyses_the_main_table_alone(monkeypatch, put):
    body, main, _ = _bundle()
    agent, _ = _agent(monkeypatch, [LOOK, FINISH], picks={"어느 표": "main.csv"})
    out = await agent(_state(put(body, "bundle-2files.zip")))
    answers = {"combine:regions.csv": "skip", "leak:close_code": "later"}
    for _ in range(3):
        d = saved_diagnosis(out)
        answers |= {
            q["id"]: _first_choice(q)
            for q in d["questions"]
            if q["blocking"] and q["answer"] is None and q["id"] not in answers
        }
        out = await agent(_reply(out, answers))
        if out.current_gate is None:
            break
    d = saved_diagnosis(out)
    assert out.current_gate is None, d["verdict"]
    assert d["plan"]["sheet"] == "main.csv"
    table = load_dataframe_from_state(out)
    assert "region" not in table.columns and len(table) == len(main)
    assert any("regions.csv" in f["text"] for f in d["findings"] if f["code"] == "not_combined")  # 말없이 버리지 않는다
