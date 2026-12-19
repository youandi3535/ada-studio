"""Prometheus metrics + SelfLearning 자동인덱스.

DoD:
    - render_metrics() 가 ada_agent_duration_seconds 라벨을 노출
    - 작업 증류(distill_job_to_memory) 후 KBRAG.index_lesson 자동 호출
"""

from __future__ import annotations

from typing import Any

import pytest


# ----- 1) Prometheus exposition 에 ada_agent_duration_seconds 노출 ----------------
def test_metrics_exposes_agent_duration():
    from ada.observability.metrics import (
        ada_agent_duration_seconds,
        record_agent_run,
        render_metrics,
    )

    # 메트릭 한 번 기록
    record_agent_run("DataDiagnosisAgent", 0.123, error_type=None)
    record_agent_run("DataDiagnosisAgent", 1.5, error_type="ValueError")
    body = render_metrics()
    text = body.decode("utf-8")
    assert "ada_agent_duration_seconds" in text
    assert "DataDiagnosisAgent" in text
    # 에러 카운터도 노출
    assert "ada_agent_errors_total" in text
    # ada_jobs_active gauge
    assert "ada_jobs_active" in text


# ----- 5) 작업 증류 후 index_lesson 자동 호출 -----------------------------
async def test_self_learning_auto_indexes_lessons(monkeypatch):
    """distill_from_job 이 created_kb_ids+summaries 를 반환하면 KBRAG.index_lesson 이 호출된다."""
    from agents.self_learning import distill_job_to_memory

    class FakeSession:
        async def add(self, *a, **k):
            return None

        async def flush(self):
            return None

        async def get(self, *a, **k):
            return None

        async def scalar(self, *a, **k):
            return None

    class FakeMemory:
        def __init__(self, session):
            self.session = session

        async def distill_from_job(self, job_id):
            return {"created_kb_ids": ["uuid-1"], "summaries": {"uuid-1": "이번 학습에서 SHAP 비대칭..."}}

    indexed: list[tuple] = []

    class FakeRAG:
        def __init__(self, session):
            self.session = session

        async def index_lesson(self, kb_id, summary):
            indexed.append((kb_id, summary))

    # 모듈 패치

    monkeypatch.setattr("ada.memory.distiller.SelfLearningMemory", FakeMemory)
    monkeypatch.setattr("ada.memory.rag.KBRAG", FakeRAG)

    await distill_job_to_memory(FakeSession(), "00000000-0000-0000-0000-000000000001")

    assert indexed == [("uuid-1", "이번 학습에서 SHAP 비대칭...")]
