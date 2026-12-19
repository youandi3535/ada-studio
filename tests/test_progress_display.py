"""agents.data_diagnosis.progress_display — 화면 표시는 실패해도 조용히 넘어가므로, 실제로 뜨는지 여기서 확인한다."""

from __future__ import annotations

import json

import pytest

from ada.core.state import PipelineState
from ada.security.pii_masking import Masker
from agents.data_diagnosis.diagnosis_tools import TOOL_LABEL, DiagnosisTools
from agents.data_diagnosis.progress_display import announce_next_screen, publish_questions, publish_steps

JOB = "00000000-0000-0000-0000-0000000000d2"


@pytest.fixture
def screen(monkeypatch):
    """화면으로 나간 것을 모은다."""
    import orchestrator.runner as runner

    class Redis(dict):
        def set(self, key, value, ex=None):
            self[key] = value

    sent = {"parts": [], "progress": [], "redis": Redis()}
    monkeypatch.setattr(runner, "publish_stage_partial", lambda job, part: sent["parts"].append(part))
    monkeypatch.setattr(runner, "publish_progress", lambda *a, progress: sent["progress"].append(progress))
    monkeypatch.setattr(runner, "get_redis", lambda: sent["redis"])
    return sent


def test_steps_and_progress_reach_the_screen(screen):
    steps = [{"step": 1}, {"step": 2}]
    publish_steps(JOB, steps[:1], 10)
    publish_steps(JOB, steps, 10)
    assert screen["parts"][-1] == {"diagnosis_steps": steps}
    assert len(screen["progress"]) == 2 and screen["progress"][0] < screen["progress"][1]


def test_questions_reach_the_screen(screen):
    waiting = {"id": "leak:fee", "blocking": True, "answer": None}
    answered = {"id": "leak:code", "blocking": True, "answer": "known"}
    publish_questions(JOB, {"questions": [waiting, answered], "verdict": {"level": "hold"}}, 3)
    assert screen["parts"] == [{"diagnosis_questions": {"round": 3, "items": [waiting]}}]


def test_next_screen_is_announced(screen):
    state = PipelineState(job_id=JOB, user_id="u", file_id="f", category="tabular_ml", target_column="churn")
    announce_next_screen(state.with_update(data_profile={"rows": 7}))
    payload = json.loads(screen["redis"][f"ada:gate_data:{JOB}"])
    assert (payload["gate"], payload["target_column"], payload["data_profile"]["rows"]) == ("G2", "churn", 7)
    assert screen["redis"][f"ada:category:{JOB}"] == "tabular_ml"


def test_every_tool_has_a_label():
    import pandas as pd

    from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose

    df = pd.DataFrame({"a": range(60), "churn": [0, 1] * 30})
    kit = DiagnosisTools(df, {}, diagnose(df, {}, target="churn"), Masker({}))
    assert {t.name for t in kit.tools()} == set(TOOL_LABEL)
