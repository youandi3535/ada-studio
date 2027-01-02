"""1단계가 짐작을 사실처럼 넘기지 않는지, 같은 표면 기계가 바쁜지와 상관없이 같은 곳에서 일을 줄이는지."""

from __future__ import annotations

import time

import pytest

from ada.core.state import PipelineState
from agents.data_diagnosis import time_plan
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.time_plan import ONE_ANSWER, seconds_to_wait
from agents.gates.analysis_proposer import _short
from pipelines.tabular_ml.diagnosis.data_description import is_domain_confirmed


def _report(**extra):
    return {"answers": {}, "notes": {"about": "", "goal": "이탈 고객 예측", "version": 0},
            "understood": {"about": {"domain": "통신", "what": "통신사 고객 자료"}}, **extra}  # fmt: skip


# ---------------------------------------------------------------------------
# 분야: 사람이 확인해야 사실이다
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "extra, sure",
    [
        ({}, False),  # 아무 말도 없으면(요청 글 goal 만 있어도) 짐작이다
        ({"answers": {"understanding": "right"}}, True),
        ({"answers": {"understanding": "wrong"}, "domain_ok": "통신"}, False),
        ({"answers": {"about_data": "통신사 해지 고객 자료"}}, True),
        ({"answers": {"about_data": "unknown"}}, False),
        ({"notes": {"about": "통신 고객", "goal": "", "version": 1}}, True),
        ({"domain_ok": "통신"}, True),
        ({"domain_ok": "금융"}, False),  # 확인한 뒤 분야가 바뀌었으면 다시 확인받는다
    ],
)
def test_domain_is_confirmed_only_by_a_person(extra, sure):
    assert is_domain_confirmed(_report(**extra)) is sure


def test_unconfirmed_domain_does_not_reach_report_sentences():
    from pipelines.tabular_ml.diagnosis import data_profile_and_card as card

    seen, state = {}, PipelineState(job_id="j", file_id="f", category="tabular_ml")

    class _Agent:
        def contribute_to_context(self, state, stage, payload):
            seen[stage] = payload
            return state

    for sure in (False, True):
        domain = {
            "domain": "통신",
            "dataset_summary": "고객 해지 자료",
            "column_meanings": {},
            "domain_confirmed": sure,
        }
        card.contribute_dataset_and_domain(_Agent(), state, _Table(), {}, {"rows": 1, "cols": 1}, domain, _Masker())
        assert (seen["domain"]["inferred_industry"] == "통신") is sure
        assert (seen["domain"]["inferred_use_case"] == "고객 해지 자료") is sure


class _Table:
    columns: list[str] = []
    shape = (1, 0)

    def __len__(self):
        return 1


class _Masker:
    def rows(self, rows):
        return rows


def test_guess_tag_survives_cutting():
    assert _short("가" * 80 + " (추측)", 60).endswith(" (추측)") and len(_short("가" * 80 + " (추측)", 60)) == 60
    assert _short("짧은 뜻 (추측)", 60) == "짧은 뜻 (추측)"
    assert _short("나" * 80, 60) == "나" * 60


# ---------------------------------------------------------------------------
# 시계: 쓴 시간을 적기만 한다 — 시간이 모자란다고 일을 줄이지 않는다
# ---------------------------------------------------------------------------
def test_a_slow_machine_changes_only_the_time_that_is_written_down(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(time_plan.time, "monotonic", lambda: now[0])
    clock = time_plan.Clock()
    clock.spend_time("질문 " * 50, "답 " * 20)
    used = clock.used
    now[0] += 4000
    assert clock.used == used and clock.measure_wall_time() == 4000


def test_estimate_grows_with_what_is_sent_and_answered():
    small, big = time_plan.call_seconds("a" * 100, "b" * 10), time_plan.call_seconds("a" * 10000, "b" * 1000)
    assert 3 < small < big and time_plan.call_seconds("한" * 100) > time_plan.call_seconds("a" * 100)


async def test_a_long_answer_is_waited_for_longer(monkeypatch):
    agent, waits = DataDiagnosisAgent(), []

    async def once(self, *_, **__):
        waits.append(self._answer_limit_sec())
        return "{}"

    monkeypatch.setattr(DataDiagnosisAgent, "_ask_or_recall", once)
    await agent._ask_model("규칙", "질문", 100)
    await agent._ask_model("규칙", "질문", 1850)
    assert waits == [ONE_ANSWER, seconds_to_wait(1850)] and waits[1] > 300
