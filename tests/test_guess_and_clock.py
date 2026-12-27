"""1단계가 짐작을 사실처럼 넘기지 않는지, 같은 표면 기계가 바쁜지와 상관없이 같은 곳에서 일을 줄이는지."""

from __future__ import annotations

import time

import pytest

from agents.data_diagnosis import time_plan
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.topic_choice import picked_topic
from agents.gates.analysis_proposer import _short
from agents.tool_use_loop import ToolUsingAgent
from pipelines.tabular_ml.diagnosis.data_description import domain_confirmed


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
    assert domain_confirmed(_report(**extra)) is sure


def test_domain_ok_from_the_topic_popup_is_kept_with_the_topic():
    previous = {"topics": [{"title": "이탈 예측", "target": "churn", "why": "", "by": "ai"}]}
    got = picked_topic({"topic": {"pick": 1, "domain_ok": "통신"}}, previous)
    assert got["domain_ok"] == "통신" and got["target"] == "churn"
    assert "domain_ok" not in picked_topic({"topic": {"pick": 1}}, previous)
    assert "domain_ok" not in picked_topic({"topic": {"pick": 1, "domain_ok": True}}, previous)  # 분야 글만 받는다


def test_unconfirmed_domain_does_not_reach_report_sentences():
    from types import SimpleNamespace

    from pipelines.tabular_ml.diagnosis import data_profile_and_card as card

    seen = {}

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
        card.contribute_dataset_and_domain(
            _Agent(), SimpleNamespace(), _Table(), {}, {"rows": 1, "cols": 1}, domain, _Masker()
        )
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
# 시계: 판단은 어림 시간, 벽시계는 안전장치만
# ---------------------------------------------------------------------------
def test_slow_machine_does_not_change_where_work_is_cut(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(time_plan.time, "monotonic", lambda: now[0])
    clock = time_plan.Clock()
    clock.spend("질문 " * 50, "답 " * 20)
    used = clock.used
    now[0] += 225  # 기계가 아주 느렸다 — 그래도 강제 멈춤(255초) 전이면 판단은 어림 시간대로
    assert not clock.past(time_plan.WRAP_UP) and clock.used == used and not clock.time_cut
    # 판단은 어림 시간대로지만, 남은 시간(275 − 225초)보다 길게 답을 기다리지는 않는다
    assert clock.for_one_answer() == 50
    now[0] += 60
    assert clock.past(time_plan.MEANINGS_BRIEFLY) and clock.time_cut
    clock = time_plan.Clock(wall=260)
    assert clock.stopped()
    clock.step = "S13"  # 맨 끝에 꼭 할 일(영어 열 이름)에는 남겨 둔 시간이 있다 — 그래도 300초를 넘기지 않는다
    assert (
        not clock.stopped() and clock.for_one_answer() == time_plan.NAMES_ANSWER_BY - 260
    )  # 주제를 고를 시간은 남긴다
    clock.finishing = True  # 주제까지 정해졌으면 맨 끝까지 쓴다
    assert not clock.stopped() and clock.for_one_answer() == time_plan.LAST_ANSWER_BY - 260


def test_estimate_grows_with_what_is_sent_and_answered():
    small, big = time_plan.call_seconds("a" * 100, "b" * 10), time_plan.call_seconds("a" * 10000, "b" * 1000)
    assert 3 < small < big and time_plan.call_seconds("한" * 100) > time_plan.call_seconds("a" * 100)


async def test_resent_question_is_counted_once_and_saved_answers_count_the_same(monkeypatch):
    calls = []

    async def fake(self, system, prompt, *, max_tokens, earlier=()):
        calls.append(prompt)
        if prompt == "늦음" and calls.count(prompt) == 1:
            raise TimeoutError("멈춤")
        return '{"answer": 1}'

    monkeypatch.setattr(ToolUsingAgent, "_ask_once", fake)
    agent = DataDiagnosisAgent()
    await agent._ask_once("규칙", "질문", max_tokens=100)
    one = agent._clock.used
    with pytest.raises(TimeoutError):
        await agent._ask_once("규칙", "늦음", max_tokens=100)
    after_fail = agent._clock.used
    await agent._ask_once("규칙", "늦음", max_tokens=100)  # 시간 초과 뒤 다시 보낸 것 — 세지 않는다
    assert agent._clock.used == after_fail > one and agent._clock.calls == 2
    other = DataDiagnosisAgent()  # 같은 질문을 다른 때 다시(저장 답이든 아니든) — 같은 만큼
    await other._ask_once("규칙", "질문", max_tokens=100)
    assert other._clock.used == one
    assert time.monotonic()  # 벽시계는 판단에 쓰지 않았다
