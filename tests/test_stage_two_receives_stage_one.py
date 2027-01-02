"""1단계가 알아낸 것이 2단계 자료와 학습할 표에 실제로 닿는지."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ada.core.stage_records import records_before
from ada.core.state import PipelineState
from agents.eda_agent import task_of_whole_table
from agents.gates.analysis_proposer import (
    AnalysisProposerAgent,
    _keep_to_topic,
    _learned_in_stage_one,
    _list_left_to_check,
)
from agents.handlers import table_and_chart_io
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import make_learning_table
from pipelines.tabular_ml.diagnosis.data_description import _CARRIED_PLAN
from tests.diagnosis_fakes import table
from tests.test_diagnosis_session import Service
from tools import file_store
from tools.table_reader import read_table

PLAN = {"target": "수리비", "rename": {"수리비": "repair_cost", "닫은날": "closed_on"}}


def test_left_out_columns_and_two_valued_target_are_only_in_the_learning_table():
    whole = pd.DataFrame({"repair_cost": [0.0, 30.0, None, 0.0], "closed_on": list("abcd"), "age": [1, 2, 3, 4]})
    plan = {**PLAN, "leave_out": ["닫은날"], "target_aim": {"column": "수리비", "value": 0, "aim": "whether"}}
    learned = make_learning_table(whole, plan)
    assert list(learned.columns) == ["repair_cost", "age"]
    assert learned["repair_cost"].tolist()[:2] == ["0", "0 아님"] and pd.isna(learned["repair_cost"][2])
    assert list(whole.columns) == ["repair_cost", "closed_on", "age"] and whole["repair_cost"][1] == 30


@pytest.mark.parametrize(("column", "aim"), [("수리비", ""), ("수리비", "all"), ("다른 열", "whether")])
def test_table_is_not_changed_without_a_reason(column, aim):
    whole = pd.DataFrame({"repair_cost": [0, 30], "closed_on": ["a", "b"]})
    said = {"column": column, "value": 0, "aim": aim}
    pd.testing.assert_frame_equal(make_learning_table(whole, {**PLAN, "target_aim": said}), whole)


def test_target_is_never_left_out():
    whole = pd.DataFrame({"repair_cost": [0, 30]})
    assert list(make_learning_table(whole, {**PLAN, "leave_out": ["수리비"]}).columns) == ["repair_cost"]


def _make_state(**diagnosis):
    return PipelineState(
        job_id="j",
        file_id="f",
        category="tabular_ml",
        task="classification",
        category_extras={"tabular": {"diagnosis": diagnosis}},
    )


def test_eda_shows_the_size_even_when_learning_two_values():
    assert task_of_whole_table(_make_state(target={"event": {"not": 0}})) == "regression"
    assert task_of_whole_table(_make_state(target={})) == "classification"


def test_only_doubtful_columns_can_be_left_out_and_a_person_decides():
    plan = {**PLAN, "look_into": {"닫은날": "끝난 뒤에 적음"}}
    state = _make_state(plan=plan, target_options=["수리비"])
    chosen = AnalysisProposerAgent()._apply_choice(state, {"adopted_rank": 1, "leave_out": ["닫은날", "age"]}, [])
    assert chosen.category_extras["tabular"]["diagnosis"]["plan"]["leave_out"] == ["닫은날"]
    silent = AnalysisProposerAgent()._apply_choice(state, {"adopted_rank": 1}, [])
    assert not silent.category_extras["tabular"]["diagnosis"]["plan"].get("leave_out"), "말하지 않은 열은 빼지 않는다"


def test_what_is_left_to_check_is_told_with_new_names():
    plan = {
        **PLAN,
        "look_into": {"닫은날": "끝난 뒤에 적음"},
        "relations": {"a": {"columns": ["닫은날", "age"], "text": "3줄이 거꾸로"}},
        "target_aim": {"column": "수리비", "value": 0, "aim": "whether"},
        "later": ["같은 고객이 여러 줄"],
        "blank_why": {"닫은날": {"why": "아직 끝나지 않음", "by": "ai"}},
        "kind_numbers": ["age"],
    }
    said = "\n".join(_list_left_to_check(plan))
    for word in ("closed_on", "3줄이 거꾸로", "그 값인지 아닌지를", "같은 고객이 여러 줄", "아직 끝나지 않음", "age"):
        assert word in said
    assert _list_left_to_check({}) == []


async def test_everything_stage_one_found_reaches_stage_two(tmp_path, monkeypatch):
    service = Service(tmp_path, table(), monkeypatch)
    await service.run()
    await service.finish()
    state = PipelineState(**service.state)
    plan, record = service.report["plan"], dict(records_before(state, 2))[1]
    assert "closed_fee" in plan["look_into"], "이 표에는 결과를 알려 주는 열이 있다"
    for key in set(plan) & set(_CARRIED_PLAN):
        assert record["plan"][key] == plan[key], key
    assert len(record["walk"]) == len(service.records.done)
    assert any("closed_fee" in x for x in _learned_in_stage_one(state)["left_to_check"])

    monkeypatch.setattr(file_store, "load_raw_table", lambda state, sheet=None: read_table(service.body, "csv"))
    state = AnalysisProposerAgent()._apply_choice(state, {"adopted_rank": 1, "leave_out": ["closed_fee"]}, [])
    learned = table_and_chart_io.load_dataframe_from_state(state)
    whole = table_and_chart_io.load_dataframe_from_state(state, for_learning=False)
    assert "closed_fee" not in learned.columns and "closed_fee" in whole.columns
    assert state.target_column in learned.columns


def test_stage_two_ignores_targets_that_do_not_exist():
    state = PipelineState(
        job_id="j", file_id="f", category="tabular_ml", target_column="churn",
        category_extras={"tabular": {"diagnosis": {"target_options": ["churn", "spend"]}}},
    )  # fmt: skip
    gate = AnalysisProposerAgent()
    cards = [
        {"id": 1, "title": "가격 예측", "target_column": "price"},
        {"id": 2, "title": "매출", "target_column": "spend"},
    ]
    assert gate._apply_choice(state, {"adopted_rank": 1}, cards).target_column == "churn"
    assert gate._apply_choice(state, {"adopted_rank": 2}, cards).target_column == "spend"


def test_stage_two_cannot_aim_at_another_column():
    state = PipelineState(job_id="j", file_id="f", category="tabular_ml", target_column="churn")
    options = [{"id": 1, "target_column": "fee"}, {"id": 2}]
    assert [o["target_column"] for o in _keep_to_topic(state, options)] == ["churn", "churn"]


def test_direction_cards_made_for_an_older_diagnosis_are_not_reused():
    pytest.importorskip("fastapi")
    from api.routes.pipeline import _direction_cache_get

    class _Hash:
        def hget(self, key, topic):
            return json.dumps({"status": "done", "topic": topic, "proposals": [1], "mark": "old"})

    assert _direction_cache_get(_Hash(), "j", "주제", "old")["proposals"] == [1]
    assert _direction_cache_get(_Hash(), "j", "주제", "new") is None
