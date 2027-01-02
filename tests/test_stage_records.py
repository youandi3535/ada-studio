"""단계 기록 누적 — 모든 과정·결과가 끊기지 않고 다음 단계로, 사라지지 않게."""

from __future__ import annotations

import json
import uuid

import pytest

from ada.core.stage_records import (
    SCHEMA,
    StageChainError,
    add_stage_record,
    digest_of,
    drop_stage_records,
    load_history,
    records_before,
    stored_history,
)
from ada.core.state import PipelineState, with_tabular_data
from ada.core.substep_records import FolderStore
from orchestrator import saved_state
from tools.file_store import get_store


def _state() -> PipelineState:
    return PipelineState(job_id=f"j{uuid.uuid4().hex[:8]}", file_id="f1", category="tabular")


def _roundtrip(state: PipelineState) -> PipelineState:
    return PipelineState(**json.loads(json.dumps(state.model_dump(mode="json"), default=str)))


def test_record_is_an_envelope_and_written_to_the_store():
    state = add_stage_record(get_store(), _state(), 1, {"name": "데이터 진단", "x": [1, 2]})
    (env,) = load_history(state)
    assert (
        env["schema"] == SCHEMA
        and env["stage"] == 1
        and env["digest"] == digest_of({"name": "데이터 진단", "x": [1, 2]})
    )
    assert env["durable"] is True
    assert [e["body"] for e in stored_history(get_store(), state.job_id)] == [{"name": "데이터 진단", "x": [1, 2]}]


def test_each_stage_knows_all_earlier_ones_and_the_chain_holds_after_a_roundtrip():
    state = _state()
    for stage in (1, 2, 3):
        state = _roundtrip(add_stage_record(get_store(), state, stage, {"n": stage}))
    assert [s for s, _ in records_before(state, 4)] == [1, 2, 3]
    third = load_history(state)[2]
    assert third["based_on"] == {"1": load_history(state)[0]["digest"], "2": load_history(state)[1]["digest"]}


def test_redo_drops_later_stages_from_the_current_view_but_keeps_files_as_history():
    state = _state()
    for stage in (1, 2, 3):
        state = add_stage_record(get_store(), state, stage, {"n": stage})
    old_two = load_history(state)[1]
    state = add_stage_record(get_store(), state, 1, {"n": "새로"})
    assert [(s, r["n"]) for s, r in records_before(state, 9)] == [(1, "새로")]
    assert [e["stage"] for e in stored_history(get_store(), state.job_id)] == [1]
    assert get_store().object_exists(f"stages/{state.job_id}/2/{old_two['digest'][:16]}.json")
    assert records_before(drop_stage_records(get_store(), state, 1), 9) == []
    assert stored_history(get_store(), state.job_id) == []


def test_tampered_or_mismatched_records_fail_loudly():
    state = add_stage_record(get_store(), add_stage_record(get_store(), _state(), 1, {"n": 1}), 2, {"n": 2})
    data = state.model_dump(mode="json")
    data["category_extras"]["tabular"]["stage_records"]["1"]["body"]["n"] = 99
    with pytest.raises(StageChainError):
        load_history(PipelineState(**data))
    data = state.model_dump(mode="json")
    one = data["category_extras"]["tabular"]["stage_records"]["1"]
    one["body"], one["digest"] = {"n": "다른"}, digest_of({"n": "다른"})
    with pytest.raises(StageChainError):
        records_before(PipelineState(**data), 3)


def test_old_shape_without_envelope_is_still_read():
    state = _state()
    extras = {"tabular": {"stage_records": {"1": {"name": "예전", "topic": None}}}}
    assert records_before(state.with_update(category_extras=extras), 2) == [(None, {"name": "예전", "topic": None})]


class _BrokenStore:
    """디스크가 꽉 찼거나 쓸 수 없는 저장소."""

    def upload_bytes(self, data: bytes, key: str, content_type: str = "") -> None:
        raise OSError("no space left")


def test_record_still_travels_in_state_when_the_store_cannot_write():
    state = add_stage_record(_BrokenStore(), _state(), 1, {"n": 1})
    assert load_history(state)[0]["durable"] is False and records_before(state, 2) == [(1, {"n": 1})]


def test_head_that_lost_its_shape_fails_loudly(tmp_path):
    store, state = FolderStore(tmp_path), _state()
    add_stage_record(store, state, 1, {"n": 1})
    store.upload_bytes(b'{"1": {"digest": "x"}}', f"stages/{state.job_id}/HEAD.json")
    with pytest.raises(StageChainError):
        stored_history(store, state.job_id)


class _Redis:
    def __init__(self):
        self.d: dict[str, bytes] = {}

    def set(self, k, v, ex=None):
        self.d[k] = v.encode() if isinstance(v, str) else v

    def get(self, k):
        return self.d.get(k)

    def exists(self, k):
        return int(k in self.d)


def test_full_state_survives_redis_loss_and_refills_redis():
    r, job = _Redis(), f"j{uuid.uuid4().hex[:8]}"
    assert saved_state.save_full_state(r, job, {"job_id": job, "gate_responses": {"G1": {"a": 1}}}) is True
    r.d.clear()  # 메모리가 차서 지워졌거나 컨테이너를 새로 만들었다
    assert saved_state.has_full_state(r, job)
    assert saved_state.load_full_state(r, job)["gate_responses"] == {"G1": {"a": 1}}
    assert r.exists(saved_state.redis_key(job))
    assert saved_state.load_full_state(_Redis(), "없는작업") is None and not saved_state.has_full_state(
        _Redis(), "없는작업"
    )


def test_records_pile_up_and_going_back_drops_the_later_ones():
    state = PipelineState(
        job_id="j", file_id="f", category="tabular_ml", category_extras={"tabular": {"diagnosis": {}}}
    )
    for stage in (1, 2, 3):
        state = add_stage_record(get_store(), state, stage, {"n": stage})
    state = PipelineState(**json.loads(json.dumps(state.model_dump(), default=str)))
    assert [s for s, _ in records_before(state, 4)] == [1, 2, 3] and [s for s, _ in records_before(state, 3)] == [1, 2]
    state = add_stage_record(get_store(), state, 2, {"n": "새로"})
    assert [(s, r["n"]) for s, r in records_before(state, 9)] == [(1, 1), (2, "새로")]
    assert "diagnosis" in state.category_extras["tabular"]
    assert (
        records_before(drop_stage_records(get_store(), state, 1), 9) == []
        and drop_stage_records(get_store(), state, 3) is state
    )


def test_adding_tabular_data_keeps_the_rest_and_the_old_state():
    before = _state().with_update(category_extras={"tabular": {"a": 1}, "other": {"b": 2}})
    after = with_tabular_data(before, "c", 3)
    assert after.category_extras == {"tabular": {"a": 1, "c": 3}, "other": {"b": 2}}
    assert before.category_extras == {"tabular": {"a": 1}, "other": {"b": 2}}
