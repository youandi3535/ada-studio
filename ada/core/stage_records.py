"""단계마다 알아낸 것을 쌓아 다음 단계로 넘긴다 — 2단계는 1단계를, 3단계는 1·2단계를 모두 안다.

``category_extras["tabular"]["stage_records"]`` 에 {"1": 기록, "2": 기록 …} 으로 쌓인다.
앞 단계를 다시 하면 그 뒤 단계의 기록은 옛 분석이므로 지운다.
"""

from __future__ import annotations

from typing import Any

from ada.core.state import PipelineState

_KEY = "stage_records"


def add_stage_record(state: PipelineState, stage: int, record: dict[str, Any]) -> PipelineState:
    """이 단계의 기록을 남긴다. 같은 단계와 그 뒤 단계의 옛 기록은 버린다."""
    return _with_records(state, {**_kept(state, stage), str(stage): record})


def drop_stage_records(state: PipelineState, stage: int) -> PipelineState:
    """이 단계를 다시 하는 중이다 — 같은 단계와 그 뒤 단계의 옛 기록을 버린다."""
    kept = _kept(state, stage)
    return _with_records(state, kept) if kept != _saved(state) else state


def records_before(state: PipelineState, stage: int) -> list[tuple[int, dict[str, Any]]]:
    """이 단계보다 앞선 모든 단계의 기록을 차례대로."""
    saved = _saved(state)
    return [(int(k), saved[k]) for k in sorted(saved, key=int) if int(k) < stage]


def _saved(state: PipelineState) -> dict[str, Any]:
    return ((state.category_extras or {}).get("tabular") or {}).get(_KEY) or {}


def _kept(state: PipelineState, stage: int) -> dict[str, Any]:
    return {k: v for k, v in _saved(state).items() if int(k) < stage}


def _with_records(state: PipelineState, records: dict[str, Any]) -> PipelineState:
    extras = dict(state.category_extras or {})
    extras["tabular"] = {**(extras.get("tabular") or {}), _KEY: records}
    return state.with_update(category_extras=extras)
