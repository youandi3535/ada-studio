"""단계마다 알아낸 모든 것을 쌓아 다음 단계로 넘긴다 — 2단계는 1단계를, 3단계는 1·2단계를 모두 안다.

한 단계의 기록은 '봉투' 하나다::

    {"schema": "ada.stage_record/v1", "stage": 1, "name": ..., "job_id": ..., "file_id": ...,
     "created_at": ..., "based_on": {"<앞 단계>": "<그 기록의 digest>"}, "digest": "<본문 sha256>", "body": {...}}

- 실행 중에는 ``category_extras["tabular"]["stage_records"]`` 에 봉투가 실려 간다(메모리 — 비용 0).
- 같은 봉투를 파일 저장소에도 쓴다(감사·복구용, stored_history):
  ``stages/{job_id}/{stage}/{digest16}.json``(바꾸지 않는 기록) 과
  ``stages/{job_id}/HEAD.json``(지금 쓰는 기록의 위치, 원자적으로 바꿔 끼움). Redis·컨테이너가 비어도 남는다.
- 읽을 때 본문을 다시 해시해 digest 와 맞춰 보고, 뒤 단계의 based_on 이 앞 단계 digest 와 맞는지 본다.
  어긋나면 조용히 쓰지 않고 StageChainError 로 크게 실패한다(잘린 파일·섞인 기록).
- 앞 단계를 다시 하면 그 뒤 단계는 지금 기록에서 빠진다. 파일은 지우지 않고 이력으로 남는다.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Protocol

from ada.core.logger import get_logger
from ada.core.state import PipelineState, with_tabular_data

SCHEMA = "ada.stage_record/v1"
_KEY = "stage_records"

log = get_logger(__name__)


class StageChainError(RuntimeError):
    """기록이 깨졌거나 앞뒤가 맞지 않는다 — 이어 쓸 수 없다."""


class RecordStore(Protocol):
    """기록을 두는 곳. 파일 저장소나 폴더 하나를 부르는 쪽이 건네준다."""

    def upload_bytes(self, data: bytes, key: str, content_type: str = ...) -> Any: ...
    def download_bytes(self, key: str) -> bytes: ...
    def object_exists(self, key: str) -> bool: ...


def digest_of(body: Any) -> str:
    """본문의 지문. 키 순서와 상관없이 같은 내용이면 같은 값이다."""
    text = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def add_stage_record(store: RecordStore, state: PipelineState, stage: int, record: dict[str, Any]) -> PipelineState:
    """이 단계의 기록을 남긴다. 같은 단계와 그 뒤 단계의 옛 기록은 지금 기록에서 뺀다."""
    kept = _keep_earlier(state, stage)
    envelope = {
        "schema": SCHEMA,
        "stage": int(stage),
        "name": str(record.get("name") or ""),
        "job_id": state.job_id,
        "file_id": state.file_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "based_on": {k: _read_envelope(v)["digest"] for k, v in kept.items()},
        "digest": digest_of(record),
        "body": record,
    }
    envelope["durable"] = _write_envelope(store, state.job_id, envelope, {**kept, str(stage): envelope})
    return with_tabular_data(state, _KEY, {**kept, str(stage): envelope})


def drop_stage_records(store: RecordStore, state: PipelineState, stage: int) -> PipelineState:
    """이 단계를 다시 하는 중이다 — 같은 단계와 그 뒤 단계의 기록을 지금 기록에서 뺀다(파일은 이력으로 남김)."""
    kept = _keep_earlier(state, stage)
    if kept == _saved_records(state):
        return state
    _write_head(store, state.job_id, kept)
    return with_tabular_data(state, _KEY, kept)


def load_history(state: PipelineState, upto: int | None = None) -> list[dict[str, Any]]:
    """이 단계(upto)보다 앞선 모든 단계의 봉투를 차례대로, 지문과 앞뒤를 맞춰 본 뒤 돌려준다.

    상태는 게이트마다 Redis 와 파일 두 곳에 저장되므로(orchestrator.saved_state) 여기서는 상태만 읽는다.
    """
    saved = _saved_records(state)
    out = [_read_envelope(saved[k]) for k in sorted(saved, key=int) if upto is None or int(k) < upto]
    _check_chain(out)
    return out


def stored_history(store: RecordStore, job_id: str) -> list[dict[str, Any]]:
    """파일 저장소에 남은 지금 기록(HEAD) — 상태가 모두 사라졌을 때 되살리거나 감사할 때 쓴다."""
    saved = _read_from_store(store, job_id)
    out = [_read_envelope(saved[k]) for k in sorted(saved, key=int)]
    _check_chain(out)
    return out


def records_before(state: PipelineState, stage: int) -> list[tuple[int, dict[str, Any]]]:
    """이 단계보다 앞선 모든 단계의 기록 본문을 차례대로."""
    return [(e["stage"], e["body"]) for e in load_history(state, stage)]


# ---------------------------------------------------------------------------
def _read_envelope(saved: dict[str, Any]) -> dict[str, Any]:
    """예전 모양(봉투 없이 본문만)도 읽는다 — 이미 돌고 있던 작업을 끊지 않는다."""
    if saved.get("schema") == SCHEMA:
        return saved
    return {"schema": None, "stage": None, "based_on": {}, "digest": digest_of(saved), "body": saved}


def _check_chain(envelopes: list[dict[str, Any]]) -> None:
    seen: dict[str, str] = {}
    for e in envelopes:
        if e["schema"] == SCHEMA:
            if digest_of(e["body"]) != e["digest"]:
                raise StageChainError(f"{e['stage']}단계 기록의 내용이 지문과 다릅니다(깨진 기록).")
            wrong = {k: v for k, v in (e.get("based_on") or {}).items() if seen.get(k) != v}
            if wrong:
                raise StageChainError(
                    f"{e['stage']}단계 기록이 바탕으로 삼은 앞 단계 기록({', '.join(sorted(wrong))}단계)이 "
                    "지금과 다릅니다."
                )
            seen[str(e["stage"])] = e["digest"]


def _saved_records(state: PipelineState) -> dict[str, Any]:
    return ((state.category_extras or {}).get("tabular") or {}).get(_KEY) or {}


def _keep_earlier(state: PipelineState, stage: int) -> dict[str, Any]:
    return {k: v for k, v in _saved_records(state).items() if int(k) < stage}


def _record_key(job_id: str, stage: int, digest: str) -> str:
    return f"stages/{job_id}/{stage}/{digest[:16]}.json"


def _head_key(job_id: str) -> str:
    return f"stages/{job_id}/HEAD.json"


def _write_envelope(store: RecordStore, job_id: str, envelope: dict[str, Any], active: dict[str, Any]) -> bool:
    """파일 저장소에 봉투와 HEAD 를 쓴다. 쓰지 못하면 False(로그) — 실행은 이어 간다."""
    try:
        body = json.dumps(envelope, ensure_ascii=False, default=str).encode("utf-8")
        store.upload_bytes(body, _record_key(job_id, envelope["stage"], envelope["digest"]), "application/json")
    except Exception as e:  # noqa: BLE001
        log.warning("stage_record_file_write_failed", job_id=job_id, stage=envelope["stage"], error=str(e))
        return False
    return _write_head(store, job_id, active)


def _write_head(store: RecordStore, job_id: str, active: dict[str, Any]) -> bool:
    head = {
        k: {"key": _record_key(job_id, int(k), _read_envelope(v)["digest"]), "digest": _read_envelope(v)["digest"]}
        for k, v in active.items()
        if _read_envelope(v)["schema"] == SCHEMA
    }
    try:
        store.upload_bytes(json.dumps(head).encode("utf-8"), _head_key(job_id), "application/json")
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("stage_head_file_write_failed", job_id=job_id, error=str(e))
        return False


def _read_from_store(store: RecordStore, job_id: str) -> dict[str, Any]:
    """파일에서 지금 기록을 읽는다. 남긴 것이 없으면 빈 것, 기록이 깨졌으면 StageChainError."""
    try:
        if not store.object_exists(_head_key(job_id)):
            return {}
        head = json.loads(store.download_bytes(_head_key(job_id)))
        return {k: json.loads(store.download_bytes(p["key"])) for k, p in head.items()}
    except (OSError, ValueError, KeyError) as e:
        raise StageChainError(f"저장된 단계 기록을 읽지 못했습니다: {e}") from e
