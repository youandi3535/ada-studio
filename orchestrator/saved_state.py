"""게이트에서 답을 기다리는 동안의 전체 상태 — 사라지지 않게 두 곳에 둔다.

Redis(``ada:full_state:{job_id}``)는 빠른 캐시다. 메모리가 차면 오래된 키부터 지우고(allkeys-lru),
볼륨이 없어 컨테이너를 새로 만들면 비며, 3일 뒤 만료된다. 그래서 같은 내용을 파일 저장소
``jobs/{job_id}/full_state.json`` 에도 쓴다(원자적 쓰기, 볼륨 ada_files·백업). 읽을 때는 Redis 를 먼저 보고,
없으면 파일에서 읽어 Redis 를 다시 채운다. 둘 다 없으면 None — 호출부가 '중간 결과 유실'을 알린다.
"""

from __future__ import annotations

import json
from typing import Any

from ada.core.logger import get_logger
from orchestrator.run_control import KEEP_SEC

log = get_logger(__name__)


def redis_key(job_id: str) -> str:
    return f"ada:full_state:{job_id}"


def file_key(job_id: str) -> str:
    return f"jobs/{job_id}/full_state.json"


def save_full_state(r: Any, job_id: str, state: dict[str, Any]) -> bool:
    """두 곳에 쓴다. 파일에 썼으면 True — 쓰지 못했으면 로그를 남기고 False(Redis 는 그대로 쓴다)."""
    body = json.dumps(state, ensure_ascii=False, default=str)
    try:
        r.set(redis_key(job_id), body, ex=KEEP_SEC)
    except Exception as e:  # noqa: BLE001
        log.warning("full_state_redis_write_failed", job_id=job_id, error=str(e))
    try:
        from tools.file_store import get_store

        get_store().upload_bytes(body.encode("utf-8"), file_key(job_id), "application/json")
        return True
    except Exception as e:  # noqa: BLE001
        log.error("full_state_file_write_failed", job_id=job_id, error=str(e))
        return False


def load_full_state(r: Any, job_id: str) -> dict[str, Any] | None:
    """Redis → 파일 순서로 읽는다. 파일에서 읽었으면 Redis 를 다시 채운다. 둘 다 없으면 None."""
    try:
        raw = r.get(redis_key(job_id))
    except Exception as e:  # noqa: BLE001
        log.warning("full_state_redis_read_failed", job_id=job_id, error=str(e))
        raw = None
    if raw:
        return json.loads(raw)
    try:
        from tools.file_store import get_store

        store = get_store()
        if not store.object_exists(file_key(job_id)):
            return None
        raw = store.download_bytes(file_key(job_id))
    except Exception as e:  # noqa: BLE001
        log.warning("full_state_file_read_failed", job_id=job_id, error=str(e))
        return None
    state = json.loads(raw)
    log.info("full_state_restored_from_file", job_id=job_id)
    try:
        r.set(redis_key(job_id), raw, ex=KEEP_SEC)
    except Exception:  # noqa: BLE001
        pass
    return state


def has_full_state(r: Any, job_id: str) -> bool:
    try:
        if r.exists(redis_key(job_id)):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from tools.file_store import get_store

        return get_store().object_exists(file_key(job_id))
    except Exception:  # noqa: BLE001
        return False
