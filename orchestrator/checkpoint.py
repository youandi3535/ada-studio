"""orchestrator.checkpoint — CompatMemorySaver (프로세스 안 그래프 체크포인터).

langgraph-checkpoint 2.x 는 aput(config, checkpoint, metadata, new_versions) 로
4인수를 요구하지만, langgraph 0.2~0.3.x pregel 은 3인수(new_versions 없음)로 호출한다.
CompatMemorySaver 가 new_versions 를 optional 로 만들어 버전 충돌을 해소한다.

게이트 멈춤(interrupt_after)에는 체크포인터가 필요해 한 번의 실행 안에서만 쓴다.
게이트 뒤 재개는 runner 가 Redis ada:full_state 로 매번 새로 실행(fresh invocation)하므로
체크포인트를 Redis 에 저장·복원하지 않는다. (예전 저장 코드는 값이 든 blobs 를 빠뜨려
복원하면 늘 빈 상태였고, job 당 약 4.6MB 를 쓸모없이 차지했다.)
"""

from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# CompatMemorySaver
# ---------------------------------------------------------------------------
class CompatMemorySaver:
    """langgraph pregel 3-arg aput ↔ checkpoint 2.x 4-arg aput 브릿지."""

    def __init__(self) -> None:
        from langgraph.checkpoint.memory import MemorySaver  # type: ignore

        self._inner = MemorySaver()

    # ── 위임 속성 ────────────────────────────────────────────────────────────
    @property
    def storage(self):
        return self._inner.storage

    @property
    def writes(self):
        return self._inner.writes

    # ── 핵심 인터페이스 (new_versions 를 optional 로 완화) ────────────────────
    def put(self, config, checkpoint, metadata, new_versions=None):
        return self._inner.put(config, checkpoint, metadata, new_versions or {})

    async def aput(self, config, checkpoint, metadata, new_versions=None):
        return await self._inner.aput(config, checkpoint, metadata, new_versions or {})

    def put_writes(self, config, writes, task_id):
        return self._inner.put_writes(config, writes, task_id)

    async def aput_writes(self, config, writes, task_id):
        return await self._inner.aput_writes(config, writes, task_id)

    # ── 읽기 인터페이스 ──────────────────────────────────────────────────────
    def get_tuple(self, config):
        return self._inner.get_tuple(config)

    async def aget_tuple(self, config):
        return await self._inner.aget_tuple(config)

    def list(self, config, *, filter=None, before=None, limit=None):
        return self._inner.list(config, filter=filter, before=before, limit=limit)

    async def alist(self, config, *, filter=None, before=None, limit=None):
        return self._inner.alist(config, filter=filter, before=before, limit=limit)

    # ── 구형 langgraph 0.1.x 호환 위임 ──────────────────────────────────────
    def get(self, config):
        return self._inner.get(config)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
