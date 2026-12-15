"""agents.self_learning — 끝난 작업에서 교훈을 뽑아 자기학습 기억(KB)에 쌓는다.

교훈 추출은 작업 종료 처리(상태 확정 → 산출물·모델 DB 저장)가 끝난 뒤
orchestrator.runner 가 ``distill_job_to_memory`` 를 직접 부른다.
그래프 안에서 돌면 job 상태가 아직 'running' 이고 모델 행도 없어 아무것도 쌓이지 않기 때문이다.

    1) SelfLearningMemory.distill_from_job(job_id) — KB 행 생성
    2) 새 KB 행의 요약을 KBRAG.index_lesson 으로 pgvector 에 색인

SelfLearningAgent 는 그래프 노드 이름(self_learning_dispatch)과 진행 표시를 유지하려고
남겨 둔 통과 노드다.
"""

from __future__ import annotations

from typing import Any

from ada.core.logger import get_logger
from ada.core.state import PipelineState
from agents.base import BaseAgent

_log = get_logger("self_learning")


async def distill_job_to_memory(session: Any, job_id: str) -> dict | None:
    """끝난 작업 하나를 자기학습 기억(KB)으로 증류하고, 새 행을 벡터 검색용으로 색인한다.

    Args:
        session: 비동기 DB 세션. 증류기가 commit 까지 한다.
        job_id: 종료 처리가 끝난 작업 ID.

    Returns:
        증류 결과(created_kb_ids·summaries 등). 실패하면 None.
    """
    try:
        from ada.memory.distiller import SelfLearningMemory

        distill_result = await SelfLearningMemory(session).distill_from_job(job_id)
    except Exception as e:  # noqa: BLE001 — 기억 쌓기는 부가 기능: 실패해도 작업 결과에 영향 없음
        _log.warning("distill_failed", job_id=job_id, error=str(e))
        return None

    if distill_result and distill_result.get("created_kb_ids"):
        await _index_new_lessons(session, distill_result)
    return distill_result


async def _index_new_lessons(session: Any, distill_result: dict) -> None:
    """증류 결과의 새 KB 행을 KBRAG 로 pgvector 색인한다.

    distill_result 키 (best-effort):
        - "created_kb_ids": list[uuid] — 새로 만든 KB 행 id
        - "summaries": dict[uuid, str] — KB id → 요약 (없으면 KB 행 payload 에서 찾음)
    """
    try:
        from sqlalchemy import select

        from ada.db.models import SelfLearningKB
        from ada.memory.rag import KBRAG

        kb_ids: list = list(distill_result.get("created_kb_ids") or [])
        summaries: dict = dict(distill_result.get("summaries") or {})

        rag = KBRAG(session)
        for kb_id in kb_ids:
            summary = summaries.get(kb_id) or summaries.get(str(kb_id))
            if not summary:
                try:
                    row = await session.scalar(select(SelfLearningKB).where(SelfLearningKB.id == kb_id))
                    if row is not None and isinstance(row.payload, dict):
                        summary = (
                            row.payload.get("lesson_summary")
                            or row.payload.get("summary")
                            or row.payload.get("description")
                            or ""
                        )
                except Exception:  # noqa: BLE001 — 요약 못 찾으면 그 행만 건너뜀
                    summary = ""
            if not summary:
                continue
            try:
                await rag.index_lesson(kb_id, summary)
            except Exception as e:  # noqa: BLE001 — 한 행 색인 실패가 나머지를 막지 않게
                _log.warning("kb_index_failed", kb_id=str(kb_id), error=str(e))
    except Exception as e:  # noqa: BLE001
        _log.warning("auto_index_lessons_failed", error=str(e))


class SelfLearningAgent(BaseAgent):
    """그래프 마지막 노드. 교훈 추출은 runner 의 종료 처리 뒤로 옮겨져 여기서는 통과만 한다."""

    async def __call__(self, state: PipelineState) -> PipelineState:
        async with self.log_agent_run(state):
            return state.with_update(next_agent="END")
