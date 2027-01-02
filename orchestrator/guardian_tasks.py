"""orchestrator.guardian_tasks — guardian 큐 태스크(KB decay·retract, 정체 잡 감시).

beat 스케줄은 runner 의 ``celery_app.conf.beat_schedule`` 에 있다.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ada.core.job_progress import get_redis
from orchestrator.run_control import EXPIRED, KEEP_SEC, ask_to_cancel
from orchestrator.runner import celery_app


async def _capture(error_message: str, stack_trace: str, source: str) -> None:
    """guardian 태스크 예외를 failure_logs 에 기록하는 내부 헬퍼(record_failure 는 예외를 내지 않는다)."""
    from ada.failures.record import record_failure

    await record_failure(error_message=error_message, stack_trace=stack_trace, source=source)


@celery_app.task(name="ada.guardian.decay", queue="guardian")
def decay_kb() -> dict[str, int]:
    async def _do() -> dict[str, int]:
        from ada.db.session import AsyncSessionLocal
        from ada.memory.distiller import SelfLearningMemory

        async with AsyncSessionLocal() as s:
            n = await SelfLearningMemory(s).decay_unused()
            return {"decayed": n}

    try:
        return asyncio.run(_do())
    except Exception as e:
        import traceback as _tb

        from ada.core.logger import get_logger as _log

        _log("guardian_tasks").error("decay_kb_failed", error=str(e))
        asyncio.run(_capture("decay_kb_failed: " + str(e), _tb.format_exc(), source="guardian"))
        return {"decayed": 0, "error": str(e)}


@celery_app.task(name="ada.guardian.retract", queue="guardian")
def retract_kb() -> dict[str, int]:
    async def _do() -> dict[str, int]:
        from ada.db.session import AsyncSessionLocal
        from ada.memory.distiller import SelfLearningMemory

        async with AsyncSessionLocal() as s:
            n = await SelfLearningMemory(s).retract_low_confidence()
            return {"retracted": n}

    try:
        return asyncio.run(_do())
    except Exception as e:
        import traceback as _tb

        from ada.core.logger import get_logger as _log

        _log("guardian_tasks").error("retract_kb_failed", error=str(e))
        asyncio.run(_capture("retract_kb_failed: " + str(e), _tb.format_exc(), source="guardian"))
        return {"retracted": 0, "error": str(e)}


def _analysis_active() -> bool:
    """분석이 진행 중이면 True — 정체 잡 감시가 분석 중에는 건너뛰도록(RAM 양보·활성 잡 보호) 쓴다.

    저사양 서버(RAM 7.9GB)는 Ollama 모델(4.7GB)+guardian 임베더가 동시에 못 올라가 모델이
    swap → prompt_eval 파국. job_progress.publish_progress 가 분석 중 ada:analysis_active 를 90s TTL 로
    refresh 하므로, 그 키가 있으면 분석 중으로 보고 스캔을 건너뛴다. 키 없음/조회 실패 시엔 정상 수행.
    TTL 만료로 비정상 종료 시에도 자동 해제 → guardian 이 영구 차단되지 않는다.
    """
    try:
        return bool(get_redis().exists("ada:analysis_active"))
    except Exception:  # noqa: BLE001
        return False


@celery_app.task(name="ada.guardian.stalled_jobs_scan", queue="guardian")
def scan_stalled_jobs() -> dict[str, Any]:
    """정체 잡(running 인데 일정 시간 진행 없음)을 failed + failure_logs 로 자동 기록.

    hang·워커 사망·하드 time_limit kill 등 in-process 핸들러가 못 잡는 '미완료'를 포착하는 최종 그물.
    → 멈춤도 '오류'로 failure_logs 에 남겨 운영자가 볼 수 있게 한다.

    사람의 답을 기다리는 잡(current_gate 가 있음)은 멈춘 것이 아니다 — 보관 기간이 지나 이어 갈 수 없을 때만 끝낸다.
    나머지는 task 하드 time_limit(=pipeline_timeout_min) + 30분 을 넘긴 것만 고아로 본다.

    분석 중에는 건너뛴다: (1) RAM 양보(guardian child 재활용 트리거 회피), (2) 느리지만
      정상 진행 중인 활성 잡을 watchdog 가 성급히 죽이지 않게. 분석 유휴 시 다음 폴에서 고아 잡 정리 재개.
    """
    if _analysis_active():
        return {"swept": 0, "skipped": "analysis_active"}

    async def _do() -> dict[str, Any]:
        import hashlib
        from datetime import datetime, timedelta, timezone

        from sqlalchemy import select

        from ada.core.config import settings
        from ada.db.models import FailureLog, Job
        from ada.db.session import AsyncSessionLocal

        stale_sec = settings.pipeline_timeout_min * 60 + 1800  # 하드 타임아웃 + 30분
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=stale_sec)
        swept = 0
        async with AsyncSessionLocal() as s:
            jobs = (await s.scalars(select(Job).where(Job.status == "running", Job.updated_at < cutoff))).all()
            for job in jobs:
                if job.current_gate:  # 사람의 답을 기다리는 중 — 중간 결과가 지워진 뒤에만 끝낸다
                    if job.updated_at < datetime.now(timezone.utc) - timedelta(seconds=KEEP_SEC):
                        job.status, job.current_gate, job.error_message = "failed", None, EXPIRED
                        swept += 1
                    continue
                err = f"stalled: 파이프라인 진행 정지 (last_update={job.updated_at}, threshold={stale_sec // 60}min)"
                s.add(
                    FailureLog(
                        job_id=job.id,
                        error_hash=hashlib.sha256(f"stalled:{job.id}".encode()).hexdigest(),
                        error_message=err[:2000],
                        stack_trace="[stalled_jobs_watchdog] 진행 정지로 자동 종료 처리",
                        error_category="stalled",
                    )
                )
                job.status = "failed"
                job.error_message = err[:2000]
                ask_to_cancel(get_redis(), str(job.id))  # 뒤늦게 다시 나눠 받은 일이 끝난 작업을 되살리지 않게 한다
                swept += 1
            if swept:
                await s.commit()
        return {"swept": swept, "stale_min": stale_sec // 60}

    try:
        return asyncio.run(_do())
    except Exception as e:
        import traceback as _tb

        from ada.core.logger import get_logger as _log

        _log("guardian_tasks").error("scan_stalled_jobs_failed", error=str(e))
        asyncio.run(_capture("scan_stalled_jobs_failed: " + str(e), _tb.format_exc(), source="guardian"))
        return {"swept": 0, "error": str(e)}
