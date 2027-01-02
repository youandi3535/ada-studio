"""orchestrator.runner — Celery 2 큐 + LangGraph 인보크.

큐 토폴로지:
    pipeline  ← ada.pipeline.run / ada.pipeline.resume / ada.backup.*
    guardian   ← ada.guardian.* (beat 는 worker-guardian 안에서 -B 로 실행)
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from datetime import datetime, timezone
from typing import Any

from celery import Celery
from celery.exceptions import SoftTimeLimitExceeded

from ada.core.config import settings
from ada.core.logger import get_logger
from ada.core.state import PipelineState
from orchestrator.run_control import (
    CANCELLED,
    DIED_TWICE,
    KEEP_SEC,
    enter,
    forget_turns,
    is_cancelled,
    is_outdated,
    leave,
    new_turn,
    run_unless_cancelled,
    started_too_often,
    stay,
)
from orchestrator.saved_state import load_full_state, save_full_state

log = get_logger("runner")

# ---------------------------------------------------------------------------
# Celery 앱
# ---------------------------------------------------------------------------
celery_app = Celery(
    "ada",
    broker=settings.redis_url,
    backend=settings.redis_url,
)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Seoul",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # R-202 Bulkhead
    # 자식 프로세스 메모리 상한(KB). 누적 사용량이 ~2GB 초과 시 현재 task 완료 후
    #   자식을 우아하게 재생성 → 메모리 누수·DataFrame 캐시 누적으로 인한 cgroup 2500M OOM kill
    #   (워커 사망 → 실행 중 job 고아화 → "running" 고착)을 사전 차단한다. 한도(2.5GB)보다 낮게 둬 여유 확보.
    worker_max_memory_per_child=2_000_000,
    task_time_limit=settings.pipeline_timeout_min * 60,
    task_soft_time_limit=settings.pipeline_timeout_min * 60 - 60,
    # 끝났다는 확인을 이보다 오래 못 받으면 브로커가 같은 일을 또 나눠 준다. 기본값(1시간)은 한 번의 실행
    #   한도와 같아, 오래 걸린 일이 끝나자마자 처음부터 다시 돌 수 있다.
    broker_transport_options={"visibility_timeout": settings.pipeline_timeout_min * 60 + 1800},
    # 워커가 시작될 때 추가 모듈을 import 해 task 데코레이터가 등록되도록 한다.
    # 본 파일에 모든 task 가 있지 않으므로 (guardian_tasks, backup_tasks 분리)
    # 명시적으로 include 하지 않으면 worker-guardian 이 task 미등록 상태로 idle 이 된다.
    include=[
        "orchestrator.guardian_tasks",
        "orchestrator.backup_tasks",
    ],
    task_routes={
        "ada.pipeline.run": {"queue": "pipeline"},
        "ada.pipeline.resume": {"queue": "pipeline"},
        "ada.guardian.*": {"queue": "guardian"},
        "ada.backup.*": {"queue": "pipeline"},
    },
    # ── Celery Beat 주기 스케줄 ──────────────────────────────────────────
    # decay  : R-505 — 60일 미사용 KB confidence 0.9× (1일 1회)
    # retract: R-504 — confidence < 0.20 KB 비활성화 (1일 1회)
    # backup-if-due: 로컬 백업 — 1시간마다 확인, 마지막 성공이 20시간 넘었으면 실행 (pipeline 큐)
    beat_schedule={
        "ada-kb-decay-daily": {
            "task": "ada.guardian.decay",
            "schedule": 86400.0,  # 24시간
            "options": {"queue": "guardian"},
        },
        "ada-kb-retract-daily": {
            "task": "ada.guardian.retract",
            "schedule": 86400.0,  # 24시간
            "options": {"queue": "guardian"},
        },
        # 정체 잡(hang/고아) 감시: running 인데 진행 멈춘 잡을 failed+failure_logs 로
        #   자동 기록 → 멈춤도 '오류'로 남긴다 (5분 주기).
        "ada-stalled-jobs-scan": {
            "task": "ada.guardian.stalled_jobs_scan",
            "schedule": 300.0,  # 5분
            "options": {"queue": "guardian"},
        },
        "ada-backup-if-due": {
            "task": "ada.backup.if_due",
            "schedule": 3600.0,  # 1시간
            "options": {"queue": "pipeline"},
        },
    },
)


# ---------------------------------------------------------------------------
# Redis pub/sub progress
# ---------------------------------------------------------------------------
# A 트랙(2026-06-04): agent 단위 단일 마일스톤(고정 %) 에서 phase 단위 (start, end) 범위로 확장.
# BaseAgent 가 진입(start) → LLM 호출 전(llm_start) → LLM 호출 후(llm_end) → 종료(end) 4 시점에
# publish_progress(progress=계산값) 를 호출하여 실제 시간 비례에 가깝게 진행률 보고.
# (start, end) 폭은 그 agent 의 평균 작업 비중에 비례. 데이터 크기/방법에 따라 LLM 호출 시간이
# 달라져도 phase 단위 4회 보고로 클라이언트가 시간 비례 화면을 그릴 수 있다.
AGENT_PHASE_MAP: dict[str, tuple[int, int]] = {
    # 1단계 데이터 진단 (0~7) → 사람 확인(G1) → 2단계 후보 만들기 (7~18)
    "data_diagnosis": (0, 7),  # 10초(계산만) ~ 2분(에이전트 조사)
    "gate_direction": (7, 18),  # ~90초 ← G1 시간의 절반 이상
    # G2 (18~33, 폭 15)
    "eda_agent": (18, 30),  # ~60초
    "gate_methodology": (30, 33),  # ~15초
    # G3 (33~50, 폭 17)
    "preprocessing_strategist": (33, 40),  # ~30초
    "feature_engineer": (40, 45),  # ~20초
    "preprocessing_choice": (45, 46),  # ~5초
    "gate_model_strategy": (46, 50),  # ~20초
    # G4 (50~85, 폭 35) — 학습 단계, 가장 무거움
    "model_selection": (50, 52),  # ~15초
    "hyperparameter_tuner": (52, 64),  # ~120초
    "training_executor": (64, 82),  # ~180초 ← G4 핵심
    "training_monitor": (82, 83),  # ~10초
    "metrics_aggregator": (83, 84),  # ~10초
    "gate_best_model": (84, 85),  # ~15초
    # G5 (85~98, 폭 13)
    "fine_tune_executor": (85, 90),  # ~60초
    "eval_agent": (90, 93),  # ~30초
    "explainability": (93, 95),  # ~30초
    "insight": (95, 97),  # ~20초
    "gate_outputs": (97, 98),  # ~10초
    # G6 (98~100, 폭 2)
    "report_composer": (98, 99),  # ~30초
    "self_learning_dispatch": (99, 100),  # ~5초
    # 특수 — 변경 없음
    "error_recovery": (50, 50),
}
# 호환: 기존 호출자들이 참조하는 AGENT_PROGRESS_MAP — 각 agent 의 end 값으로 자동 생성.
AGENT_PROGRESS_MAP: dict[str, int] = {k: v[1] for k, v in AGENT_PHASE_MAP.items()}
AGENT_PROGRESS_MAP["END"] = 100

# 게이트 인터럽트(사용자 입력 대기) 시 표시할 진행률.
# proposals 로드 완료 신호 → 프론트는 100% 로 올리므로 이 값은 "로딩 완료 직전" 수준.
GATE_WAIT_PROGRESS: dict[str, int] = {
    "G1": 7,
    "G2": 18,
    "G3": 33,
    "G4": 50,
    "G5": 85,
    "G6": 98,
}


def agent_phase_progress(agent_key: str, phase: str) -> int:
    """phase 별 진행률 계산. phase ∈ {start, llm_start, llm_end, end}.

    LLM 호출이 없는 agent 도 start/end 만 publish 하면 자연스러운 두 시점 보고.
    """
    rng = AGENT_PHASE_MAP.get(agent_key)
    if rng is None:
        return AGENT_PROGRESS_MAP.get(agent_key, 0)
    lo, hi = rng
    width = hi - lo
    if phase == "start":
        return lo
    if phase == "llm_start":
        return int(lo + width * 0.25)
    if phase == "llm_end":
        return int(lo + width * 0.75)
    return hi  # "end" 또는 알 수 없는 phase


def get_redis() -> Any:
    import redis

    return redis.Redis.from_url(settings.redis_url)


# ---------------------------------------------------------------------------
# 단계별 ETA — DB 실측(agent_runs.duration_ms) 기반 (사용자 1순위 — 환경별 정확도)
# ---------------------------------------------------------------------------
# agents/base.py 가 매 agent 실행마다 duration_ms 를 agent_runs 에 기록한다.
# 이 실측값은 LLM·CPU·네트워크 같은 환경별 차이를 이미 반영한 진짜 ETA 소스 —
# 별도의 EWMA bucket 학습이나 LLM ping 보정 계층 없이 이것만으로 충분하다.
STAGE_AGENTS: dict[str, list[str]] = {
    "G0": ["DataDiagnosisAgent"],  # 시작 ~ G1(진단 확인)
    "G1": ["AnalysisProposerAgent"],  # G1 답 ~ G2
    "G2": ["EDAAgent", "MethodologyProposerAgent"],
    "G3": [
        "PreprocessingStrategistAgent",
        "FeatureEngineerAgent",
        "PreprocessingChoiceAgent",
        "ModelStrategyProposerAgent",
    ],
    "G4": [
        "ModelSelectionAgent",
        "HyperparameterTunerAgent",
        "TrainingExecutorAgent",
        "TrainingMonitorAgent",
        "MetricsAggregatorAgent",
        "ModelComparisonReporterAgent",
    ],
    "G5": ["FineTuneExecutorAgent", "EvalAgent", "ExplainabilityAgent", "InsightAgent", "OutputTypeSelectorAgent"],
    "G6": ["ReportComposerAgent", "SelfLearningAgent"],
}

_STAGE_AVG_CACHE_TTL = 300  # Redis 캐시 5분 — DB 부하 경감
_STAGE_AVG_LOOKBACK_DAYS = 30


async def _stage_avg_duration_sec(stage: str) -> int | None:
    """단계 구성 agent 들의 최근 30일 평균 duration_ms 합산(초) — ETA 1순위 소스.

    agent_runs 에 단계 구성 agent 의 절반을 초과하는 실측 데이터가 있을 때만 값을 반환한다.
    그렇지 않으면 None — 호출자(``_stage_eta_now``)가 ``estimate_stage_eta`` 폴백을 사용.
    캐시: ``ada:stage_avg:{stage}`` (TTL 5분, Redis).
    """
    r = get_redis()
    cache_key = f"ada:stage_avg:{stage}"
    try:
        cached = r.get(cache_key)
        if cached is not None:
            return json.loads(cached).get("sec")
    except Exception:  # noqa: BLE001
        pass

    agents = STAGE_AGENTS.get(stage, [])
    if not agents:
        return None
    try:
        from datetime import datetime, timedelta, timezone

        from sqlalchemy import func, select

        from ada.db.models import AgentRun
        from ada.db.session import AsyncSessionLocal

        since = datetime.now(timezone.utc) - timedelta(days=_STAGE_AVG_LOOKBACK_DAYS)

        async def _query() -> dict[str, float]:
            async with AsyncSessionLocal() as session:
                rows = await session.execute(
                    select(AgentRun.agent_name, func.avg(AgentRun.duration_ms))
                    .where(
                        AgentRun.agent_name.in_(agents),
                        AgentRun.status == "completed",
                        AgentRun.created_at >= since,
                    )
                    .group_by(AgentRun.agent_name)
                )
                return {name: float(avg_ms) for name, avg_ms in rows.all() if avg_ms is not None}

        averages = await _query()
    except Exception as e:  # noqa: BLE001
        log.warning("stage_avg_duration_query_failed", stage=stage, error=str(e))
        return None

    # 절반 이상 비어있으면(=실측 보유 agent 가 절반 이하) 신뢰 불가 — 폴백 baseline 사용
    if len(averages) * 2 <= len(agents):
        return None

    total_sec = int(round(sum(averages.values()) / 1000))
    log.info(
        "stage_avg_duration",
        stage=stage,
        agents_known=len(averages),
        agents_total=len(agents),
        sec=total_sec,
    )
    try:
        r.setex(cache_key, _STAGE_AVG_CACHE_TTL, json.dumps({"sec": total_sec}))
    except Exception:  # noqa: BLE001
        pass
    return total_sec


def estimate_stage_eta(
    stage: str,
    file_size_bytes: int | None = None,
    n_rows: int | None = None,
    n_cols: int | None = None,
    text_col_ratio: float | None = None,
    missing_ratio: float | None = None,
) -> int:
    """단계별 ETA(초) 폴백 baseline — file_size + rows + cols + dtype 가중치.

    ``_stage_eta_now`` 가 DB 실측(``_stage_avg_duration_sec``) 을 우선 사용하고,
    학습 데이터가 부족할 때만(예: 운영 초기) 이 함수로 추정한다.
    text_col_ratio·missing_ratio 가 주어지면 더 정밀해진다.
    """
    mb = (file_size_bytes or 0) / (1024 * 1024)
    rows = n_rows or 0
    cols = n_cols or 0
    txt = max(0.0, min(1.0, float(text_col_ratio or 0.0)))
    miss = max(0.0, min(1.0, float(missing_ratio or 0.0)))
    if stage in ("G0", "G1"):  # 데이터 진단 / 분석 목표 후보 만들기
        base = 60 if stage == "G0" else 30
        if mb > 5:
            base += 15
        if mb > 50:
            base += 30
        if mb > 200:
            base += 60
        return base
    if stage == "G2":  # EDA + gate_methodology
        base = 45
        if rows > 100_000:
            base += 20
        if cols > 50:
            base += 10
        base += int(txt * 15)  # 텍스트 컬럼 많을수록 EDA 길어짐
        return base
    if stage == "G3":  # preprocessing + feature_engineer + preprocessing_choice + gate
        base = 60
        if cols > 20:
            base += min(cols, 200)  # 컬럼당 ~1초, 200초 cap
        base += int(miss * 30)  # 결측 처리 시간
        base += int(txt * 20)  # 텍스트 인코딩 시간
        return base
    if stage == "G4":  # model_selection + tuning + training + monitor + metrics + gate
        base = 180
        if rows > 10_000:
            base += 60
        if rows > 100_000:
            base += 120
        return base
    if stage == "G5":  # fine_tune + eval + explain + insight + gate_outputs
        base = 60
        if rows > 50_000:
            base += 30
        return base
    if stage == "G6":  # report_composer + self_learning_dispatch
        return 45
    return 60


def publish_stage_partial(job_id: str, partial: dict[str, Any]) -> None:
    """단계 2~6 의 long-phase agent 가 인크리멘털 결과를 publish 하는 헬퍼.

    1단계 G1 의 ``ada:domain_partial:{job_id}`` 와 동일한 구조 — 단, 모든 후행 단계가 공용 사용.
    Redis 키: ``ada:stage_partial:{job_id}`` (하루 — 오래 걸리는 차례에도 화면이 비지 않게).
    저장 형식: 누적 dict — 호출 시 기존 값과 머지.

    예) eda_agent: ``{"eda_status": "차트 생성 중", "eda_progress": 1}``
        methodology_proposer: ``{"methodology_status": "LLM 호출 중", "candidates_partial": [...]}``

    누수 방지: Redis 실패 시에도 본 agent 흐름에 영향 없음 (try/except 외부 격리는 호출자 책임).
    """
    if not job_id or not isinstance(partial, dict) or not partial:
        return
    try:
        r = get_redis()
        existing: dict[str, Any] = {}
        try:
            raw = r.get(f"ada:stage_partial:{job_id}")
            if raw:
                existing = json.loads(raw)
        except Exception:  # noqa: BLE001
            existing = {}
        existing.update(partial)
        r.setex(
            f"ada:stage_partial:{job_id}",
            86400,
            json.dumps(existing, ensure_ascii=False, default=str),
        )
    except Exception:  # noqa: BLE001
        pass


def publish_progress(
    job_id: str,
    current_agent: str,
    message: str = "",
    *,
    pipeline_status: str | None = None,
    error: str | None = None,
    progress: int | None = None,
    eta_sec: int | None = None,
    extra: dict | None = None,
) -> None:
    """대시보드 SSE / WebSocket 채널.

    pipeline_status: ``running``/``completed``/``failed`` — 워커 종료 신호.
        프론트는 이 값을 보고 폴링을 종료한다 (`error_recovery`가 보이는데도
        진행률이 멈춰 있는 좀비 상태 방지).
    error: 실패 시 사용자 안내용 메시지 (PII 마스킹 후 저장).
    progress: 명시 진행률(0~100). 지정 시 그 값으로 발행, None 이면 AGENT_PROGRESS_MAP
        의 agent 별 end 값으로 폴백(기존 호환). BaseAgent 는 phase 단위로 이 인자를
        채워 호출해 시간 비례 진행을 구현한다.
    eta_sec: 단계 baseline 잔여 시간(초). 단계 시작 시점에 ``_stage_eta_now`` 로 계산해
        publish — 프론트는 이 값을 (현재시각 - eta_base_ts) 만큼 감소시켜 표시한다.
        None 이면 ETA 필드를 갱신하지 않는다(보간 publish).
    """
    r = get_redis()
    pct = progress if progress is not None else AGENT_PROGRESS_MAP.get(current_agent, 0)
    pct = max(0, min(100, int(pct)))
    payload: dict[str, Any] = {
        "agent": current_agent,
        "progress": pct,
        "ts": time.time(),
        "message": message,
    }
    if eta_sec is not None:
        payload["eta_sec"] = max(0, int(eta_sec))
        payload["eta_base_ts"] = time.time()
    if pipeline_status:
        payload["status"] = pipeline_status
    # G1 단축 γ — partial domain 등 보조 정보 전달 (frontend G1 화면 점진 표시).
    if extra and isinstance(extra, dict):
        for k, v in extra.items():
            if k not in payload:  # 핵심 필드 덮어쓰기 금지
                payload[k] = v
    if error:
        # R-103 — PII 마스킹 후 영속화
        try:
            from ada.core.logger import mask_pii

            payload["error"] = mask_pii(str(error))[:1000]
        except Exception:  # noqa: BLE001
            payload["error"] = str(error)[:1000]
    body = json.dumps(payload)
    # 마지막 진행상황 영속화 — /pipeline/gate 가 실제 진행률/현재 에이전트를 읽어 표시
    try:
        r.set(f"ada:progress:{job_id}", body, ex=3600)
    except Exception:  # noqa: BLE001
        pass
    # '분석 활성' 신호(guardian 양보용). 저사양 서버는 RAM(7.9GB)에 Ollama 모델(4.7GB)+
    #   guardian 임베더(~1GB)가 동시에 못 올라가 모델이 swap → prompt_eval 파국(86~222s). 분석이 도는
    #   동안만 ada:analysis_active 를 refresh 하면, guardian 태스크가 이를 보고 작업을 건너뛰어 RAM 을 분석에
    #   양보한다.
    #   비종단 진행마다 90s TTL 갱신(LLM 보간이 ~1s 마다 publish → 분석 중 만료 없음). 완료/실패 시 즉시
    #   삭제해 guardian 즉시 재개. 워커 사망 등 비정상 종료 시에도 TTL 만료로 자동 해제(영구 차단 방지).
    try:
        if pipeline_status in ("completed", "failed"):
            r.delete("ada:analysis_active")
        else:
            r.set("ada:analysis_active", "1", ex=90)
    except Exception:  # noqa: BLE001
        pass


async def _set_job_terminal(job_id: str, status: str, error: str | None = None, gate: str | None = None) -> None:
    """워커 종료 시 DB Job.status 갱신 (running/completed/failed).

    이 함수가 없으면 `_invoke` 가 예외로 종료해도 DB 의 status 가 그대로
    'pending' 으로 남아 프론트가 끝없이 폴링한다.
    """
    try:
        import uuid as _uuid

        from sqlalchemy import select

        from ada.core.logger import mask_pii
        from ada.db.models import Job
        from ada.db.session import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            job = await session.scalar(select(Job).where(Job.id == _uuid.UUID(job_id)))
            if job is None:
                return
            if job.status == "cancelled":
                return  # 그만둔 작업을 늦게 끝난 일이 되살리지 않는다
            job.status = status
            job.current_gate = gate[:8] if gate else None
            job.updated_at = datetime.now(timezone.utc)  # 같은 상태를 다시 적어도 '지금 살아 있다'를 남긴다
            if error is not None:
                job.error_message = mask_pii(str(error))[:2000]
            elif status == "running":
                job.error_message = None
            await session.commit()
    except Exception as e:  # noqa: BLE001
        log.warning("set_job_terminal_failed", job_id=job_id, error=str(e))


async def _finalize_failed(job_id: str, error: str, traceback_text: str, source: str) -> str | None:
    """작업을 failed 로 끝내고 실패를 기록한다. failure_logs.id 를 돌려준다(기록 실패 시 None).

    순서가 중요하다: 사용자에게 보이는 종료 표시를 먼저 하고, 기록은 그 뒤에 한다.
    record_failure 는 예외를 내지 않고 시간 상한이 있어, 기록이 늦거나 실패해도 작업이 running 으로 남지 않는다.
    """
    from ada.failures.record import record_failure

    await _set_job_terminal(job_id, "failed", error=error)
    try:
        forget_turns(get_redis(), job_id)
    except Exception:  # noqa: BLE001
        pass
    return await record_failure(error_message=error, stack_trace=traceback_text, job_id=job_id, source=source)


def _failed_message(error: str, failure_id: str | None) -> str:
    """진행 화면에 띄울 실패 문구. 기록 번호가 있으면 함께 보여 준다(원인 추적용)."""
    return f"{error} (오류 기록 ID: {failure_id})" if failure_id else error


async def _persist_outputs_to_db(
    job_id: str,
    requested_outputs: list | None,
    output_paths: dict | None,
) -> None:
    """완료 시 산출물 감사 기록을 DB 에 영속화.

    그래프 노드(report_composer 등)는 세션 주입 없이 생성돼 self.session=None 이라
    에이전트 레벨 DB 기록(outputs / jobs.requested_outputs)이 비어 있었다. 기능은 Redis
    gate_data 로 동작하지만, 감사/이력용 DB 기록을 완료 시점에 runner 가 중앙에서 남긴다.

    '재진행 = 산출물 교체' 의미를 보장하기 위해 기존 Output 행은 모두 지우고 이번 실행
    결과만 다시 넣는다(누적 방지). Job.requested_outputs 도 이번 선택으로 갱신한다.
    best-effort — 실패해도 파이프라인 완료 처리에는 영향 없음.
    """
    try:
        import uuid as _uuid

        from sqlalchemy import (
            delete as _sa_delete,
            select as _sa_select,
        )

        from ada.db.models import Job, Output
        from ada.db.session import AsyncSessionLocal

        jid = _uuid.UUID(job_id)
        paths = output_paths or {}
        # requested_outputs 가 비어 있으면(자동 전체 생성) 실제 만들어진 산출물 코드로 대체.
        ros = list(requested_outputs) if requested_outputs else list(paths.keys())

        async with AsyncSessionLocal() as session:
            job = await session.scalar(_sa_select(Job).where(Job.id == jid))
            if job is not None:
                job.requested_outputs = ros
            # 기존 Output 행 제거 후 이번 결과만 삽입 (재진행=교체, 누적 방지)
            await session.execute(_sa_delete(Output).where(Output.job_id == jid))
            for code, path in paths.items():
                if not path:
                    continue
                session.add(Output(job_id=jid, output_code=str(code), minio_path=str(path)))
            await session.commit()
        log.info("persist_outputs_to_db", job_id=job_id, requested=ros, n_outputs=len([p for p in paths.values() if p]))
    except Exception as e:  # noqa: BLE001
        log.warning("persist_outputs_to_db_failed", job_id=job_id, error=str(e))


async def _persist_models_to_db(
    job_id: str,
    trained_models: list | None,
    best_model: dict | None,
) -> None:
    """완료 시 학습된 모델을 DB `models` 등록부에 영속화(serving·distiller 가 읽는 소스).

    그래프 노드는 self.session=None 이라 모델 기록 코드가 아예 없었다(테이블 영구 공백 →
    serving 503·distiller 지표 누락). 여기서 runner 가 분석용 세션과 분리된 전용 세션으로
    state.trained_models(+best_model)를 기록한다. 분석 동작에는 영향 없음(순수 사후 기록).

    '재진행 = 교체' 의미로 기존 Model 행은 지우고 이번 실행분만 다시 넣는다(누적 방지).
    best_model 과 model_name 이 일치하는 행에 is_best=True. minio_path/sha256/mlflow_run_id 는
    있으면 그대로 저장 → serving 이 MLflow(run_id) 또는 파일 저장소(joblib+sha) 로 로드 가능.
    best-effort — 실패해도 파이프라인 완료엔 영향 없음.
    """
    try:
        import uuid as _uuid

        from sqlalchemy import delete as _sa_delete

        from ada.db.models import Model
        from ada.db.session import AsyncSessionLocal

        rows_in = list(trained_models or [])
        if not rows_in and isinstance(best_model, dict) and best_model:
            rows_in = [best_model]
        if not rows_in:
            return  # 기록할 모델 없음(학습 미수행 카테고리/단계) — no-op

        best_name = (best_model or {}).get("model_name") if isinstance(best_model, dict) else None
        jid = _uuid.UUID(job_id)

        async with AsyncSessionLocal() as session:
            # 재진행 교체 — 이전 실행분 제거 후 이번 실행분만 삽입
            await session.execute(_sa_delete(Model).where(Model.job_id == jid))
            n = 0
            for m in rows_in:
                if not isinstance(m, dict):
                    continue
                mname = m.get("model_name")
                if not mname:
                    continue
                is_best = bool(m.get("is_best")) or (best_name is not None and mname == best_name)
                session.add(
                    Model(
                        job_id=jid,
                        model_name=str(mname)[:128],
                        framework=str(m.get("framework") or m.get("executed_on") or "unknown")[:64],
                        metrics=m.get("metrics") if isinstance(m.get("metrics"), dict) else None,
                        minio_path=(str(m["minio_path"])[:1024] if m.get("minio_path") else None),
                        mlflow_run_id=(str(m["mlflow_run_id"])[:64] if m.get("mlflow_run_id") else None),
                        is_best=is_best,
                        model_sha256=(str(m["model_sha256"])[:64] if m.get("model_sha256") else None),
                    )
                )
                n += 1
            await session.commit()
        log.info("persist_models_to_db", job_id=job_id, n_models=n, best=best_name)
    except Exception as e:  # noqa: BLE001
        log.warning("persist_models_to_db_failed", job_id=job_id, error=str(e))


# ---------------------------------------------------------------------------
# 메인 태스크
# ---------------------------------------------------------------------------
def _get_file_meta(file_id: str | None) -> tuple[int | None, str | None]:
    """업로드 메타 — (size_bytes, extension). 캐시 키는 file_id.

    캐시(`ada:file_meta:{file_id}`) 우선, 없으면 DB 1회 조회 후 캐시 (TTL 6시간).
    """
    if not file_id:
        return None, None
    r = get_redis()
    ck = f"ada:file_meta:{file_id}"
    try:
        cached = r.get(ck)
        if cached:
            data = json.loads(cached)
            return data.get("size"), data.get("ext")
    except Exception:  # noqa: BLE001
        pass
    try:
        from pathlib import Path as _Path

        from sqlalchemy import select

        from ada.db.models import Upload
        from ada.db.session import AsyncSessionLocal

        async def _lookup() -> tuple[int | None, str | None]:
            async with AsyncSessionLocal() as session:
                row = await session.scalar(select(Upload).where(Upload.file_id == file_id))
                if row is None:
                    return None, None
                size = int(row.size_bytes or 0) if row.size_bytes else None
                ext = _Path(row.filename or "").suffix.lower() or None
                return size, ext

        size, ext = asyncio.run(_lookup())
        try:
            r.setex(ck, 6 * 3600, json.dumps({"size": size, "ext": ext}))
        except Exception:  # noqa: BLE001
            pass
        return size, ext
    except Exception as e:  # noqa: BLE001
        log.warning("file_meta_lookup_failed", error=str(e))
        return None, None


async def _distill_after_terminal(job_id: str) -> None:
    """종료 처리(상태 확정 → 산출물·모델 DB 저장)가 끝난 작업을 자기학습 기억(KB)에 증류한다.

    그래프 안(self_learning_dispatch)에서 하면 job 상태가 아직 'running' 이고 models 행도 없어
    success_pattern·recipe·hpo_warm_start·eda_template 이 하나도 생기지 않았다. 그래서 runner 가
    완료 처리 맨 끝에서 부른다. 같은 job 의 중복 증류는 JobDistillationLog 가 막는다.
    best-effort — 실패해도 완료 상태에는 영향 없음.
    """
    try:
        from ada.db.session import AsyncSessionLocal
        from agents.self_learning import distill_job_to_memory

        async with AsyncSessionLocal() as session:
            await distill_job_to_memory(session, job_id)
        # 1단계 진단 사례를 다음 작업이 찾을 수 있게 색인한다
        from ada.memory.rag import KBRAG

        async with AsyncSessionLocal() as session:
            await KBRAG(session).embed_pending_datasets()
            await session.commit()
    except Exception as e:  # noqa: BLE001 — 기억 쌓기 실패가 완료 처리를 되돌리면 안 된다
        log.warning("distill_after_terminal_failed", job_id=job_id, error=str(e))


async def _stage_eta_now(
    stage: str,
    file_size_bytes: int | None = None,
    n_rows: int | None = None,
    n_cols: int | None = None,
    text_col_ratio: float | None = None,
    missing_ratio: float | None = None,
) -> int:
    """단계 ETA(초) — DB 실측 평균(``_stage_avg_duration_sec``) 우선, 부족하면 baseline 폴백."""
    learned = await _stage_avg_duration_sec(stage)
    if learned is not None:
        return learned
    return estimate_stage_eta(
        stage,
        file_size_bytes=file_size_bytes,
        n_rows=n_rows,
        n_cols=n_cols,
        text_col_ratio=text_col_ratio,
        missing_ratio=missing_ratio,
    )


def _cancel_asked(job_id: str) -> bool:
    try:
        return is_cancelled(get_redis(), job_id)
    except Exception:  # noqa: BLE001 — 잠깐 확인하지 못해도 분석은 계속한다
        return False


async def _until_cancelled(job_id: str, work: Any, task_id: str = "") -> dict:
    """분석을 하다가 사람이 그만두면 그 자리에서 끊는다. 살피는 김에 실행 잠금도 늘린다."""

    def asked() -> bool:
        try:
            stay(get_redis(), job_id, task_id)
        except Exception:  # noqa: BLE001
            pass
        return _cancel_asked(job_id)

    done = await run_unless_cancelled(work, asked)
    return _say_cancelled(job_id) if done is None else done


def _say_cancelled(job_id: str) -> dict:
    """상태는 취소를 받은 API 가 이미 적었다. 여기서는 기다리는 화면과 guardian 에만 알린다."""
    log.info("pipeline_cancelled", job_id=job_id)
    publish_progress(job_id, "error_recovery", CANCELLED, pipeline_status="failed", error=CANCELLED)
    return {"status": "cancelled"}


def _not_to_start(job_id: str, task_id: str) -> dict | None:
    """시작하면 안 되는 일이면 그 결과를 돌려준다 — 이미 그만뒀거나, 하다가 프로그램이 거듭 죽은 일."""
    if _cancel_asked(job_id):
        return _say_cancelled(job_id)
    try:
        if is_outdated(get_redis(), job_id, task_id):
            log.warning("pipeline_outdated_task_skipped", job_id=job_id)
            return {"status": "skipped", "reason": "a newer answer was sent"}
        often = started_too_often(get_redis(), task_id)
    except Exception:  # noqa: BLE001
        often = False
    if not often:
        return None
    log.error("pipeline_worker_died_repeatedly", job_id=job_id)
    fid = asyncio.run(_finalize_failed(job_id, DIED_TWICE, "", "runner_restarts"))
    publish_progress(
        job_id, "error_recovery", _failed_message(DIED_TWICE, fid), pipeline_status="failed", error=DIED_TWICE
    )
    return {"status": "failed", "error": DIED_TWICE}


@celery_app.task(bind=True, name="ada.pipeline.run", max_retries=3)
def run_pipeline_task(self: Any, job_id: str, initial_state: dict) -> dict:
    """파이프라인 시작 — 첫 인터럽트(G1, 데이터 진단 확인)까지 진행 후 대기 상태로 반환.

    ETA: agent_runs 실측 평균(``_stage_eta_now``) 우선, 학습 데이터 부족 시
    file_size + 확장자 기반 baseline 으로 폴백 — 첫 publish 에 사용.
    """
    r, task_id = get_redis(), str(self.request.id or job_id)
    if not enter(r, job_id, task_id):  # 이 작업을 이미 다른 일이 하고 있다
        log.warning("pipeline_start_skipped", job_id=job_id)
        return {"status": "skipped", "reason": "already running"}
    try:
        log.info("pipeline_start", job_id=job_id)
        return _not_to_start(job_id, task_id) or _start_pipeline(job_id, initial_state, task_id)
    finally:
        leave(r, job_id, task_id)


def _start_pipeline(job_id: str, initial_state: dict, task_id: str) -> dict:
    file_id = initial_state.get("file_id") if isinstance(initial_state, dict) else None
    file_size, _ext = _get_file_meta(file_id)

    # Pydantic 검증 실패 시 Job 이 "pending" 으로 영원히 남지 않도록 보호
    try:
        state = PipelineState(**initial_state)
    except Exception as e:
        import traceback as _tb

        err_msg = f"state_init: {e}"
        tb = _tb.format_exc()
        log.error("pipeline_state_init_failed", job_id=job_id, error=err_msg)

        fid = asyncio.run(_finalize_failed(job_id, err_msg, tb, "runner"))
        publish_progress(
            job_id, "error_recovery", _failed_message(err_msg, fid), pipeline_status="failed", error=err_msg
        )
        return {"status": "failed", "error": err_msg}

    save_full_state(get_redis(), job_id, state.to_dict())  # 첫 질문 전에 프로그램이 죽어도 여기서 이어 갈 수 있다

    async def _start() -> dict:
        # G1 baseline — DB 실측 평균 우선, 부족하면 file_size + 확장자 기반 baseline.
        # _invoke 와 동일 이벤트 루프에서 계산해야 DB 커넥션 풀이 루프 간에 어긋나지 않는다.
        diagnosis_eta = None
        try:
            diagnosis_eta = await _stage_eta_now("G0", file_size_bytes=file_size)
        except Exception as e:  # noqa: BLE001
            log.warning("g1_baseline_failed", error=str(e))
        publish_progress(job_id, "data_diagnosis", "파이프라인 시작", progress=0, eta_sec=diagnosis_eta)
        return await _invoke(job_id=job_id, state=state, resume=False)

    # 멈춤(hang) 안전망: soft time limit 초과 시 파이썬 예외(SoftTimeLimitExceeded)가
    #   여기로 올라온다. 이걸 잡아 failure_logs 기록 + 잡 failed 로 종료한다 → 멈춤도 '오류'로 남고,
    #   잡이 running 좀비로 남지 않는다. (하드 kill·진짜 고아는 watchdog 가 보완.)
    try:
        return asyncio.run(_until_cancelled(job_id, _start(), task_id))
    except SoftTimeLimitExceeded:
        import traceback as _tb2

        err = (
            f"pipeline_soft_timeout: 진행 정지로 soft time limit(~{settings.pipeline_timeout_min}분) 초과 — 멈춤 자동 "
            f"종료"
        )
        log.error("pipeline_soft_timeout", job_id=job_id)

        fid = None
        try:
            fid = asyncio.run(_finalize_failed(job_id, err, _tb2.format_exc(), "runner_timeout"))
        except Exception as _e:  # noqa: BLE001
            log.error("pipeline_soft_timeout_record_failed", job_id=job_id, error=str(_e))
        publish_progress(job_id, "error_recovery", _failed_message(err, fid), pipeline_status="failed", error=err)
        return {"status": "failed", "error": err}


@celery_app.task(bind=True, name="ada.pipeline.resume", max_retries=3)
def resume_pipeline_task(self: Any, job_id: str, gate_response: dict) -> dict:
    """게이트 응답 후 재개. 동일 job 의 concurrent resume 를 Redis 락으로 차단."""
    r = get_redis()
    task_id = str(self.request.id or job_id)
    if not enter(r, job_id, task_id):
        log.warning("resume_waits_for_other_run", job_id=job_id, gate=gate_response.get("gate"))
        # 앞의 실행이 죽어 잠금만 남았을 수 있다 — 받은 답을 버리지 않고, 풀릴 때까지 다시 해 본다
        if (self.request.retries or 0) < 20:
            raise self.retry(countdown=20, max_retries=20)
        return {"status": "skipped", "reason": "concurrent resume in progress"}
    try:
        log.info("pipeline_resume", job_id=job_id, gate=gate_response.get("gate"))
        stopped = _not_to_start(job_id, task_id)
        if stopped:
            return stopped
        return asyncio.run(_until_cancelled(job_id, _resume(job_id=job_id, gate_response=gate_response), task_id))
    finally:
        leave(r, job_id, task_id)


@celery_app.task(name="ada.meta.ping")
def ping() -> str:
    return "pong"


# C′-1: EDA 윤색 인사이트 선계산 (worker; pandas·matplotlib 보유).
#   api 컨테이너엔 pandas 가 없어 EDA 선계산을 못 하므로 worker 로 위임한다.
#   2단계 주제 선택 중 백그라운드 실행 → resume 시 eda_agent 노드가 캐시 재사용해
#   _dynamic_insights(120~160초)를 스킵. 무거운 import 는 전부 함수 안(지연) — runner 모듈은 api 도 import 함.
@celery_app.task(name="ada.g2.eda_prefetch")
def prefetch_eda_insights_task(job_id: str) -> dict:
    try:
        return asyncio.run(_prefetch_eda_insights(job_id))
    except Exception as e:  # noqa: BLE001
        log.warning("g2_eda_prefetch_task_failed", job_id=job_id, error=str(e))
        return {"status": "error"}


async def _prefetch_eda_insights(job_id: str) -> dict:

    from ada.core.state import PipelineState
    from agents.eda_agent import (
        EDAAgent,
        compute_eda_rule_insights,
        eda_insights_cache_get,
        eda_insights_cache_set,
        task_of_whole_table,
    )
    from agents.handlers.table_and_chart_io import load_dataframe_from_state

    r = get_redis()
    saved = load_full_state(r, job_id)
    if not saved:
        return {"status": "no_state"}
    state = PipelineState(**saved)
    # 이미 캐시돼 있으면 skip
    if eda_insights_cache_get(state.job_id, state.category, state.target_column):
        return {"status": "already_cached"}
    df = load_dataframe_from_state(state, for_learning=False)
    insights = compute_eda_rule_insights(df, state.target_column, task_of_whole_table(state))
    if not insights:
        return {"status": "no_insights"}
    upgraded = await EDAAgent()._dynamic_insights(
        insights, backend="ollama", context=f"G2 EDA·{state.category}", job_id=None, key=None
    )
    eda_insights_cache_set(state.job_id, state.category, state.target_column, upgraded)
    log.info("g2_eda_prefetch_done", job_id=job_id, n=len(upgraded))
    return {"status": "done", "n": len(upgraded)}


# G3 전처리 윤색 선계산 (worker; Ollama·pandas 보유). gate_methodology(G3
#   방법론 화면) 대기 중 plan+윤색을 미리 만들어 Redis 에 저장 → resume 후 preprocessing_strategist
#   가 캐시 히트 시 LLM·윤색(최대 165초)을 모두 스킵·즉시 표시(품질 보장·0 블록). G2 eda_prefetch 와
#   동일 구조. 무거운 import 는 함수 안(지연) — runner 모듈은 api 도 import 함.
@celery_app.task(name="ada.g3.pre_prefetch")
def prefetch_preprocessing_plan_task(job_id: str) -> dict:
    try:
        return asyncio.run(_prefetch_preprocessing_plan(job_id))
    except Exception as e:  # noqa: BLE001
        log.warning("g3_pre_prefetch_task_failed", job_id=job_id, error=str(e))
        return {"status": "error"}


async def _prefetch_preprocessing_plan(job_id: str) -> dict:

    from ada.core.state import PipelineState
    from agents.preprocessing_strategist import (
        PreprocessingStrategistAgent,
        plan_to_insights,
        preprocessing_plan_cache_get,
        preprocessing_plan_cache_set,
    )

    r = get_redis()
    saved = load_full_state(r, job_id)
    if not saved:
        return {"status": "no_state"}
    state = PipelineState(**saved)
    # 이미 캐시돼 있으면 skip (중복 디스패치 방어)
    if preprocessing_plan_cache_get(state.job_id, state.category, state.target_column):
        return {"status": "already_cached"}
    agent = PreprocessingStrategistAgent()
    plan, rationale, leakage_risks = await agent._generate_plan(state)
    insights = plan_to_insights(plan, state.data_profile or {})
    if not insights:
        return {"status": "no_insights"}
    upgraded = await agent._dynamic_insights(
        insights, backend="ollama", context="G3 전처리 전략", job_id=None, key=None
    )
    preprocessing_plan_cache_set(
        state.job_id,
        state.category,
        state.target_column,
        plan=plan,
        rationale=rationale,
        leakage_risks=leakage_risks,
        insights=upgraded,
    )
    log.info("g3_pre_prefetch_done", job_id=job_id, n=len(upgraded), steps=len(plan))
    return {"status": "done", "n": len(upgraded)}


# ---------------------------------------------------------------------------
# Internal async runners
# ---------------------------------------------------------------------------
def _save_gate_data(job_id: str, final_dict: dict) -> None:
    """게이트 인터럽트 시 proposals 등 핵심 데이터를 Redis 에 직접 저장.

    API gate 엔드포인트가 matplotlib 등 워커 전용 패키지 없이도
    graph.get_state() 없이 이 키에서 데이터를 읽을 수 있다.

    각 게이트 화면에서 직전 단계 결과를 표시하려면 그 결과 필드가
    gate_data 안에 있어야 한다. 예:
      - G3 (방법론): eda_summary (EDA 결과)
      - G5 (모델 선택): best_model (학습 결과)
      - G6 (산출물): eval_result + best_model + insights (학습평가 리포트)
    """
    gate = final_dict.get("current_gate")
    if not gate:
        return
    gr = final_dict.get("gate_responses") or {}
    gate_entry = gr.get(gate) or {}
    try:
        r = get_redis()
        # 1단계가 통과할 때 미리 저장한 g2_pending 보존.
        # 백그라운드 prefetch task 가 patch 한 값을 _save_gate_data 가 덮어쓰지 않도록 기존 값 읽음.
        _prev: dict = {}
        try:
            _raw_prev = r.get(f"ada:gate_data:{job_id}")
            if _raw_prev:
                _prev = json.loads(_raw_prev) or {}
        except Exception:  # noqa: BLE001
            _prev = {}
        payload = {
            "gate": gate,
            "turn": new_turn(),  # 이 화면의 답은 한 번만 받는다
            "proposals": gate_entry.get("proposals") or [],
            # G2 흐름 재설계: AnalysisProposerAgent.__call__ 이
            # state.gate_responses[G2].topic_proposals 에 저장 → 여기서 forward.
            # _prev (Redis) 는 백그라운드 prefetch 시절 fallback (제거됨).
            "topic_proposals": gate_entry.get("topic_proposals") or _prev.get("topic_proposals"),
            "topic": gate_entry.get("topic"),
            "g2_pending": _prev.get("g2_pending"),
            "category": final_dict.get("category"),
            "target_column": final_dict.get("target_column"),
            "insights": final_dict.get("insights"),
            "data_profile": final_dict.get("data_profile"),
            # 1단계 화면(진단 결과·질문)과 이후 단계의 '확인 못 한 가정' 표시
            "diagnosis": ((final_dict.get("category_extras") or {}).get("tabular") or {}).get("diagnosis"),
            # G3 이후 화면이 EDA 결과를 보여주기 위함
            "eda_summary": final_dict.get("eda_summary"),
            # G5 이후 화면이 학습 결과(최적 모델)를 표시하기 위함
            "best_model": final_dict.get("best_model"),
            # G6 화면이 학습·평가 리포트를 표시하기 위함
            "eval_result": final_dict.get("eval_result"),
            # G6/G7 산출물 영역을 즉시 표시
            "requested_outputs": final_dict.get("requested_outputs") or [],
            "output_paths": final_dict.get("output_paths") or {},
            # G3~G6 모달의 풍부한 분석 데이터 forward.
            # PipelineState 에 이미 채워진 필드들을 frontend 가 받지 못하던 문제 해결.
            # 사용자가 게이트 화면에서 직전 단계 분석 결과를 라이브로 확인 가능.
            "chosen_recipe": final_dict.get("chosen_recipe"),  # G2 선택 = G3 화면 표시
            "user_intent": final_dict.get("user_intent"),  # G1 사용자 의도 — G2 이후 모든 화면
            "preprocessing_strategy": final_dict.get("preprocessing_strategy"),  # G3 결과 = G4 화면 표시
            "feature_engineering": final_dict.get("feature_engineering"),  # G3 결과 = G4 화면 표시
            "preprocessing_plan": final_dict.get("preprocessing_plan"),  # G3 plan steps
            "candidate_models": final_dict.get("candidate_models"),  # G4 결과 = G5 화면 표시
            # 진짜 모델이 기준선(Dummy) 미달이면 G5 에서 "계속/처음으로" 선택 팝업 트리거 플래그.
            "baseline_not_beaten": final_dict.get("baseline_not_beaten"),
            "best_params": final_dict.get("best_params"),  # G4 튜닝 결과 = G5 화면 표시
            "explainability": final_dict.get("explainability"),  # G5 결과 = G6 화면 표시
        }
        r.set(f"ada:gate_data:{job_id}", json.dumps(payload, ensure_ascii=False, default=str), ex=KEEP_SEC)
    except Exception:  # noqa: BLE001
        pass


def _final_to_dict(final) -> dict | None:
    """LangGraph ainvoke 반환값(PipelineState 또는 AddableValuesDict) → dict 변환."""
    if final is None:
        return None
    if hasattr(final, "to_dict"):
        return final.to_dict()
    return dict(final)


async def _invoke(*, job_id: str, state: PipelineState, resume: bool) -> dict:
    from orchestrator.checkpoint import CompatMemorySaver
    from orchestrator.graph import INTERRUPT_AFTER, build_graph

    try:
        # ── 셋업 코드도 try 안에 ── build_graph()/DB 실패 시 except 로 흘러야 함
        checkpointer = CompatMemorySaver()
        graph = build_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": job_id}}
        await _set_job_terminal(job_id, "running")

        final = await graph.ainvoke(state, config=config) if not resume else None
        final_dict = _final_to_dict(final)

        # 1단계가 사람에게 묻지 않고 통과해도 interrupt_after 는 그 자리에서 멈춘다 — 다음 게이트까지 이어 간다
        passes = len(INTERRUPT_AFTER)
        while final_dict and passes and not any(final_dict.get(k) for k in ("current_gate", "error", "output_paths")):
            final_dict = _final_to_dict(await graph.ainvoke(None, config=config))
            passes -= 1
        if final_dict and not any(final_dict.get(k) for k in ("current_gate", "error", "output_paths")):
            raise RuntimeError("다음 단계로 이어 가지 못했습니다")  # 멈춘 곳도 산출물도 없는데 완료로 적지 않는다

        # 백그라운드 인사이트 윤색(create_task) 회수. 게이트/완료 publish
        # 직전에 미완 윤색을 모달에 마저 반영. pending 없으면 즉시 반환(no-op).
        try:
            from agents.base import drain_background_insights

            await drain_background_insights()
        except Exception:  # noqa: BLE001
            pass

        # 그래프가 완료됐지만 state.error 가 잔존하는 경우 감지 (마지막 안전망)
        # report_composer/self_learning_dispatch 조건부 엣지로 대부분 잡히지만
        # 예상치 못한 경로로 END 에 도달했을 때를 대비
        if final_dict and final_dict.get("error"):
            _leftover_err = str(final_dict.get("error", ""))
            _leftover_tb = str(final_dict.get("error_traceback", ""))
            log.warning("pipeline_ended_with_error", error=_leftover_err[:200])
            fid = await _finalize_failed(job_id, _leftover_err, _leftover_tb, "runner_end_state")
            publish_progress(
                job_id,
                "error_recovery",
                _failed_message(_leftover_err, fid),
                pipeline_status="failed",
                error=_leftover_err,
            )
            return {"status": "failed", "error": _leftover_err}

        is_terminal = bool(final_dict) and not (final_dict.get("current_gate"))
        if is_terminal:
            publish_progress(job_id, "END", "complete", pipeline_status="completed")
            await _set_job_terminal(job_id, "completed")
            # 산출물/요청목록 + 모델 등록부 DB 영속화. 기능은 Redis/MLflow 로 동작하나 DB 기록 보완.
            await _persist_outputs_to_db(job_id, final_dict.get("requested_outputs"), final_dict.get("output_paths"))
            await _persist_models_to_db(job_id, final_dict.get("trained_models"), final_dict.get("best_model"))
            await _distill_after_terminal(job_id)
        else:
            gate = final_dict.get("current_gate") or "gate_wait"
            publish_progress(
                job_id,
                gate,
                "awaiting user input",
                pipeline_status="awaiting_user",
                progress=GATE_WAIT_PROGRESS.get(gate),
            )
            _save_gate_data(job_id, final_dict)
            # 재개(resume)는 이 full_state 만 읽어 새로 실행한다 — 게이트 응답·후보(proposals)의 유일한 출처
            save_full_state(get_redis(), job_id, final_dict)  # Redis(캐시) + 파일(원본) 두 곳
            await _set_job_terminal(job_id, "running", gate=gate)  # 멈춘 것이 아니라 답을 기다리는 중이다
        return {"status": "completed", "final": final_dict}
    except Exception as e:
        tb = traceback.format_exc()
        err_msg = repr(e) if not str(e) else str(e)
        log.error("pipeline_error", error=err_msg, traceback=tb)

        # safe_node 가 못 잡은 그래프 크래시 → 종료 표시 + 실패 기록
        fid = await _finalize_failed(job_id, err_msg, tb, "runner")
        publish_progress(
            job_id,
            "error_recovery",
            _failed_message(f"error: {err_msg}", fid),
            pipeline_status="failed",
            error=err_msg,
        )
        return {"status": "failed", "error": err_msg}


async def _resume(*, job_id: str, gate_response: dict) -> dict:
    from orchestrator.checkpoint import CompatMemorySaver
    from orchestrator.graph import build_graph

    try:
        config = {"configurable": {"thread_id": job_id}}
        # 재개 즉시(상태 'running' 전환 전) 이전 실행의 stale 라이브 피드를 비운다.
        #   publish_stage_partial 은 ada:stage_partial:{job_id} 에 '누적 머지'만 하고 절대 지우지 않으므로,
        #   이전 단계(또는 되감기 전 상위 단계)의 eda_insights·methodology_candidates·차트수 등이 남아
        #   다음 단계 모달에 그대로 떠 '재진행했는데 이미 분석이 끝난 내용이 채워진 채 95% 부터 시작'하던
        #   버그를 유발했다. 다음 단계 agent 가 곧 자기 키를 fresh 로 republish 하므로 여기서 비우는 것이 안전.
        #   (상태 'running' 전에 지워야 프론트의 stale 가드 해제 시점에 이미 깨끗하다.)
        #   함께 ada:progress 도 비운다. 이 키엔 직전 실행이 남긴 글로벌 진행률이 있는데,
        #   '아무 단계나' 이전으로 돌아가 재진행하면 그 값이 (되돌아온 단계 기준) 정확히 그 단계 범위
        #   '꼭대기'(예: G3 게이트=33=G2 범위 상단)라 프론트에서 stageProgress≈1.0 → 95% 로 클램프돼
        #   _barFlowPct(단조 증가)에 래치 → 모달 진행바가 0% 아닌 95% 부터 시작하던 버그. status='running'
        #   전에 비우면, 프론트가 running 을 보고 stale 가드를 풀 때 이미 진행률이 없어(=시간기반 0부터)
        #   래치되지 않는다. 아래 publish_progress 가 곧 현재 단계의 신선한 값으로 다시 채운다.
        try:
            _r0 = get_redis()
            _r0.delete(f"ada:stage_partial:{job_id}")
            _r0.delete(f"ada:progress:{job_id}")
        except Exception:  # noqa: BLE001
            pass
        await _set_job_terminal(job_id, "running")

        gate_code = gate_response.get("gate", "G?")

        # 다음 단계 baseline ETA — 사용자가 G{n} 응답하면 G{n+1} 단계로 진입.
        # DB 실측 평균(_stage_eta_now) 우선, 부족하면 full_state 의 rows/cols + dtype 기반 baseline.
        next_stage = None
        if gate_code == "G1":
            next_stage = "G1"
        elif gate_code in ("G2", "G3", "G4", "G5"):
            next_stage = f"G{int(gate_code[1]) + 1}"
        elif gate_code == "G6":
            next_stage = "G6"
        next_eta = None
        if next_stage:
            try:
                _fs = load_full_state(get_redis(), job_id) or {}
                _prof = (_fs.get("profile") or {}) if isinstance(_fs, dict) else {}
                _shape = (_prof.get("shape") or {}) if isinstance(_prof, dict) else {}
                _rows = int(_shape.get("rows") or 0) or None
                _cols = int(_shape.get("cols") or 0) or None
                # dtype 분포 — profile.dtypes 가 {col: dtype_str} 형태라고 가정. 없으면 폴백 0.
                _dtypes = _prof.get("dtypes") if isinstance(_prof, dict) else None
                _text_ratio = None
                if isinstance(_dtypes, dict) and _dtypes:
                    _text_n = sum(
                        1 for v in _dtypes.values() if isinstance(v, str) and ("object" in v or "string" in v)
                    )
                    _text_ratio = _text_n / max(1, len(_dtypes))
                _missing_ratio = _prof.get("missing_ratio") if isinstance(_prof, dict) else None
                _file_id = _fs.get("file_id") if isinstance(_fs, dict) else None
                _next_size: int | None = None
                if _file_id:
                    _next_size, _ = _get_file_meta(_file_id)
                next_eta = await _stage_eta_now(
                    next_stage,
                    file_size_bytes=_next_size,
                    n_rows=_rows,
                    n_cols=_cols,
                    text_col_ratio=_text_ratio,
                    missing_ratio=_missing_ratio,
                )
            except Exception as _e:  # noqa: BLE001
                log.warning("resume_baseline_eta_failed", error=str(_e))

        # 재개 시 이전 실행의 stale progress·agent 를 덮어씀.
        # (예: G3 응답 후 재개 시 이전 97%·하이퍼파라미터 튜닝이 G4 로딩 화면에 잔존하는 버그 방지)
        next_agent_after_gate: dict[str, str] = {
            "G1": "data_diagnosis",
            "G2": "eda_agent",
            "G3": "preprocessing_strategist",
            "G4": "model_selection",
            "G5": "eval_agent",
            "G6": "report_composer",
        }
        _next_agent = next_agent_after_gate.get(gate_code, "data_diagnosis")
        publish_progress(
            job_id,
            _next_agent,
            "파이프라인 재개",
            progress=GATE_WAIT_PROGRESS.get(gate_code, 0),
            eta_sec=next_eta,
        )

        # full_state 를 Redis 에서 로드 — 재개 상태의 유일한 출처
        full_state_dict: dict = load_full_state(get_redis(), job_id) or {}
        if not full_state_dict:  # Redis 와 파일 둘 다 없다 — 빈 상태로 이어 가지 않고 분명히 실패한다
            raise RuntimeError("중간 결과를 찾을 수 없습니다(저장된 상태 유실). 파일을 다시 올려 시작해 주세요.")

        # gate_responses 의 유일한 출처는 Redis full_state 다. 재개는 매번 새 프로세스에서 fresh invocation
        #   이라 그래프 체크포인트에는 이전 실행 값이 없다. proposals 는 BaseGate 재진입 시 _apply_choice 에 필요.
        new_responses = dict(full_state_dict.get("gate_responses", {}))
        new_responses[gate_code] = {
            **new_responses.get(gate_code, {}),
            "user_choice": gate_response.get("choice"),  # 사용자 선택 항상 최우선
        }

        from orchestrator.graph import GATE_NODES as _GN

        _gate_cls = next((cls for cls in _GN.values() if getattr(cls, "gate_code", None) == gate_code), None)

        # 제출된 게이트보다 뒤에 있는 gate_responses 제거 + 다운스트림 상태 초기화
        _gnum = int(gate_code[1]) if len(gate_code) == 2 and gate_code[0] == "G" and gate_code[1].isdigit() else 0
        if _gnum > 0:
            for _k in [
                k for k in list(new_responses) if len(k) == 2 and k[0] == "G" and k[1:].isdigit() and int(k[1]) > _gnum
            ]:
                del new_responses[_k]
            full_state_dict = {
                **full_state_dict,
                # resume 시 user_intent 누적 초기화.
                #   user_intent 는 각 게이트가 선택을 append 로 쌓는 비멱등 필드다.
                #   리셋하지 않으면 (a) 재진행(이전 게이트 되감기) 시 옛 방향·방법론·전략이 남아
                #   새 카드 선택이 오염되고, (b) pre-apply + fresh invocation 이중 적용으로
                #   정상 전진에서도 "분석 방향: X (분석 방향: X)" 중복이 생긴다.
                #   None 으로 비우면 fresh invocation 이 유지된 게이트(G2→…)를 재통과하며 깨끗이 재구축.
                #   (사용자가 직접 입력한 원본 질문은 user_question 에 별도 보존되므로 유실 없음)
                "user_intent": None,
                "preprocessing_plan": None,
                "preprocessed_data_id": None,
                "eda_charts": [],
                "eda_summary": None,
                "model_candidates": [],
                "best_params": {},
                "trained_models": [],
                "training_warnings": [],
                "best_model": None,
                "eval_result": None,
                "explanations": None,
                "insights": None,
                "output_paths": {},
                "retry_count": 0,
                "re_loop_count": 0,
                "error": None,
                "error_traceback": None,
                "next_agent": None,
            }
            try:
                _rc = get_redis()
                _rc.delete(f"ada:gate_data:{job_id}")
                # 재진행 시 제출 게이트 이후 단계가 쓰는 prefetch 캐시도 무효화한다.
                #   캐시 키가 job_id 만이라(ada:g2_eda_ins / ada:g3_pre) 사용자 선택(방향·방법론) 변경을
                #   구분하지 못한다. 무효화하지 않으면 eda_agent/preprocessing_strategist 가 캐시 히트로
                #   _generate_plan 등 실제 재분석을 스킵 → "다른 옵션을 골라 재진행했는데 재분석 없이
                #   10초 내 다음 단계로 점프"하던 버그. 다운스트림 상태(preprocessing_plan=None 등)는 위에서
                #   비웠지만 Redis 캐시는 별도라 여기서 함께 지운다. (_gnum = 제출 게이트 번호)
                if _gnum <= 1:  # 자료 해석이 바뀌면 분석 방향 후보도 다시 만든다
                    _rc.delete(f"ada:g2_dircache:{job_id}")
                if _gnum <= 2:  # G1/G2 재진행 → EDA(eda_agent) 재실행 대상
                    _rc.delete(f"ada:g2_eda_ins:{job_id}")
                if _gnum <= 3:  # G1/G2/G3 재진행 → 전처리(preprocessing_strategist) 재실행 대상
                    _rc.delete(f"ada:g3_pre:{job_id}")
            except Exception:  # noqa: BLE001
                pass

        # _apply_choice 를 미리 적용 (fresh invocation 의 게이트 통과 시 중복 적용되지만 멱등)
        if _gate_cls:
            try:
                from ada.core.state import PipelineState as _PipelineState

                _base = {**full_state_dict, "gate_responses": new_responses}
                _ps_fields = getattr(_PipelineState, "model_fields", None) or _PipelineState.__fields__
                _temp = _PipelineState(**{k: _base[k] for k in _ps_fields if k in _base})
                _applied = _gate_cls()._apply_choice(
                    _temp,
                    gate_response.get("choice", {}),
                    new_responses.get(gate_code, {}).get("proposals") or [],
                )
                for _f in _ps_fields:
                    # user_intent 는 pre-apply 에서 seed 하지 않는다.
                    #   fresh invocation 의 게이트 재통과에서만 누적 → pre-apply 가 미리 채우면
                    #   같은 선택이 두 번 append 되어 중복. category·target 등 overwrite 필드는 그대로.
                    if _f == "user_intent":
                        continue
                    _orig, _new = getattr(_temp, _f, None), getattr(_applied, _f, None)
                    if _new != _orig:
                        full_state_dict = {**full_state_dict, _f: _new}
            except Exception as _e:  # noqa: BLE001
                log.warning("resume_apply_choice_failed", gate=gate_code, error=str(_e))

        update_payload = {**full_state_dict, "gate_responses": new_responses, "current_gate": None}

        # 항상 fresh invocation — 체크포인트 실행 위치에 의존하지 않음
        fresh_cp = CompatMemorySaver()
        fresh_graph = build_graph(checkpointer=fresh_cp)
        from ada.core.state import PipelineState as _PS_r

        _ps_r_fields = getattr(_PS_r, "model_fields", None) or _PS_r.__fields__
        # None 값은 제외해서 Pydantic 기본값(예: task="auto")이 적용되도록 한다.
        # update_payload 에 task=None 이 들어오면 str 필드 검증 실패 → ValidationError.
        _fresh = _PS_r(**{k: v for k, v in update_payload.items() if k in _ps_r_fields and v is not None})
        final = await fresh_graph.ainvoke(_fresh, config=config)
        final_dict = _final_to_dict(final)

        # interrupt_after 는 pass-through 게이트에도 발화 → current_gate=None 이고
        # 실제 완료 신호가 없으면 다음 게이트까지 ainvoke 반복.
        #
        # ❗ best_model 체크 제거 (2026-06-04):
        #   best_model 은 metrics_aggregator 가 G5 (gate_best_model) 직전에 세팅한다.
        #   G5 resume 시 _apply_choice 가 best_model 을 다시 채우는데, 이 체크가 살아 있으면
        #   loop 가 G5 인터럽트 직후 종료되어 eval_agent → explainability → insight →
        #   gate_outputs(G6) 까지 못 가고 is_terminal=True 로 잘못 완료 처리된다.
        #   "정말 완료" 신호는 output_paths (report_composer 가 채움) 만으로 충분.
        #
        # 재시도(re-loop) 시 5단계→7단계 점프 버그 수정.
        #   interrupt_after 는 이미 user_choice 가 있어 패스스루되는 게이트에도 매번 발화한다.
        #   G5 응답 후 fresh invocation 은 G2→G3→G4→G5 를 패스스루로 되밟은 뒤 eval_agent 를
        #   도는데, eval 의 3-tier 자동 재시도(1차 HP재튜닝·2차 피처재구성·3차 전처리재검토)가
        #   돌면 매 재시도가 G5(gate_best_model)를, 2·3차는 G4(gate_model_strategy)까지 다시
        #   거치며 패스스루 인터럽트가 누적된다. 기존 예산 len(_GN)+2=7 로는 이를
        #   못 흡수 → G6(산출물 선택) 도달 전에 루프가 끊겨 current_gate=None 으로 종료 →
        #   is_terminal 오판 → 6단계를 건너뛰고 7단계로 점프했다(사용자 보고).
        #   재시도 한도(max_re_loop) 기반으로 예산을 산정한다
        #   (리루프 1회당 G4·G5 최대 2 게이트 재방문 + 여유 4). 그래프 자체 카운터가 재시도
        #   종료를 보장하므로 이 예산은 안전한 상한이다.
        _max_rl = int(getattr(_fresh, "max_re_loop", 3) or 3)
        _passes = len(_GN) + 1 + 2 * _max_rl + 4  # +1 = 1단계(데이터 진단)
        _budget_exhausted = False
        while (
            final_dict is not None
            and not final_dict.get("current_gate")
            and not final_dict.get("error")
            and not final_dict.get("output_paths")
        ):
            if _passes <= 0:
                # 예산 소진 — 완료로 오판하면 6단계 스킵 → 7단계 점프이므로 stall 로 분기.
                _budget_exhausted = True
                log.warning(
                    "resume_passes_exhausted",
                    job_id=job_id,
                    gate=gate_code,
                    note="패스스루 게이트 스텝 예산 소진 — 완료 오판 방지",
                )
                break
            final = await fresh_graph.ainvoke(None, config=config)
            final_dict = _final_to_dict(final)
            _passes -= 1

        # 백그라운드 인사이트 윤색(create_task) 회수. G4 등에서 각 agent 가
        # 윤색을 백그라운드로 던지고 전진했으므로, 게이트(G5) 도달 직전에 미완 윤색을
        # 모달에 마저 반영한다. pending 없으면 즉시 반환(no-op).
        try:
            from agents.base import drain_background_insights

            await drain_background_insights()
        except Exception:  # noqa: BLE001
            pass
        log.info(
            "resume_fresh_invocation",
            gate=gate_code,
            current_gate=final_dict.get("current_gate") if final_dict else None,
        )

        # 에러 잔존 시 failed 처리
        if final_dict and final_dict.get("error"):
            _leftover_err = str(final_dict.get("error", ""))
            _leftover_tb = str(final_dict.get("error_traceback", ""))
            log.warning("resume_ended_with_error", error=_leftover_err[:200])
            _save_gate_data(job_id, final_dict)
            fid = await _finalize_failed(job_id, _leftover_err, _leftover_tb, "runner_resume_end_state")
            publish_progress(
                job_id,
                "error_recovery",
                _failed_message(_leftover_err, fid),
                pipeline_status="failed",
                error=_leftover_err,
            )
            return {"status": "failed", "error": _leftover_err}

        # 패스 예산 소진(_budget_exhausted)은 완료로 오판하지 않는다.
        #   current_gate·output_paths·error 없이 빠져나온 stall 을 completed 로 발행하면
        #   6단계(G6 산출물 선택)를 건너뛰고 7단계로 점프하므로, 이 경우는 awaiting 으로 둔다.
        is_terminal = bool(final_dict) and not final_dict.get("current_gate") and not _budget_exhausted
        if is_terminal:
            publish_progress(job_id, "END", "complete", pipeline_status="completed")
            await _set_job_terminal(job_id, "completed")
            # 완료 시 gate_data 갱신: gate 제거 + requested_outputs / best_model 보존
            try:
                _r = get_redis()
                _gd_raw = _r.get(f"ada:gate_data:{job_id}")
                _gd: dict = json.loads(_gd_raw) if _gd_raw else {}
                _gd.pop("gate", None)
                _gd["pipeline_status"] = "completed"
                _gd["turn"] = new_turn()  # 끝난 뒤에도 앞 단계로 돌아가 다시 고를 수 있다
                _gd["requested_outputs"] = final_dict.get("requested_outputs") or []
                _gd["output_paths"] = final_dict.get("output_paths") or {}
                if final_dict.get("best_model"):
                    _gd["best_model"] = final_dict["best_model"]
                if final_dict.get("insights"):
                    _gd["insights"] = final_dict["insights"]
                # G7 완료 화면이 평가 결과·EDA 요약까지 표시하도록 보존
                if final_dict.get("eval_result"):
                    _gd["eval_result"] = final_dict["eval_result"]
                if final_dict.get("eda_summary"):
                    _gd["eda_summary"] = final_dict["eda_summary"]
                _r.set(f"ada:gate_data:{job_id}", json.dumps(_gd, ensure_ascii=False, default=str), ex=KEEP_SEC)
            except Exception:  # noqa: BLE001
                pass
            # 재진행 완료 시에도 산출물/요청목록 + 모델 등록부 DB 영속화(교체 의미).
            await _persist_outputs_to_db(job_id, final_dict.get("requested_outputs"), final_dict.get("output_paths"))
            await _persist_models_to_db(job_id, final_dict.get("trained_models"), final_dict.get("best_model"))
            await _distill_after_terminal(job_id)
        else:
            gate = final_dict.get("current_gate") or "gate_wait"
            publish_progress(
                job_id,
                gate,
                "awaiting user input",
                pipeline_status="awaiting_user",
                progress=GATE_WAIT_PROGRESS.get(gate),
            )
            _save_gate_data(job_id, final_dict)
            # 다음 resume 를 위해 최신 full_state 저장 (stale 상태 덮어쓰기 방지)
            save_full_state(get_redis(), job_id, final_dict)  # Redis(캐시) + 파일(원본) 두 곳
            await _set_job_terminal(job_id, "running", gate=gate)  # 멈춘 것이 아니라 답을 기다리는 중이다
        return {"status": "completed", "final": final_dict}
    except Exception as e:
        tb = traceback.format_exc()
        err_msg = repr(e) if not str(e) else str(e)
        log.error("pipeline_resume_error", error=err_msg, traceback=tb)

        # 게이트 재개 레벨 크래시 → 종료 표시 + 실패 기록
        fid = await _finalize_failed(job_id, err_msg, tb, "resume")
        publish_progress(
            job_id,
            "error_recovery",
            _failed_message(f"error: {err_msg}", fid),
            pipeline_status="failed",
            error=err_msg,
        )
        return {"status": "failed", "error": err_msg}
