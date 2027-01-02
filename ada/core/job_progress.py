"""ada.core.job_progress — 작업이 어디까지 갔는지 Redis 에 적어 화면에 알린다.

에이전트·도구·작업 실행기가 함께 쓴다. 화면은 여기서 적은 진행률, 남은 시간, 단계 도중의 결과를 읽는다.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from ada.core.config import settings
from ada.core.logger import get_logger, mask_pii

log = get_logger("job_progress")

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


async def load_stage_average_sec(stage: str) -> int | None:
    """단계 구성 agent 들의 최근 30일 평균 duration_ms 합산(초) — ETA 1순위 소스.

    agent_runs 에 단계 구성 agent 의 절반을 초과하는 실측 데이터가 있을 때만 값을 반환한다.
    그렇지 않으면 None — 호출자(``orchestrator.runner._stage_eta_now``)가 ``estimate_stage_eta`` 폴백을 사용.
    캐시: ``ada:stage_avg:{stage}`` (TTL 5분, Redis).
    """
    r = get_redis()
    cache_key = f"ada:stage_avg:{stage}"
    try:
        cached = r.get(cache_key)
        if cached is not None:
            return json.loads(cached).get("sec")
    except Exception as e:  # noqa: BLE001 — 알리지 못해도 분석은 이어 간다
        log.debug("stage_average_cache_unreadable", error=type(e).__name__)

    agents = STAGE_AGENTS.get(stage, [])
    if not agents:
        return None
    try:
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
    except Exception as e:  # noqa: BLE001 — 알리지 못해도 분석은 이어 간다
        log.debug("stage_average_cache_not_saved", error=type(e).__name__)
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

    ``orchestrator.runner._stage_eta_now`` 가 DB 실측(``load_stage_average_sec``) 을 우선 사용하고,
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
        except Exception as e:  # noqa: BLE001 — 알리지 못해도 분석은 이어 간다
            log.debug("stage_partial_unreadable", error=type(e).__name__)
            existing = {}
        existing.update(partial)
        r.setex(
            f"ada:stage_partial:{job_id}",
            86400,
            json.dumps(existing, ensure_ascii=False, default=str),
        )
    except Exception as e:  # noqa: BLE001 — 알리지 못해도 분석은 이어 간다
        log.debug("stage_partial_not_saved", error=type(e).__name__)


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
    eta_sec: 단계 baseline 잔여 시간(초). 단계 시작 시점에 ``orchestrator.runner._stage_eta_now`` 로 계산해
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
        payload["error"] = mask_pii(str(error))[:1000]  # R-103 — 개인정보를 가려 남긴다
    body = json.dumps(payload)
    # 마지막 진행상황 영속화 — /pipeline/gate 가 실제 진행률/현재 에이전트를 읽어 표시
    try:
        r.set(f"ada:progress:{job_id}", body, ex=3600)
    except Exception as e:  # noqa: BLE001 — 알리지 못해도 분석은 이어 간다
        log.debug("progress_not_saved", error=type(e).__name__)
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
    except Exception as e:  # noqa: BLE001 — 알리지 못해도 분석은 이어 간다
        log.debug("analysis_mark_not_saved", error=type(e).__name__)
