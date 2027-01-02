"""api.routes.pipeline — 파이프라인 라우터.

POST /pipeline/start         → 새 job 시작
GET  /pipeline/status/{job}  → 진행 상황
POST /pipeline/context/{job} → 분석하는 동안 사람이 적어 준 글 받기
POST /pipeline/checks/{job}  → 1단계의 세부 단계 하나에 한 확인 받기
POST /pipeline/resume/{job}  → 게이트 응답 후 재개 (같은 답은 한 번만)
POST /pipeline/cancel/{job}  → 분석 그만두기
GET  /pipeline/result/{job}  → 최종 결과
GET  /pipeline/gate/{job}    → 현재 게이트 proposals + 실시간 진행률
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ada.core.config import settings
from ada.core.logger import get_logger
from ada.core.state import PipelineState
from ada.db.models import Job, Output, Upload
from ada.db.session import get_db
from api.schemas.pipeline import (
    OutputItem,
    PersonNotesRequest,
    PipelineResultResponse,
    PipelineResumeRequest,
    PipelineStartRequest,
    PipelineStartResponse,
    PipelineStatusResponse,
    StepCheckRequest,
)
from orchestrator.run_control import (
    EXPIRED,
    KEEP_SEC,
    STILL_RUNNING,
    ask_to_cancel,
    give_back_turn,
    is_running,
    newest,
    take_turn,
)
from orchestrator.saved_state import has_full_state, load_full_state, save_full_state

log = get_logger("api.pipeline")


# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------
router = APIRouter()


# ---------------------------------------------------------------------------
# 엔드포인트
# ---------------------------------------------------------------------------
@router.post("/start", response_model=PipelineStartResponse)
async def start_pipeline(req: PipelineStartRequest, db: AsyncSession = Depends(get_db)) -> PipelineStartResponse:
    upload = await db.scalar(select(Upload).where(Upload.file_id == req.file_id))
    if upload is None:
        raise HTTPException(404, detail="file_id not found")

    job_id = uuid.uuid4()
    job = Job(
        id=job_id,
        file_id=req.file_id,
        category=req.category or "pending",
        target_column=req.target_column,
        user_question=req.user_question,
        user_intent=req.user_intent,
        requested_outputs=req.requested_outputs,
        status="pending",
    )
    db.add(job)
    await db.flush()

    from orchestrator.runner import run_pipeline_task

    state = PipelineState(
        job_id=str(job_id),
        file_id=req.file_id,
        category=req.category or "pending",
        target_column=req.target_column,
        user_question=req.user_question,
        user_intent=req.user_intent,
        requested_outputs=list(req.requested_outputs),
        max_retries=req.max_retries,
    )
    run_pipeline_task.apply_async(args=[str(job_id), state.to_dict()], queue="pipeline")

    return PipelineStartResponse(
        job_id=str(job_id),
        status="pending",
        created_at=job.created_at or datetime.utcnow(),
        estimated_duration_min=10,
    )


@router.get("/status/{job_id}", response_model=PipelineStatusResponse)
async def status(job_id: str, db: AsyncSession = Depends(get_db)) -> PipelineStatusResponse:
    import json as _json

    job = await db.scalar(select(Job).where(Job.id == uuid.UUID(job_id)))
    if job is None:
        raise HTTPException(404, detail="job not found")

    effective_status = job.status
    effective_current_gate = job.current_gate
    error = job.error_message

    # Redis gate_data 로 보정: 활성 게이트가 있으면 DB "completed" 를 "running" 으로 재정의.
    # 에러 복구 후 재시작 시 gate 재통과 과정에서 current_gate=None 이 되어 DB 가 completed 로
    # 잘못 표기되는 경우를 방어한다.
    try:
        import redis as _redis

        _r = _redis.from_url(settings.redis_url, decode_responses=True)
        # resume(재실행) 진행 중에는 직전 실행의 leftover 게이트를 노출하지 않고
        #   '분석 중'으로 보고한다. 재제출 직후 남아있는 상위 게이트(예: G3 재제출 시 G4)를 그대로
        #   노출하면 프론트가 '분석 중(게이트 빔)'을 못 봐 lastSubmittedGate 를 못 비우고 로딩에
        #   영구 고착되던 버그 방지. 재실행 동안만 존재하는 ada:resume_lock 사용(Redis라 DB
        #   event-loop 이슈와 무관). 초기 run 태스크는 락이 없어 정방향 G1 흐름은 영향 없음.
        if job.status == "cancelled":
            pass
        elif _r.get(f"ada:resume_lock:{job_id}"):
            effective_status = "running"
            effective_current_gate = None
        else:
            _raw = _r.get(f"ada:gate_data:{job_id}")
            if _raw:
                _gd = _json.loads(_raw)
                _active_gate = _gd.get("gate")
                # G1(데이터 진단)은 고를 후보 대신 진단 결과와 질문을 보여 준다
                if _active_gate and (_gd.get("proposals") or (_active_gate == "G1" and _gd.get("diagnosis"))):
                    effective_current_gate = _active_gate
                    if effective_status in ("completed", "pending"):
                        effective_status = "running"
            elif job.status == "running" and job.current_gate:  # 답을 기다리는데 이어 갈 것이 지워졌다
                effective_status, effective_current_gate, error = "failed", None, EXPIRED
    except Exception:
        pass

    prog = 100 if effective_status == "completed" else (50 if effective_status == "running" else 0)
    return PipelineStatusResponse(
        job_id=str(job.id),
        status=effective_status,
        category=job.category,
        target_column=job.target_column,
        current_agent=None,
        current_gate=effective_current_gate,
        progress_pct=prog,
        error=error,
        created_at=job.created_at,
        updated_at=job.updated_at,
        requested_outputs=job.requested_outputs or [],
    )


@router.post("/context/{job_id}")
async def tell_about_data(job_id: str, req: PersonNotesRequest, db: AsyncSession = Depends(get_db)) -> dict:
    """분석하는 동안 사람이 적어 준 글을 받는다. 진단은 멈추지 않고, 다음 확인 지점에서 읽어 간다.

    ``version`` 은 진단 결과의 ``notes.version`` 과 견주어 이 글까지 반영됐는지 아는 데 쓴다.
    """
    job = await db.scalar(select(Job).where(Job.id == uuid.UUID(job_id)))
    if job is None:
        raise HTTPException(404, detail="job not found")
    from ada.core.job_progress import get_redis
    from tools.person_notes import save_notes

    try:
        intent = {"when": req.when, "horizon": req.horizon, "success": req.success}
        notes = save_notes(get_redis(), job_id, req.about, req.goal, intent)
    except Exception as e:  # noqa: BLE001 — 적은 글이 사라진 줄 모르고 넘어가지 않게 화면에 알린다
        log.warning("person_notes_not_saved", error=type(e).__name__)
        raise HTTPException(503, detail="적어 주신 글을 저장하지 못했습니다. 잠시 뒤 다시 눌러 주세요.") from e
    if notes.text:
        job.user_question = notes.text
        await db.flush()
    return {"job_id": job_id, "version": notes.version}


@router.post("/checks/{job_id}")
async def check_step(job_id: str, req: StepCheckRequest, db: AsyncSession = Depends(get_db)) -> dict:
    """1단계의 세부 단계 하나에 사람이 한 확인을 적고, 새 확인 상태를 돌려준다. 진단이 도는 동안에도 받는다."""
    job = await db.scalar(select(Job).where(Job.id == uuid.UUID(job_id)))
    if job is None:
        raise HTTPException(404, detail="job not found")
    if job.status == "cancelled":
        raise HTTPException(409, detail="그만둔 분석입니다. 파일을 다시 올려 시작해 주세요.")
    from ada.core.substep_records import SubstepRecords
    from agents.data_diagnosis.substep_review import WrongCheckError, describe_review, mark_step
    from tools.file_store import get_store

    records = SubstepRecords(get_store(), job_id)
    try:
        mark_step(records, req.step, req.state, req.note, req.seen)
    except WrongCheckError as e:
        raise HTTPException(409, detail=str(e)) from e
    return describe_review(records)


def _add_progress(job_id: str, data: dict) -> None:
    """실행기가 알리는 진행률과, 단계가 도는 동안 조금씩 보내는 화면 값."""
    import json

    from ada.core.job_progress import get_redis

    try:
        rc = get_redis()
        progress, partial = rc.get(f"ada:progress:{job_id}"), rc.get(f"ada:stage_partial:{job_id}")
        pr, partial = json.loads(progress or "{}"), json.loads(partial or "{}")
    except Exception as e:  # noqa: BLE001 — 진행률이 없어도 나머지 화면은 보인다
        log.warning("progress_not_read", error=type(e).__name__)
        return
    if pr:
        data.update(current_agent=pr.get("agent"), progress_pct=pr.get("progress"), progress_ts=pr.get("ts"))
    # eta_* : 단계를 시작할 때 어림한 남은 시간. 화면이 첫 1초부터 쓴다
    data.update({k: pr[k] for k in ("eta_sec", "eta_base_ts") if pr.get(k) is not None})
    data.update({f"pipeline_{k}": pr[k] for k in ("status", "error") if pr.get(k)})
    if partial:
        data["stage_partial"] = partial


def _refresh_review(job_id: str, data: dict) -> None:
    """화면에 내려보낼 1단계 화면 값에 지금의 확인을 넣는다.

    화면 값은 진단하는 쪽이 만들어 그 뒤에 한 확인이 없고, 예전에 만든 화면 값에는 확인 자리가 아예 없다.
    """
    views = [(data.get("diagnosis") or {}).get("view"), (data.get("stage_partial") or {}).get("diagnosis_view")]
    views = [v for v in views if v and not (v.get("finished") and v.get("review"))]
    if not views:
        return
    from ada.core.substep_records import SubstepRecords
    from agents.data_diagnosis.substep_review import describe_review
    from tools.file_store import get_store

    try:
        review = describe_review(SubstepRecords(get_store(), job_id))
    except Exception as e:  # noqa: BLE001 — 기록을 읽지 못하면 진단하는 쪽이 만든 값을 그대로 보인다
        log.warning("review_not_refreshed", error=type(e).__name__)
        return
    for view in views:
        view["review"] = review


@router.post("/resume/{job_id}")
async def resume(job_id: str, req: PipelineResumeRequest, db: AsyncSession = Depends(get_db)) -> dict:
    job = await db.scalar(select(Job).where(Job.id == uuid.UUID(job_id)))
    if job is None:
        raise HTTPException(404, detail="job not found")
    if job.status == "cancelled":
        raise HTTPException(409, detail="그만둔 분석입니다. 파일을 다시 올려 시작해 주세요.")
    from ada.core.job_progress import get_redis
    from orchestrator.runner import resume_pipeline_task

    r = get_redis()
    if not has_full_state(r, job_id):  # Redis 가 비었어도 파일에 남아 있으면 이어 간다
        raise HTTPException(410, detail=EXPIRED)
    if req.gate == "G1" and is_running(r, job_id):  # 줄 세워 두면 한참 뒤에 지난 질문의 답으로 적용된다
        raise HTTPException(409, detail=STILL_RUNNING)
    if not take_turn(r, job_id, req.turn):
        return {"job_id": job_id, "gate": req.gate, "queued": False, "reason": "already"}
    r.delete(f"ada:cancel:{job_id}")  # 멈춘 줄 알고 끝냈던 작업을 사람이 다시 이어 간다
    # 앞 실행이 남긴 '완료'·'실패' 표시와 화면을 치운다. 실행기가 시작할 때까지 남아 있으면 옛 결과로 튄다
    left = f"ada:gate_data:{job_id}"
    before, screen = (job.status, job.current_gate, job.error_message), r.get(left)
    r.delete(left, f"ada:progress:{job_id}")
    try:
        job.status, job.current_gate, job.error_message = "running", None, None
        job.updated_at = datetime.now(timezone.utc)
        await db.commit()  # 실행기가 먼저 적은 상태를 이 요청이 나중에 덮지 않게, 맡기기 전에 적어 둔다
        resume_pipeline_task.apply_async(
            args=[job_id, {"gate": req.gate, "choice": req.choice}],
            queue="pipeline",
            task_id=newest(r, job_id),
        )
    except Exception:
        give_back_turn(r, job_id, req.turn)
        if screen:
            r.set(left, screen, ex=KEEP_SEC)
        job.status, job.current_gate, job.error_message = before
        await db.commit()
        raise
    return {"job_id": job_id, "gate": req.gate, "queued": True}


@router.post("/cancel/{job_id}")
async def cancel(job_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """분석을 그만둔다. 돌고 있으면 실행기가 1초 안에 알아채 하던 AI 호출까지 끊는다."""
    job = await db.scalar(select(Job).where(Job.id == uuid.UUID(job_id)))
    if job is None:
        raise HTTPException(404, detail="job not found")
    if job.is_terminal:
        return {"job_id": job_id, "status": job.status}
    from ada.core.job_progress import get_redis

    job.status, job.current_gate = "cancelled", None
    job.updated_at = datetime.now(timezone.utc)
    await db.commit()
    ask_to_cancel(get_redis(), job_id)
    return {"job_id": job_id, "status": "cancelled"}


@router.get("/result/{job_id}", response_model=PipelineResultResponse)
async def result(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    expiry: int = 3600,
) -> PipelineResultResponse:
    """파이프라인 결과 — Output 테이블 + 다운로드 주소(/pipeline/download).

    ``expiry`` 는 예전 호출과의 호환용으로만 받는다(로컬 저장소 주소는 만료가 없다).
    """
    job = await db.scalar(select(Job).where(Job.id == uuid.UUID(job_id)))
    if job is None:
        raise HTTPException(404, detail="job not found")

    rows = (
        await db.scalars(select(Output).where(Output.job_id == uuid.UUID(job_id)).order_by(Output.created_at.asc()))
    ).all()

    items: list[OutputItem] = []
    from tools.file_store import LocalFileStore

    for row in rows:
        key = LocalFileStore.object_key(row.minio_path)
        filename = Path(key).name or "(unnamed)"
        url = f"/pipeline/download/{job.id}/{row.output_code}"

        items.append(
            OutputItem(
                code=row.output_code,
                filename=filename,
                minio_path=row.minio_path,
                size_bytes=row.file_size_bytes,
                generation_ms=row.generation_ms,
                status=row.status or "completed",
                url=url,
            )
        )

    return PipelineResultResponse(
        job_id=str(job.id),
        status=job.status,
        outputs=items,
        requested_outputs=list(job.requested_outputs or []),
    )


@router.get("/gate/{job_id}")
async def gate_detail(job_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """현재 게이트 proposals + 실시간 진행률/에이전트.

    runner._save_gate_data() 가 Redis 에 저장한 ada:gate_data:{job_id} 를 직접 읽어
    graph.get_state() 와 워커 전용 패키지(matplotlib 등) 없이 동작한다.
    """
    job = await db.scalar(select(Job).where(Job.id == uuid.UUID(job_id)))
    if job is None:
        raise HTTPException(404, detail="job not found")

    data: dict = {
        "gate": job.current_gate,
        "category": job.category,
        "target_column": job.target_column,
        "proposals": [],
        "user_choice": None,
        "insights": None,
        "eval_result": None,
        "best_model": None,
        "eda_summary": None,
        "output_paths": {},
        "requested_outputs": [],
    }

    try:
        import json as _json2

        import redis as _redis2

        from ada.core.config import settings as _s2

        _rc2 = _redis2.Redis.from_url(_s2.redis_url)
        _raw_gate = _rc2.get(f"ada:gate_data:{job_id}")
        if _raw_gate:
            _gd = _json2.loads(_raw_gate)
            data["gate"] = _gd.get("gate") or job.current_gate
            data["proposals"] = _gd.get("proposals") or []
            # 직전 단계 결과 필드 전부를 게이트 화면에 노출 (eda_summary/eval_result 추가)
            # G1 단축 Z' — g2_pending 추가 (gate_direction 진행 중 신호)
            # G3~G6 풍부 데이터 forward 확장. PipelineState 에 있던 필드들이
            #   응답에 누락되어 frontend 가 undefined 만 받던 문제 해결.
            #   사용자가 강조: "G1·G2 처럼 G3~G6 도 실시간 분석 내용 받아와야 함" → 같은 forward 패턴 적용.
            for k in (
                "category",
                "target_column",
                "insights",
                "data_profile",
                "diagnosis",  # 1단계 진단 결과·질문·판정
                "requested_outputs",
                "best_model",
                "pipeline_status",
                "eda_summary",
                "eval_result",
                "g2_pending",
                "turn",  # 이 화면의 답을 한 번만 받으려고 함께 돌려보내는 번호
                "topic_proposals",  # G2 Sub-1 주제 후보 forward
                "topic",  # 1단계 끝에서 정한 주제 — 있으면 2단계는 주제를 다시 묻지 않는다
                # G3~G6 모달 콘텐츠용 풍부 필드 추가:
                "chosen_recipe",  # G2 선택 결과 = G3 모달 첫 행
                "user_intent",  # G1 사용자 의도 = G2 이후 화면 컨텍스트
                "preprocessing_strategy",  # G3 strategist 결과 = G4 모달
                "feature_engineering",  # G3 strategist 결과 = G4 모달
                "preprocessing_plan",  # G3 plan steps
                "candidate_models",  # G4 model_selection 결과 = G5 모달
                "best_params",  # G4 tuner 결과 = G5 모달
                "explainability",  # G5 결과 = G6 모달
                "baseline_not_beaten",  # G5 "계속/처음으로" 선택 팝업 트리거
            ):
                v = _gd.get(k)
                if v is not None:
                    # gate_data 의 stale "category": "pending" 이
                    # job.category(이미 _persist_detection 으로 정확히 갱신됨)를
                    # 다시 "pending" 으로 덮어써서 아래 휴리스틱이 tabular_ml 로
                    # 강제 확정시키는 문제 방지.
                    if (
                        k == "category"
                        and (not v or v == "pending")
                        and data.get("category") not in (None, "", "pending")
                    ):
                        continue
                    data[k] = v
            # output_paths: gate_data 값이 있으면 DB 값을 덮어씀 (완료 후 저장된 게 정확)
            if _gd.get("output_paths"):
                data["output_paths"] = {**(data.get("output_paths") or {}), **_gd["output_paths"]}
    except Exception:  # noqa: BLE001
        pass

    # data_diagnosis 가 통과할 때 기록한 고정 키.
    # ada:gate_data 의 category 가 아직 없거나(0~수초) "pending" 이어도, 이 키는 detection
    # 시점에 한 번만 쓰여 이후 절대 덮어쓰이지 않으므로 휴리스틱보다 먼저, 최우선으로 신뢰한다.
    if not data.get("category") or data.get("category") == "pending":
        try:
            import redis as _redis3

            from ada.core.config import settings as _s3

            _rc3 = _redis3.Redis.from_url(_s3.redis_url, decode_responses=True)
            _pinned = _rc3.get(f"ada:category:{job_id}")
            if _pinned:
                data["category"] = _pinned
        except Exception:  # noqa: BLE001
            pass

    # category 누락/pending 보정: target 과 데이터가 있으면 tabular_ml, 아니면 pending 유지
    # (frontend prefetchResult.category 폴백).
    if not data.get("category") or data.get("category") == "pending":
        _dp = data.get("data_profile") or {}
        _target = data.get("target_column") or _dp.get("detected_target")
        _rows = int(_dp.get("rows") or (_dp.get("shape") or {}).get("rows") or 0)
        if _target and _rows > 0:
            data["category"] = "tabular_ml"

    try:
        rows = (await db.scalars(select(Output).where(Output.job_id == job.id))).all()
        if rows:
            data["output_paths"] = {o.output_code: o.minio_path for o in rows}
    except Exception:  # noqa: BLE001
        pass

    _add_progress(job_id, data)
    _refresh_review(job_id, data)

    if job.status in ("failed", "completed") and not data.get("pipeline_status"):
        data["pipeline_status"] = job.status
        if job.status == "failed" and job.error_message:
            data["pipeline_error"] = job.error_message

    # resume(재실행) 진행 중에는 leftover 게이트/제안을 숨겨 프론트가 '분석 중'을 보게 한다.
    #   (status 엔드포인트와 동일 가드 — 재제출 직후 stale 상위 게이트가 노출돼 프론트가 analyzing 을
    #    못 보고 lastSubmittedGate 를 못 비워 로딩에 고착되던 버그 방지. 재실행 종료 시 락 해제 → 신규
    #    게이트가 그때 노출됨. 초기 run 태스크는 락이 없어 정방향 흐름 무영향.)
    try:
        import redis as _rlk

        from ada.core.config import settings as _slk

        if _rlk.Redis.from_url(_slk.redis_url, decode_responses=True).get(f"ada:resume_lock:{job_id}"):
            data["gate"] = None
            data["proposals"] = []
            data["pipeline_status"] = "running"
    except Exception:  # noqa: BLE001
        pass

    # G3(방법론) 화면 진입 감지 → 전처리 윤색 선계산 1회 디스패치.
    #   사용자가 방법론을 고르는 동안 worker(-c 2)가 plan+윤색을 미리 만들어 Redis 캐시에 저장 →
    #   resume 후 preprocessing_strategist 가 캐시 히트로 즉시 표시(품질 보장·0 블록). G2 eda_prefetch 동형.
    #   gate_detail 은 폴링되므로 NX 락으로 job 당 1회만 디스패치. 실패/미완은 노드가 그 자리 폴백.
    if data.get("gate") == "G3":
        try:
            import redis as _rp

            from ada.core.config import settings as _sp

            _rcp = _rp.Redis.from_url(_sp.redis_url)
            if _rcp.set(f"ada:g3_pre_prefetch_lock:{job_id}", "1", nx=True, ex=600):
                from orchestrator.runner import prefetch_preprocessing_plan_task

                prefetch_preprocessing_plan_task.apply_async(args=[job_id], queue="pipeline")
                log.info("g3_pre_prefetch_dispatched", job_id=job_id)
        except Exception as e:  # noqa: BLE001
            log.warning("g3_pre_prefetch_dispatch_failed", error=str(e))

    return data


# ---------------------------------------------------------------------------
# 산출물 다운로드 프록시 — 파일 저장소의 파일을 API 가 중계
# ---------------------------------------------------------------------------
_DL_META: dict[str, tuple[str, str]] = {
    "OUT-01": ("application/vnd.openxmlformats-officedocument.presentationml.presentation", "presentation.pptx"),
}


@router.get("/download/{job_id}/{output_code}")
async def download_output(job_id: str, output_code: str, db: AsyncSession = Depends(get_db)) -> None:
    """파일 저장소의 산출물을 스트리밍 다운로드 (브라우저 직접 요청용)."""
    import io as _io
    import json as _json

    import redis as _redis
    from fastapi.responses import StreamingResponse

    from ada.core.config import settings as _s
    from tools.file_store import get_store

    # 1) Redis gate_data 의 output_paths (완료 직후 1차 소스)
    minio_path: str | None = None
    try:
        _r = _redis.from_url(_s.redis_url, decode_responses=True)
        _raw = _r.get(f"ada:gate_data:{job_id}")
        if _raw:
            _gd = _json.loads(_raw)
            minio_path = (_gd.get("output_paths") or {}).get(output_code)
    except Exception:  # noqa: BLE001
        minio_path = None  # Redis 실패는 비치명 — 아래 DB 폴백으로 이어간다.

    # 2) Redis 누락·만료 시 DB Output 행으로 폴백.
    #    완료 페이지의 다운로드 버튼은 DB Output 행으로도 렌더되므로(status 응답), Redis gate_data
    #    가 비어도 DB 경로로 실제 다운로드가 되게 한다. 이 폴백이 없으면 '버튼은 보이는데 클릭 시
    #    404 JSON' → 브라우저가 ada_pptx.json 으로 저장하던 다운로드 버그가 난다.
    if not minio_path:
        try:
            jid = uuid.UUID(job_id)
            row = await db.scalar(select(Output).where(Output.job_id == jid, Output.output_code == output_code))
            if row is not None:
                minio_path = row.minio_path
        except Exception:  # noqa: BLE001
            minio_path = None

    if not minio_path:
        raise HTTPException(404, f"{output_code} 파일이 생성되지 않았습니다.")

    try:
        store = get_store()
        key = store.object_key(minio_path)
        body = store.download_bytes(key)
    except Exception as e:
        raise HTTPException(500, f"파일 다운로드 실패: {e}") from e

    ct, fname = _DL_META.get(output_code, ("application/octet-stream", "output.bin"))
    return StreamingResponse(
        _io.BytesIO(body),
        media_type=ct,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ---------------------------------------------------------------------------
# G2 Sub-1 주제 선정 후 분석 방향 LLM 재호출
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# G2 분석 방향 백그라운드 선(先)생성 캐시.
#   주제 5개를 사용자가 고르기 전에 미리 생성해 Redis 에 캐싱 → 선택 시 즉시 반환(대기 0).
#   추천(첫 주제)부터 순차 생성. 직접 입력(custom)은 캐시에 없어 기존대로 동기 생성됨.
#   캐시 구조: Redis Hash  ada:g2_dircache:{job_id}
#     field = 주제 제목 텍스트, value = {"status":"pending"|"done"|"error","proposals":[...]}
# ---------------------------------------------------------------------------
_DIRECTION_CACHE_TTL = 86400


def _direction_cache_key(job_id: str) -> str:
    return f"ada:g2_dircache:{job_id}"


def _diagnosis_mark(state) -> str | None:
    """이 후보가 어느 진단 결과를 보고 만들어졌는지. 진단이 바뀌면 값이 달라진다."""
    tabular = (state.category_extras or {}).get("tabular") or {}
    return (tabular.get("diagnosis") or {}).get("passed")


def _direction_cache_get(r, job_id: str, topic: str, mark: str | None) -> dict | None:
    """캐시에서 해당 주제 엔트리(dict) 조회. 없거나, 바뀌기 전 진단으로 만든 것이거나, 오류면 None."""
    import json as _json

    try:
        raw = r.hget(_direction_cache_key(job_id), topic.strip())
        if not raw:
            return None
        entry = _json.loads(raw)
        return entry if entry.get("mark") == mark else None
    except Exception:  # noqa: BLE001
        return None


async def _direction_cache_wait(r, job_id: str, topic: str, mark: str | None, timeout_s: float = 175.0):
    """prefetch 가 생성 중(pending)이면 done 될 때까지 폴링 — 중복 LLM 호출 방지.

    완료되면 proposals(list) 반환, error 또는 timeout 이면 None(→ 호출측이 동기 생성 폴백).
    """
    import asyncio as _asyncio

    waited = 0.0
    step = 0.5
    while waited < timeout_s:
        await _asyncio.sleep(step)
        waited += step
        entry = _direction_cache_get(r, job_id, topic, mark)
        if not entry:
            continue
        st = entry.get("status")
        if st == "done" and entry.get("proposals"):
            return entry["proposals"]
        if st == "error":
            return None
    return None


@router.post("/gate/G2/directions/{job_id}")
async def propose_directions_for_topic(job_id: str, req: dict) -> dict:
    """G2 Sub-1 주제 선택 후 분석 방향 LLM 호출.

    Body: {"topic": "선택된 주제 텍스트"}
    Response: {"proposals": [{id,title,rationale,...}], "topic": "..."}

    동작:
      1) Redis full_state 로드 → PipelineState 복원
      2) AnalysisProposerAgent.propose_directions_with_topic(state, topic) 호출
      3) Redis ada:gate_data 의 proposals 갱신 + g2_pending=False
      4) Redis ada:full_state 의 gate_responses[G2] 갱신 (proposals + topic)
      5) 응답 반환 (재개 시 runner 가 full_state 의 gate_responses 를 읽는다)
    """
    import json as _json

    import redis as _redis

    from ada.core.state import PipelineState
    from agents.gates.analysis_proposer import AnalysisProposerAgent

    topic = ((req or {}).get("topic") or "").strip()
    if not topic:
        raise HTTPException(400, "topic required")

    r = _redis.Redis.from_url(settings.redis_url)

    state_dict = load_full_state(r, job_id)
    if not state_dict:
        raise HTTPException(404, "state not found")
    try:
        state = PipelineState(**state_dict)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"state reconstruction failed: {e}") from e

    # 캐시 우선: prefetch 가 이미 만든 분석 방향이면 즉시 사용(대기 0).
    #   pending(생성 중)이면 완료까지 대기해 중복 LLM 호출을 피한다.
    #   캐시 미스(직접 입력 등)면 기존대로 그 자리에서 동기 생성.
    new_proposals = None
    mark = _diagnosis_mark(state)
    _cached = _direction_cache_get(r, job_id, topic, mark)
    if _cached and _cached.get("status") == "done" and _cached.get("proposals"):
        new_proposals = _cached["proposals"]
        log.info("g2_directions_cache_hit", topic=topic[:60])
    elif _cached and _cached.get("status") == "pending":
        new_proposals = await _direction_cache_wait(r, job_id, topic, mark)
        if new_proposals is not None:
            log.info("g2_directions_cache_wait_hit", topic=topic[:60])
    if new_proposals is None:
        agent = AnalysisProposerAgent()
        try:
            new_proposals = await agent.propose_directions_with_topic(state, topic)
        except Exception as e:  # noqa: BLE001
            log.warning("g2_directions_endpoint_failed", error=str(e))
            raise HTTPException(500, "direction generation failed") from e

    new_gate_responses = dict(state_dict.get("gate_responses") or {})
    new_gate_responses["G2"] = {
        **(new_gate_responses.get("G2") or {}),
        "proposals": new_proposals,
        "topic": topic,
        "awaiting_decision": True,
    }

    # 1) Redis gate_data 갱신
    try:
        raw_gd = r.get(f"ada:gate_data:{job_id}")
        gd = _json.loads(raw_gd) if raw_gd else {}
        gd["proposals"] = new_proposals
        gd["g2_pending"] = False
        r.set(
            f"ada:gate_data:{job_id}",
            _json.dumps(gd, ensure_ascii=False, default=str),
            ex=KEEP_SEC,
        )
    except Exception as e:  # noqa: BLE001
        log.warning("g2_gate_data_patch_failed", error=str(e))

    # 2) Redis full_state 갱신
    try:
        state_dict["gate_responses"] = new_gate_responses
        save_full_state(r, job_id, state_dict)
    except Exception as e:  # noqa: BLE001
        log.warning("g2_full_state_patch_failed", error=str(e))

    return {"proposals": new_proposals, "topic": topic}


async def _dispatch_eda_insights_prefetch(state) -> None:
    """C′-1 — EDA 인사이트 선계산을 worker Celery 태스크로 위임.

    api 컨테이너엔 pandas 가 없어 직접 계산 불가 → worker(pandas 보유)에서 실행, 결과는 Redis 캐시.
    resume 시 eda_agent 노드가 캐시 재사용해 _dynamic_insights(120~160초)를 스킵한다.
    """
    if not state.job_id:
        return
    try:
        from orchestrator.runner import prefetch_eda_insights_task

        prefetch_eda_insights_task.apply_async(args=[state.job_id], queue="pipeline")
        log.info("g2_eda_prefetch_dispatched", job_id=state.job_id)
    except Exception as e:  # noqa: BLE001
        log.warning("g2_eda_prefetch_dispatch_failed", error=str(e))


async def _prefetch_methodology(state, ck_key, rec_topic) -> None:
    """C′-2 — 추천 주제의 추천 방향(directions[0])으로 방법론 후보 선계산 → 캐시.

    추천 주제의 directions 캐시에서 첫 방향 제목을 읽어 methodology LLM 을 미리 돌린다.
    resume 시 gate_methodology 노드가 (job_id, 방향제목, category) 일치하면 재사용(63~87초 절감).
    실패·미완은 무시 → 노드가 기존대로 그 자리에서 생성(폴백).
    """
    import json as _json

    import redis as _redis

    from agents.gates.methodology_proposer import (
        MethodologyProposerAgent,
        methodology_cache_get,
        methodology_cache_set,
    )

    if not state.job_id:
        return
    try:
        r = _redis.Redis.from_url(settings.redis_url)
        raw = r.hget(ck_key, rec_topic)
        if not raw:
            return
        d = _json.loads(raw)
        props = [p for p in (d.get("proposals") or []) if isinstance(p, dict) and not p.get("is_custom")]
        rec_dir = (props[0].get("title") or "").strip() if props else ""
    except Exception as e:  # noqa: BLE001
        log.warning("g2_method_prefetch_read_failed", error=str(e))
        return
    if not rec_dir:
        return
    if methodology_cache_get(state.job_id, rec_dir, state.category):
        return  # 이미 캐시됨
    try:
        llm_opts = await MethodologyProposerAgent()._generate_for_title(state, rec_dir)
    except Exception as e:  # noqa: BLE001
        log.warning("g2_method_prefetch_llm_failed", error=str(e))
        return
    if llm_opts:
        methodology_cache_set(state.job_id, rec_dir, state.category, llm_opts)
        log.info("g2_method_prefetch_done", n=len(llm_opts), direction=rec_dir[:50])


@router.post("/gate/G2/directions/prefetch/{job_id}")
async def prefetch_directions_for_topics(job_id: str, req: dict) -> dict:
    """G2 주제 5개의 분석 방향을 백그라운드 선(先)생성.

    Body: {"topics": ["추천주제", "주제2", ...]}  (배열 첫번째=추천 → 제일 먼저 생성)

    동작:
      - 즉시 응답 반환(fire-and-forget). 실제 생성은 asyncio background task 가 수행.
      - 추천부터 순차로 propose_directions_with_topic 호출 → Redis 캐시에 저장.
      - Ollama(qwen2.5:7b, CPU)는 동시 호출 시 경합으로 더 느려지므로 반드시 '순차' 생성.
      - 사용자가 '선택 완료' 를 누르면 /directions/{job_id} 가 이 캐시를 먼저 조회 → 즉시 응답.
      - job 단위 Redis 락으로 중복 prefetch task 기동을 막는다.
    """
    import asyncio as _asyncio
    import json as _json

    import redis as _redis

    from ada.core.state import PipelineState
    from agents.gates.analysis_proposer import AnalysisProposerAgent

    topics = [t.strip() for t in ((req or {}).get("topics") or []) if isinstance(t, str) and t.strip()][:5]
    if not topics:
        return {"status": "no_topics", "count": 0}

    r = _redis.Redis.from_url(settings.redis_url)
    saved = load_full_state(r, job_id)
    if not saved:
        raise HTTPException(404, "state not found")
    try:
        state = PipelineState(**saved)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"state reconstruction failed: {e}") from e

    ck, mark = _direction_cache_key(job_id), _diagnosis_mark(state)
    lock_key = f"{ck}:lock"
    # job 당 1회만 prefetch 기동 (중복 task 방지). 10분 후 자동 해제.
    if not r.set(lock_key, "1", nx=True, ex=600):
        return {"status": "already_running", "count": len(topics)}

    async def _runner() -> None:
        rr = _redis.Redis.from_url(settings.redis_url)
        agent = AnalysisProposerAgent()
        try:
            for idx, topic in enumerate(topics):  # topics[0] = 추천 → 제일 먼저
                try:
                    if (_direction_cache_get(rr, job_id, topic, mark) or {}).get("status") == "done":
                        continue  # 이미 생성됨 — skip
                    pending = {"status": "pending", "topic": topic, "mark": mark}
                    rr.hset(ck, topic, _json.dumps(pending, ensure_ascii=False))
                    proposals = await agent.propose_directions_with_topic(state, topic)
                    rr.hset(
                        ck,
                        topic,
                        _json.dumps(
                            {"status": "done", "topic": topic, "proposals": proposals, "mark": mark},
                            ensure_ascii=False,
                            default=str,
                        ),
                    )
                    log.info("g2_prefetch_done", topic=topic[:60])
                except Exception as e:  # noqa: BLE001
                    log.warning("g2_prefetch_topic_failed", topic=topic[:60], error=str(e))
                    try:
                        failed = {"status": "error", "topic": topic, "mark": mark}
                        rr.hset(ck, topic, _json.dumps(failed, ensure_ascii=False))
                    except Exception:  # noqa: BLE001
                        pass
                # C′-1·C′-2: 추천 주제 directions 직후 EDA·방법론 선계산(resume-임계 최우선).
                if idx == 0:
                    try:
                        await _dispatch_eda_insights_prefetch(state)
                    except Exception as e:  # noqa: BLE001
                        log.warning("g2_eda_prefetch_failed", error=str(e))
                    try:
                        await _prefetch_methodology(state, ck, topic)
                    except Exception as e:  # noqa: BLE001
                        log.warning("g2_method_prefetch_failed", error=str(e))
            try:
                rr.expire(ck, _DIRECTION_CACHE_TTL)
            except Exception:  # noqa: BLE001
                pass
        finally:
            try:
                rr.delete(lock_key)
            except Exception:  # noqa: BLE001
                pass

    _asyncio.create_task(_runner())
    return {"status": "prefetching", "count": len(topics)}
