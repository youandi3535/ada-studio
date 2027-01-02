"""api.schemas.pipeline — 파이프라인 요청/응답 스키마."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Category = Literal["tabular_ml"]
GateCode = Literal["G1", "G2", "G3", "G4", "G5", "G6"]
OutputCode = Literal["OUT-01"]


class PipelineStartRequest(BaseModel):
    file_id: str
    # 게이트 주도: 미지정 시 데이터 프로파일 기반 자동 탐지 → G2 에서 사용자 확인/override
    category: Category | None = None
    target_column: str | None = None
    user_question: str | None = None
    user_intent: str | None = None
    max_retries: int = Field(default=3, ge=1, le=10)
    requested_outputs: list[OutputCode] = Field(default_factory=list)


class PipelineStartResponse(BaseModel):
    job_id: str
    status: str = "pending"
    created_at: datetime
    estimated_duration_min: int | None = None


class PersonNotesRequest(BaseModel):
    """분석하는 동안 적어 준 글. 둘 다 비어 있으면 '적을 것이 없다'는 답이다."""

    about: str = Field(default="", max_length=4000)  # 어떤 데이터인지
    goal: str = Field(default="", max_length=4000)  # 무엇을 알고 싶은지
    when: str = Field(default="", max_length=20)  # 언제 예측하나 (tools.person_notes.INTENTS)
    horizon: str = Field(default="", max_length=20)  # 얼마나 앞을
    success: str = Field(default="", max_length=20)  # 성공의 기준


class StepCheckRequest(BaseModel):
    """1단계의 세부 단계 하나에 사람이 한 확인."""

    step: str = Field(max_length=40)
    state: Literal["ok", "fix"]
    note: str = Field(default="", max_length=4000)  # 고칠 내용. 고르기만 하고 아직 적지 않았으면 비어 있다
    seen: str = Field(default="", max_length=40)  # 그때 보고 있던 결과의 지문


class PipelineResumeRequest(BaseModel):
    gate: GateCode
    choice: dict[str, Any]
    turn: str | None = Field(default=None, max_length=64)  # 답한 화면의 번호 — 같은 화면의 답은 한 번만 쓴다


class PipelineStatusResponse(BaseModel):
    job_id: str
    status: str
    category: str | None = None  # 게이트 주도: 자동탐지/확정된 카테고리
    target_column: str | None = None  # 자동탐지/확정된 타깃
    current_agent: str | None = None
    current_gate: str | None = None
    progress_pct: int = 0
    # 단계 baseline ETA — 단계 시작 시점에 file_size/rows/cols 기반으로 계산된 잔여 초.
    # 프론트가 (현재시각 - eta_base_ts) 만큼 감소시켜 표시한다.
    eta_sec: int | None = None
    eta_base_ts: float | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    requested_outputs: list[str] = []
    output_paths: dict[str, str] = {}


# ----- /pipeline/result 응답 스키마 -----
class OutputItem(BaseModel):
    """outputs 테이블 한 행 + 다운로드 주소.

    Frontend 가 이 항목을 다운로드 카드로 그린다.
    """

    code: str  # OUT-01
    filename: str  # presentation.pptx 등
    minio_path: str  # 저장소 상대 키 (예: outputs/OUT-01/<job>/x.pptx). 컬럼 이름은 호환 유지
    size_bytes: int | None = None
    generation_ms: int | None = None
    status: str = "completed"
    url: str | None = None  # /pipeline/download/{job_id}/{code}
    url_expires_in: int | None = None  # 만료 없음


class PipelineResultResponse(BaseModel):
    job_id: str
    status: str  # job 상태 (completed / running / failed ...)
    outputs: list[OutputItem] = []
    requested_outputs: list[str] = []  # 요청된 코드 (참고용)
