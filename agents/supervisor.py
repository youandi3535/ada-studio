"""agents.supervisor — SupervisorAgent (Day06 §A + Day 1 KB 폴백 + 메트릭).

파이프라인 진입점.
    1) 입력 검증
    2) retry >= 1 시 ErrorKB 조회 → 매칭 시 fast-fail (자동 패치 큐) 우회
    3) HITL — retry >= 2 시 인간 개입
    4) LLM 태스크 분류 (시그널)
"""

from __future__ import annotations

from typing import Any

from ada.core.config import settings
from ada.core.state import PipelineState
from ada.observability.metrics import record_kb_citation
from agents.base import BaseAgent

VALID_CATEGORIES = ("tabular_ml",)

SYSTEM_PROMPT = """당신은 데이터 분석 파이프라인 입력 검증 전문가입니다.
사용자가 제공한 데이터 카테고리, 타겟 컬럼, 자유 질문을 분석하여
task 유형(classification/regression)을
JSON 만 응답하세요.

응답 형식 (반드시 이 키만 포함):
{
  "task": "classification",
  "reason": "타겟 컬럼이 이진 분류(0/1)",
  "confidence": 0.0~1.0
}
"""


class SupervisorAgent(BaseAgent):
    uses_llm = True
    model_name = "claude-sonnet-4-6"
    # ErrorKB 조회로 과거 오류 패턴 인지. rag_reader → env ADA_RAG_ENRICH=on 일 때만 활성.
    uses_db_session = True
    rag_reader = True

    async def __call__(self, state: PipelineState) -> PipelineState:
        async with self.log_agent_run(state):
            # 1) 룰 검증
            ok, errs = self._validate_input(state)
            if not ok:
                return state.with_update(
                    error="; ".join(errs),
                    validation={"is_valid": False, "errors": errs, "warnings": []},
                    next_agent="error_recovery",
                )

            # 2) retry >= 1: ErrorKB 조회 → 매칭 있으면 빠른 폴백
            if state.retry_count >= 1 and state.error:
                kb_match = await self._lookup_error_kb(state.error)
                if kb_match is not None:
                    record_kb_citation(source="error_kb")
                    return state.with_update(
                        kb_citations=list(state.kb_citations) + [f"error_kb:{kb_match['hash']}"],
                        next_agent=kb_match.get("recommended_recovery", "error_recovery"),
                    )

            # 3) HITL — 자동 재시도 한도 초과 시 인간 개입
            if state.retry_count >= 2:
                try:
                    import redis.asyncio as aioredis  # noqa: WPS433

                    r = await aioredis.from_url(settings.redis_url)
                    await r.set(f"ada:hitl:{state.job_id}", "1", ex=86400)
                    await r.aclose()
                except Exception:
                    pass
                return state.with_update(
                    error="최대 자동 재시도 횟수 초과 — 인간 검토 필요",
                    next_agent="error_recovery",
                )

            # 4) Task 분류 — 100% 룰 기반
            #    a. state.task 가 이미 명시되면 그대로 사용
            #    b. tabular: 'auto' 그대로 두고 data_profiler 가 dtype·nunique 룰로 확정
            #       (그 시점에 target dtype 이 명확해 룰 정확도 100%)
            # → supervisor 의 LLM 호출 완전 제거. 단축 ~15s (tabular 케이스).
            task = self._classify_task_rule(state)

            return state.with_update(
                task=task,  # "auto" 가능 — data_profiler 가 최종 결정
                # 파이프라인 진입(첫 시작·재시작 공통) 시 게이트 자동통과 카운터 리셋.
                #   auto_error_handler 가 오류를 auto-resolve 하고 supervisor 로 재시작할 때
                #   re_loop/baseline_re_loop 잔여가 남으면 G2~G4 게이트가 자동통과(사용자 선택 스킵)된다.
                #   error_recovery 경로는 이미 리셋하지만 auto_error_handler→supervisor 경로는 미차단이라
                #   진입점인 여기서 단일 지점 차단. supervisor 는 롤백 루프에 포함되지 않으므로 항상 안전.
                re_loop_count=0,
                baseline_re_loop_count=0,
                next_agent="intent_elicitor",
            )

    @staticmethod
    def _classify_task_rule(state: PipelineState) -> str:
        """G1 단축 I — category 기반 룰 분류. 'auto' 반환 시 data_profiler 가 dtype 으로 확정.

        반환값:
          - 'classification' | 'regression'
          - 'auto' : tabular 케이스 — data_profiler 의 `_resolve_task_from_profile` 가
                     target dtype·nunique 로 최종 결정 (LLM 호출 없음).
        """
        # a. 사용자가 명시한 task 그대로
        if state.task and state.task not in ("auto", "", "unknown"):
            return state.task
        # b. tabular: target dtype 없으면 LLM 폴백
        return "auto"

    # ------------------------------------------------------------------
    async def _lookup_error_kb(self, error_message: str) -> dict[str, Any] | None:
        """ErrorKB 에서 동일 fingerprint 조회. 매칭 없으면 None."""
        if self.session is None:
            return None
        try:
            from sqlalchemy import select

            from ada.db.models import ErrorKB
            from ada.error_handler.auto_handler import fingerprint

            fp = fingerprint(error_message)
            kb = await self.session.scalar(select(ErrorKB).where(ErrorKB.error_hash == fp["hash"]))
            if kb is None or (kb.confidence or 0.0) < 0.7:
                return None
            # ErrorKB 의 JSONB 컬럼은 `fingerprint` 이며 `payload` 컬럼은 존재하지 않는다.
            # recommended_recovery 가 저장돼 있지 않으면 기본값 "error_recovery" 사용.
            kb_meta = kb.fingerprint or {}
            return {
                "hash": fp["hash"],
                "kb_id": str(kb.id),
                "confidence": float(kb.confidence or 0.0),
                "recommended_recovery": kb_meta.get("recommended_recovery", "error_recovery"),
            }
        except Exception as e:
            self.logger.warning("error_kb_lookup_failed", error=str(e))
            return None

    # ------------------------------------------------------------------
    @staticmethod
    def _validate_input(state: PipelineState) -> tuple[bool, list[str]]:
        errs: list[str] = []
        # pending/auto 는 data_profiler 가 자동 감지하는 플레이스홀더 → 여기서 거부 금지
        if state.category not in VALID_CATEGORIES and state.category not in ("pending", "auto"):
            errs.append(f"유효하지 않은 카테고리: {state.category}")
        # target_column 미지정은 여기서 차단하지 않는다 (data_profiler 가 자동 식별).
        if not state.file_id:
            errs.append("file_id 누락")
        return len(errs) == 0, errs
