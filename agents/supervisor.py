"""agents.supervisor — SupervisorAgent (Day06 §A).

파이프라인 진입점.
    1) 입력 검증
    2) 룰 기반 태스크 분류
"""

from __future__ import annotations

from ada.core.state import PipelineState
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
    # rag_reader → env ADA_RAG_ENRICH=on 일 때만 활성.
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

            # 2) Task 분류 — 100% 룰 기반
            #    a. state.task 가 이미 명시되면 그대로 사용
            #    b. tabular: 'auto' 그대로 두고 data_profiler 가 dtype·nunique 룰로 확정
            #       (그 시점에 target dtype 이 명확해 룰 정확도 100%)
            # → supervisor 의 LLM 호출 완전 제거. 단축 ~15s (tabular 케이스).
            task = self._classify_task_rule(state)

            return state.with_update(
                task=task,  # "auto" 가능 — data_profiler 가 최종 결정
                # 파이프라인 진입 시 게이트 자동통과 카운터 리셋 — re_loop/baseline_re_loop 잔여가 남으면
                #   G2~G4 게이트가 자동통과(사용자 선택 스킵)된다. supervisor 는 롤백 루프에 포함되지 않으므로 안전.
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
