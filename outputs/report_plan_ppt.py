"""outputs.report_plan_ppt — OUT-01 PPT 를 report_plan(동적 목차)대로 만든다.

기존 ``outputs/fallback_ppt.py::FallbackPresentationGenerator`` (단순판) 는 고정 10 슬라이드 단순 PPT.
이 생성기는 ``state.report_plan`` (ReportArchitect 가 생성한 동적 목차) 을 받아
``outputs/pptx_rendering/pptx_designer.generate_pptx_designed`` 로 렌더링.

디자이너 내부에서 자동 동작:
    - init_registry() 호출 → 30+ 인포그래픽 템플릿 등록
    - 슬라이드마다 REGISTRY.best_for(sl, ctx) 로 fit 점수 최고 템플릿 선택
    - 카테고리별 palette·classification·footer 자동 적용

폴백 정책:
    1. state.report_plan 없음           → 단순판으로 폴백 (경고 로그)
    2. report_plan 있으나 designer 실패 → 단순판으로 폴백 (경고 로그)
    3. 단순판도 예외                       → ReportComposer 가 catch (None path)
    ADA_STRICT_PPT=1 이면 1·2 를 예외로 드러낸다.
"""

from __future__ import annotations

import os
from typing import Any

from outputs.base import OutputGenerator, reattach_pii
from outputs.fallback_ppt import FallbackPresentationGenerator


class ReportPlanPresentationGenerator(OutputGenerator):
    """Architect 기반 PPT 생성기 (OUT-01)."""

    output_code = "OUT-01"
    extension = "pptx"

    def generate(
        self,
        *,
        insights: str,
        best_model: dict[str, Any],
        eda_charts: list[str],
        category: str,
        user_intent: str,
        eval_result: dict[str, Any] | None,
        state: Any = None,
    ) -> str:
        # ADR-008 L2 — PII 마스킹 (designer 호출 전).
        # 단순판으로 폴백하면 그쪽 generate() 가 자체 reattach 하므로 중복 호출되지만,
        # PIIAnonymizer.reattach 는 idempotent.
        insights = reattach_pii(state, insights)
        user_intent = reattach_pii(state, user_intent)
        if eval_result:
            eval_result = {**eval_result, "rationale": reattach_pii(state, eval_result.get("rationale"))}

        # 1) report_plan 유무 체크
        plan_dict = None
        if state is not None:
            try:
                plan_dict = getattr(state, "report_plan", None)
            except Exception:  # noqa: BLE001
                plan_dict = None

        if not plan_dict:
            # state.report_plan 없음 → 바로 단순판
            return self._generate_fallback(
                insights=insights,
                best_model=best_model,
                eda_charts=eda_charts,
                category=category,
                user_intent=user_intent,
                eval_result=eval_result,
                state=state,
            )

        # 2) Architect designer 시도 — 30+ 인포그래픽 자동 매칭
        try:
            from outputs.architect.plan import ReportPlan
            from outputs.context.builder import build_report_context
            from outputs.pptx_rendering.pptx_designer import generate_pptx_designed

            plan = ReportPlan.from_dict(plan_dict)
            ctx = build_report_context(state)

            local = self._tmp()
            generate_pptx_designed(plan, ctx, local)
            return self._upload(local)
        except Exception as e:  # noqa: BLE001
            self.logger_warn("ppt_v2_designer_failed", str(e))
            return self._generate_fallback(
                insights=insights,
                best_model=best_model,
                eda_charts=eda_charts,
                category=category,
                user_intent=user_intent,
                eval_result=eval_result,
                state=state,
            )

    # ------------------------------------------------------------------
    def _generate_fallback(self, **kwargs: Any) -> str:
        """단순판(FallbackPresentationGenerator)에 맡긴다. 동일 job_id·output_code 유지.

        폴백은 디자인 PPT 가 깨진 신호이므로 항상 경고를 남기고,
        ADA_STRICT_PPT=1 이면 폴백 대신 예외로 드러낸다 (테스트·점검용).
        """
        self.logger_warn("ppt_v2_fallback_v1", "디자인 PPT 대신 단순판으로 생성")
        if os.environ.get("ADA_STRICT_PPT") == "1":
            raise RuntimeError("ADA_STRICT_PPT=1 — 단순판 폴백 금지")
        legacy = FallbackPresentationGenerator(self.job_id)
        return legacy.generate(**kwargs)

    # ------------------------------------------------------------------
    def logger_warn(self, event: str, msg: str) -> None:
        """경량 로깅 — base.OutputGenerator 에 logger 없으니 structlog 시도."""
        try:
            from ada.core.logger import get_logger

            get_logger("ReportPlanPresentationGenerator").warning(event, error=msg)
        except Exception:  # noqa: BLE001
            pass
