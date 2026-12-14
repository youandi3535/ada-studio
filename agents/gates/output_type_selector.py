"""agents.gates.output_type_selector — G6 산출물 선택 (PPT 1종)."""

from __future__ import annotations

from typing import Any

from ada.core.state import PipelineState
from agents.gates._base_gate import BaseGate

ALL_OUTPUTS = ["OUT-01"]

_FIXED_PROPOSALS: list[dict[str, Any]] = [
    {
        "id": 1,
        "title": "PPT 프레젠테이션",
        "outputs": ["OUT-01"],
        "rationale": "핵심 분석 결과를 슬라이드로 요약 — 발표·공유에 최적.",
        "score": None,
    },
]


class OutputTypeSelectorAgent(BaseGate):
    gate_code = "G6"
    uses_llm = False
    n_proposals = 1

    async def _propose(self, state: PipelineState) -> list[dict[str, Any]]:
        return list(_FIXED_PROPOSALS)

    def _apply_choice(
        self,
        state: PipelineState,
        user_choice: Any,
        proposals: list[dict[str, Any]],
    ) -> PipelineState:
        uc = user_choice if isinstance(user_choice, dict) else {}

        # 멀티선택: 프론트에서 직접 OUT 코드 목록을 전송
        outs = uc.get("outputs")
        if isinstance(outs, list) and outs:
            outs = [o for o in outs if o in ALL_OUTPUTS]
            if outs:
                self.logger.info("g5_multiselect", outputs=outs)
                return state.with_update(requested_outputs=outs)

        # 단일 순위 선택 fallback
        rank = uc.get("adopted_rank")
        if rank and rank != 0:
            chosen = next((p for p in proposals if p.get("id") == rank), None)
            if chosen and chosen.get("outputs"):
                return state.with_update(requested_outputs=chosen["outputs"])

        return state.with_update(requested_outputs=list(ALL_OUTPUTS))
