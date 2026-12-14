"""agents.metrics_aggregator — MetricsAggregatorAgent (Day08).

후보별 메트릭 정규화 후 best_model 선정.
classification : val_f1 최대
regression     : val_r2 최대
"""

from __future__ import annotations

from typing import Any

from ada.core.state import PipelineState
from agents.base import BaseAgent

CATEGORY_OBJECTIVE = {
    "tabular_ml": ("val_f1", "max"),
}


class MetricsAggregatorAgent(BaseAgent):
    uses_llm = False

    async def __call__(self, state: PipelineState) -> PipelineState:
        async with self.log_agent_run(state):
            metric_key, direction = CATEGORY_OBJECTIVE.get(state.category, ("val_f1", "max"))
            # best_model 선정에서 baseline(Dummy/LR/Ridge 등) 제외.
            #   baseline 은 비교용(improvement_over_baseline)이지 추천 대상이 아니다. baseline 이
            #   metric 1등이어도 추천되면 (1) 무의미하고 (2) "모델이 기준선조차 못 이김"이라는
            #   경고 신호를 가린다 → 진짜 모델 중에서만 best 를 고른다.
            _cat_key = "tabular" if state.category.startswith("tabular") else state.category
            _extras = (getattr(state, "category_extras", None) or {}).get(_cat_key, {})
            _baseline_names = {str(n) for n in (_extras.get("baseline_model_names") or [])}
            scored: list[tuple[float, dict[str, Any]]] = []
            for m in state.trained_models:
                if m.get("model_name") in _baseline_names:
                    continue  # baseline 은 best 후보에서 제외 (비교용으로만 trained 에 존재)
                v = (m.get("metrics") or {}).get(metric_key)
                if v is None:
                    continue
                scored.append((float(v), m))
            if not scored:
                return state.with_update(
                    error=f"no non-baseline model scored {metric_key}",
                    next_agent="error_recovery",
                )
            scored.sort(key=lambda x: x[0], reverse=(direction == "max"))
            best = dict(scored[0][1])
            best["is_best"] = True
            best["objective_metric"] = metric_key
            best["objective_value"] = scored[0][0]
            _best_val = scored[0][0]

            # 기준선(Dummy) 판정 — 자동 재시도 없이 G5(gate_best_model)로 간다.
            #   진짜 best 가 Dummy 조차 못 이기면 baseline_not_beaten=True 로 표시하고, 프론트가 G5 에서
            #   "계속 진행(더미 제외 상위 2개 중 선택) / 처음으로" 팝업을 띄운다.
            # 사용자 지시: 판정 기준은 '가장 센 베이스라인(LR/Ridge)'이 아니라 Dummy(naive 바닥).
            #   LR/Ridge 대비 격차·통계적 유의성은 evaluator/insight 가 별도 '참고'로 보고한다.
            # 판정은 첫 통과(re_loop_count == 0)에서만 한다 — 팝업은 그때만 뜰 수 있다.
            #   5단계 리루프 중에는 G5 가 이전 선택으로 바로 통과하므로, 여기서 플래그를 세우면
            #   사용자가 보지 못한 판정이 화면 데이터에 남는다. 한 번 미달로 판정되면 다시 판정하지 않는다.
            _bl_vals = [
                float((m.get("metrics") or {}).get(metric_key))
                for m in state.trained_models
                if str(m.get("model_name", "")).lower().startswith("dummy")
                and (m.get("metrics") or {}).get(metric_key) is not None
            ]
            if _bl_vals and not state.baseline_not_beaten and state.re_loop_count == 0:
                _bl_best = max(_bl_vals) if direction == "max" else min(_bl_vals)
                _beat = (_best_val > _bl_best) if direction == "max" else (_best_val < _bl_best)
                return state.with_update(
                    best_model=best,
                    baseline_not_beaten=not _beat,
                    next_agent="gate_best_model",
                )
            return state.with_update(best_model=best, next_agent="gate_best_model")
