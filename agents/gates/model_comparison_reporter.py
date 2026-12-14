"""agents.gates.model_comparison_reporter — G5 Top-2 학습 결과 비교 + 커스텀 옵션."""

from __future__ import annotations

from typing import Any

from ada.core.state import PipelineState
from agents.gates._base_gate import BaseGate

_CUSTOM_OPTION: dict[str, Any] = {
    "id": 3,
    "title": "직접 입력",
    "rationale": "원하는 모델명이나 선택 기준을 직접 입력하세요.",
    "metrics": {},
    "score": None,
    "is_custom": True,
}

_RATIONALE_LINES = [
    ("교차 검증 지표 기준 1순위 성능.", "최종 추천 모델로 자동 선정."),
    ("안정성·일반화 균형 기준 2순위.", "과적합 위험 낮은 대안 제공."),
]


class ModelComparisonReporterAgent(BaseGate):
    """G5 — 학습된 모델 Top-2 비교 + 커스텀 옵션. LLM 호출 없음."""

    gate_code = "G5"
    uses_llm = False

    async def _propose(self, state: PipelineState) -> list[dict[str, Any]]:
        objective_metric = {
            "tabular_ml": "val_f1",
        }.get(state.category, "val_f1")
        direction = "min" if objective_metric == "val_rmse" else "max"

        # baseline(Dummy/LR 등)은 G5 추천 카드에서 제외. baseline 은 비교용이지
        #   사용자가 채택할 최종 모델이 아니다(특히 baseline 미달 케이스에서 Dummy 가 1·2위로 떠
        #   "더미 제외 상위 2개" 요구를 어기는 것 방지). metrics_aggregator 와 동일 키 사용.
        _cat_key = "tabular" if state.category.startswith("tabular") else state.category
        _extras = (getattr(state, "category_extras", None) or {}).get(_cat_key, {})
        _baseline_names = {str(n) for n in (_extras.get("baseline_model_names") or [])}
        models = [m for m in (state.trained_models or []) if m.get("model_name") not in _baseline_names]

        def _key(m: dict[str, Any]) -> float:
            v = (m.get("metrics") or {}).get(objective_metric)
            try:
                return float(v) if v is not None else (1e18 if direction == "min" else -1e18)
            except Exception:
                return -1e18

        models.sort(key=_key, reverse=(direction == "max"))
        proposals: list[dict[str, Any]] = []
        for i, m in enumerate(models[:2], start=1):
            obj_val = _key(m)
            val_str = f"{obj_val:.4f}" if isinstance(obj_val, float) and abs(obj_val) < 1e17 else "—"
            proposals.append(
                {
                    "id": i,
                    "title": m.get("model_name", "?"),
                    "metrics": m.get("metrics") or {},
                    "minio_path": m.get("minio_path"),
                    "mlflow_run_id": m.get("mlflow_run_id"),
                    "model_sha256": m.get("model_sha256"),
                    "objective_value": obj_val,
                    "rationale": (
                        f"• 방식: {m.get('model_name', '?')} ({objective_metric}: {val_str})\n"
                        f"• 이유: {_RATIONALE_LINES[i - 1][0]}\n"
                        f"• 결과: {_RATIONALE_LINES[i - 1][1]}"
                    ),
                    "score": 1.0 - 0.15 * (i - 1),
                    "requires_finetune": False,
                }
            )
        if not proposals:
            proposals = [{"id": 1, "title": "학습된 모델 없음", "rationale": "학습 결과가 없습니다.", "score": 0.0}]
        return proposals + [_CUSTOM_OPTION]

    def _apply_choice(
        self,
        state: PipelineState,
        user_choice: Any,
        proposals: list[dict[str, Any]],
    ) -> PipelineState:
        uc = user_choice if isinstance(user_choice, dict) else {}
        custom = uc.get("custom_intent")

        # 커스텀 텍스트: 입력된 모델명이 trained_models 에 있으면 best_model 로 교체
        if isinstance(custom, str) and custom.strip():
            keyword = custom.strip().lower()
            matched = next(
                (m for m in (state.trained_models or []) if keyword in (m.get("model_name") or "").lower()),
                None,
            )
            if matched:
                self.logger.info("g4_custom_model_matched", model=matched.get("model_name"))
                return state.with_update(best_model=matched)
            self.logger.info("g4_custom_no_match", intent=custom.strip()[:80])
            return state

        # 순위 선택: 선택된 proposal → best_model 업데이트
        rank = uc.get("adopted_rank")
        if rank and rank != 0:
            chosen = next((p for p in proposals if p.get("id") == rank), None)
            if chosen and chosen.get("title") and not chosen.get("is_custom"):
                if state.re_loop_count > 0:
                    return self._reapply_after_reloop(state, chosen["title"])
                best = {
                    "model_name": chosen["title"],
                    "metrics": chosen.get("metrics") or {},
                    "minio_path": chosen.get("minio_path"),
                    "mlflow_run_id": chosen.get("mlflow_run_id"),
                    "model_sha256": chosen.get("model_sha256"),
                    "objective_value": chosen.get("objective_value"),
                }
                return state.with_update(best_model=best)

        return state

    def _reapply_after_reloop(self, state: PipelineState, model_name: str) -> PipelineState:
        """5단계 재시도 뒤 G5 재진입: 사용자가 고른 모델을 이번 회차 학습 결과에서 다시 찾는다.

        proposals 는 1차 G5 때 저장된 값(옛 metrics·minio_path)이라 그대로 쓰면 재학습 결과가
        버려지고 eval 이 같은 수치로 같은 판정을 반복한다. 그래서 adopted_rank 를 "1차 순위"가 아니라
        "사용자가 고른 모델"로 보고, 같은 model_name 을 현재 trained_models 에서 고른다.
        같은 이름이 없으면 metrics_aggregator 가 이번 회차에 고른 best_model 을 그대로 둔다.
        참고: 재시도 회차의 결과는 기준선(Dummy) 재판정을 받지 않는다(metrics_aggregator 는 첫 통과만 판정).
        """
        current = state.best_model or {}
        if current.get("model_name") == model_name:
            return state
        found = next((m for m in (state.trained_models or []) if m.get("model_name") == model_name), None)
        if found is None:
            self.logger.info("g5_reloop_choice_missing", model=model_name, kept=current.get("model_name"))
            return state
        metric_key = current.get("objective_metric")
        best = dict(found)
        best["is_best"] = True
        if metric_key:
            best["objective_metric"] = metric_key
            best["objective_value"] = (found.get("metrics") or {}).get(metric_key)
        self.logger.info("g5_reloop_choice_reapplied", model=model_name)
        return state.with_update(best_model=best)
