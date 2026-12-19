"""agents.training_executor — TrainingExecutorAgent (Day08 + Day 6 best_params 연결).

PipelineFactory 로 tabular_ml 파이프라인을 만들고,
ModelSelectionAgent 가 선정한 후보 3종을 이 워커에서 모델별 스레드로 병렬 학습한다.

Day 6 계약: state.best_params[model] 가 있으면 그 값을 params 로 흘려준다.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import numpy as np

from ada.core.state import PipelineState
from agents._progress import safe_publish_stage_partial as _safe_publish_stage_partial
from agents.base import BaseAgent, reloop_seed
from pipelines.factory import PipelineFactory


def _split_xy(df: Any, target: str | None) -> tuple[Any, Any]:
    """표를 모델 입력(X)과 정답(y)으로 나눈다.

    Args:
        df: 불러온 표(pandas DataFrame).
        target: 정답 열 이름.

    Returns:
        ``(X, y)``. ``X`` 는 숫자·bool 열만 남기고 결측을 0 으로 채운 DataFrame 이라 열 이름이 그대로 남는다
        (SHAP·리포트가 실제 열 이름을 보여 준다). ``y`` 는 정답 값의 numpy 배열.

    Raises:
        ValueError: ``target`` 이 비었거나 ``df`` 에 없는 열일 때. 0 으로 채운 가짜 정답으로 학습하지 않는다.
    """
    if not target or target not in df.columns:
        raise ValueError(f"정답 열(target_column)이 정해지지 않았거나 데이터에 없습니다: {target!r}")
    X = df.drop(columns=[target])
    y = df[target]
    return X.select_dtypes(include=[np.number, "bool"]).fillna(0), y.values


def _leakage_split_bounds(state: Any) -> tuple[int, int] | None:
    """leakage_safe_split 메타에서 (n_train, n_val) 경계. parquet 순서 [train|val|test].

    Fix 1(키 정합): 카테고리별로 경계 키 이름이 달랐다.
      - tabular(feature_engineer): train_row_count_for_reorder / val_row_count
      - 그 외(apply_split):        n_train / n_val
    두 키 네이밍을 모두 인정해 경계를 소비한다(tabular 키 1순위).
    메타 불완전이면 None → caller 가 fail-closed 위치분할 폴백."""
    cat = getattr(state, "category", "") or ""
    cat_key = "tabular" if cat.startswith("tabular") else cat
    meta = ((getattr(state, "category_extras", None) or {}).get(cat_key, {}) or {}).get("leakage_safe_split") or {}
    n_tr = meta.get("train_row_count_for_reorder")
    if n_tr is None:
        n_tr = meta.get("n_train")
    n_val = meta.get("val_row_count")
    if n_val is None:
        n_val = meta.get("n_val")
    if isinstance(n_tr, int) and isinstance(n_val, int) and n_tr > 0 and n_val > 0:
        return n_tr, n_val
    return None


def _has_leakage_split_marker(state: Any) -> bool:
    """leakage_safe_split 메타(=split-first 전처리로 train-fit 된 흔적)가 있는지.

    Fix 3(fail-closed) 판단용. 마커가 있으면 데이터는 이미
    [train|val(|test)] 순서로 train-fit 전처리된 것이라, 무작위 셔플 재분할은
    train 통계를 val 에 재유입(누수)시킨다 → 위치 기반 holdout 으로 안전 분할해야 한다.
    마커가 없으면(split 기반 전처리가 아니었던 레거시 경로) 기존 무작위 분할 유지(무회귀)."""
    cat = getattr(state, "category", "") or ""
    cat_key = "tabular" if cat.startswith("tabular") else cat
    meta = ((getattr(state, "category_extras", None) or {}).get(cat_key, {}) or {}).get("leakage_safe_split")
    return isinstance(meta, dict) and bool(meta)


class TrainingExecutorAgent(BaseAgent):

    async def __call__(self, state: PipelineState) -> PipelineState:
        async with self.log_agent_run(state):
            # 학습 시작 시각 기록 (TrainingMonitor 의 timeout 기준).
            # 매 retry 마다 새 시점으로 리셋돼 retry-after-timeout 무한루프 방지.
            # 데이터 로딩 시간도 학습 walltime 에 포함 (사용자 관점에서 "학습 단계" 전체).
            training_started = datetime.utcnow()

            try:
                from agents.handlers.common.shared import load_dataframe_from_state

                df = load_dataframe_from_state(state)
            except Exception as e:
                return state.with_update(error=f"학습 데이터 로딩 실패: {e}", next_agent="error_recovery")

            try:
                X, y = _split_xy(df, state.target_column)
            except ValueError as e:
                return state.with_update(error=f"학습 정답 열 확인 실패: {e}", next_agent="error_recovery")
            n_values = df[state.target_column].nunique(dropna=True)
            if n_values < 2:  # 값이 한 가지면 어떤 모델이든 점수가 1.0 으로 나와 결과가 무의미하다
                return state.with_update(
                    error=f"정답 열 '{state.target_column}' 의 값이 {n_values}가지뿐이라 학습할 수 없습니다.",
                    next_agent="error_recovery",
                )
            # 누수 차단: preprocessor 가 기록한 [train|val|test] 경계 재사용. test 는 슬라이스
            # 하지도 않아 학습·early-stop 에 안 샌다. 메타 없으면 기존 split 폴백.
            _bounds = _leakage_split_bounds(state)
            if _bounds is not None and (_bounds[0] + _bounds[1]) <= len(X):
                n_tr, n_val = _bounds
                X_tr, y_tr = X[:n_tr], y[:n_tr]
                X_val, y_val = X[n_tr : n_tr + n_val], y[n_tr : n_tr + n_val]
            elif _has_leakage_split_marker(state):
                # Fix 3(fail-closed): split 기반 전처리(train-fit) 흔적은 있는데
                #   경계 메타가 불완전한 경우. 무작위 셔플 분할은 train-fit 통계를 val 에 재유입시켜
                #   스케일 민감 모델만 부풀리는 누수를 만든다. parquet 행 순서가 [train|val(|test)]
                #   이므로 위치 기반 holdout(끝 20%)으로 안전 분할한다(전처리된 val 영역=transform-only).
                split = max(1, int(len(X) * 0.8))
                X_tr, X_val = X[:split], X[split:]
                y_tr, y_val = y[:split], y[split:]
            else:
                from sklearn.model_selection import train_test_split

                # 재시도 회차별 분할 시드. 고정 42 면 재시도해도 train/val 이
                #   동일해 metric 이 안 변한다 → 회차마다 다른 holdout 분할로 수치 변동(첫 실행 42).
                #   (누수-safe bounds·fail-closed 경로는 위에서 별도 처리 — 여기 미해당.
                #    이 경로는 split 기반 전처리가 아니었던 레거시 케이스 = 무회귀.)
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=reloop_seed(state),
                    stratify=y
                    if state.category == "tabular_ml" and len(set(y.tolist())) <= 20
                    else None,
                )

            # pipeline 은 모델별 학습 함수 안에서 개별 생성한다.
            #   PipelineFactory.create() 인스턴스는 mlflow_run_id 등 호출별 상태를 보유하므로
            #   병렬 학습에서 공유하면 run_id race 가 난다 → 모델당 1개 인스턴스로 격리.
            task = (
                "classification"
                if state.category == "tabular_ml" and len(set(y.tolist())) <= 20
                else "regression"
            )

            trained: list[dict[str, Any]] = []
            _g4_train_insights: list[str] = []
            n_models = len(state.model_candidates)
            loop = asyncio.get_event_loop()
            # 학습 시작 publish.
            _safe_publish_stage_partial(
                state.job_id,
                {
                    "g4_phase": "training_start",
                    "g4_status": f"모델 학습 시작 — {n_models}개 모델 후보 병렬",
                    "training_total_models": n_models,
                },
            )

            def _emit_trained(info: dict[str, Any]) -> None:
                """한 모델 학습이 끝나는 즉시 메트릭 인사이트 누적 publish.
                사용자가 "모아서 한 번에"가 아니라 완료되는 순서대로 실시간 확인."""
                mn = info.get("model_name", "?")
                metrics = info.get("metrics") or {}
                if metrics:
                    _m_pairs = []
                    for k in list(metrics.keys())[:4]:
                        v = metrics[k]
                        try:
                            _m_pairs.append(f"{k}={float(v):.3f}")
                        except (TypeError, ValueError):
                            _m_pairs.append(f"{k}={v}")
                    _g4_train_insights.append(f"학습 결과: {mn} → {', '.join(_m_pairs)}")
                else:
                    _g4_train_insights.append(f"학습 결과: {mn} (메트릭 미산출)")
                _safe_publish_stage_partial(
                    state.job_id,
                    {
                        "g4_phase": "training_progress",
                        "g4_status": f"학습 완료 ({len(trained)}/{n_models}) — {mn}",
                        "training_done_count": len(trained),
                        "g4_train_insights": list(_g4_train_insights),
                    },
                )

            def _train_light_sync(model_name: str, params: dict[str, Any]) -> dict[str, Any]:
                # 모델별 pipeline 인스턴스 — mlflow_run_id race 차단(병렬 안전).
                p = PipelineFactory.create(state.category)
                model = p.train(X_tr, y_tr, model_name=model_name, params=params)
                metrics = p.evaluate(model, X_val, y_val, task=task)
                info: dict[str, Any] = {
                    "model_name": model_name,
                    "metrics": metrics,
                    "mlflow_run_id": p.mlflow_run_id,
                    "params_used": params,
                    "executed_on": "pipeline_worker",
                }
                if state.category == "tabular_ml":
                    info.update(p.save_model(model, state.job_id, model_name))
                return info

            async def _train_one(model_name: str) -> None:
                # Day 6 계약: HyperparameterTuner 가 채운 best_params 우선 사용.
                params = (state.best_params or {}).get(model_name, {}) or {}
                # ── CPU 인라인 학습 — 모델별 스레드 병렬 ─────────────
                try:
                    info = await loop.run_in_executor(None, _train_light_sync, model_name, params)
                    trained.append(info)
                    _emit_trained(info)
                except Exception as e:  # noqa: BLE001
                    self.logger.warning("train_failed", model=model_name, error=str(e))

            # 모델별 학습 병렬. seed=42·random_state=42 고정이라 결과는 직렬과
            #   비트 동일(무손실). 완료 순서는 가변이라 trained 를 model_candidates 순서로
            #   재정렬 → metrics_aggregator 의 동점 선택까지 완전 결정론적 유지.
            await asyncio.gather(
                *(_train_one(m) for m in state.model_candidates),
                return_exceptions=True,
            )
            _order = {m: i for i, m in enumerate(state.model_candidates)}
            trained.sort(key=lambda inf: _order.get(inf.get("model_name"), 10_000))

            self.logger.info("training_done", trained=len(trained))

            # Claude 윤색은 백그라운드로(critical path 제거) → 메트릭 집계 즉시 전진.
            try:
                self._spawn_insight_polish(
                    list(_g4_train_insights),
                    backend="ollama",
                    context="G4 학습 결과",
                    job_id=state.job_id,
                    key="g4_train_insights",
                )
                _safe_publish_stage_partial(
                    state.job_id,
                    {
                        "g4_phase": "training_done",
                        "g4_status": f"학습 완료 — {len(trained)}개 모델 학습 완료, 메트릭 집계 단계로 이동",
                    },
                )
            except Exception as e:  # noqa: BLE001
                self.logger.warning("g4_train_insights_publish_failed", error=str(e))

            return state.with_update(
                trained_models=trained,
                training_started_at=training_started,
                next_agent="training_monitor",
            )
