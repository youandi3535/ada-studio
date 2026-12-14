"""agents.training_executor — TrainingExecutorAgent (Day08 + Day 6 best_params 연결).

PipelineFactory 로 tabular_ml 파이프라인을 만들고,
ModelSelectionAgent 가 선정한 후보 3종을 학습한다.

Day 6 계약: state.best_params[model] 가 있으면 그 값을 params 로 흘려준다.

heavy/light 분기 추가:
    HEAVY 모델은 별도 ``ada.training.run`` Celery 태스크로 위임 (현재 tabular_ml 에는 해당 모델 없음).
    Light 모델 (전통 ML) 은 인라인 학습.
    위임 타임아웃 시 CPU 인라인으로 자동 폴백.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import numpy as np

from ada.core.config import settings
from ada.core.state import PipelineState
from agents.base import BaseAgent, reloop_seed


# G4 모달 라이브 피드용 (모델별 학습 진행 상황 publish).
def _safe_publish_stage_partial(job_id: str | None, partial: dict) -> None:
    if not job_id or not isinstance(partial, dict) or not partial:
        return
    try:
        from orchestrator.runner import publish_stage_partial as _psp

        _psp(job_id, partial)
    except Exception:  # noqa: BLE001
        pass


from orchestrator.training_tasks import HEAVY_MODELS, is_heavy_model
from pipelines.factory import PipelineFactory


def _split_xy(df: Any, target: str | None, state: Any = None) -> tuple[Any, Any]:
    # 등급 2 #8  — target=None 시 profiler target_candidates top1 자동 채택
    # 본인 정책: 최소 침습 + 회귀 0. 기존 분기 보존, 새 분기 1 개 추가.
    if not (target and target in df.columns) and state is not None:
        try:
            profile = getattr(state, "data_profile", None) or {}
            cands = profile.get("target_candidates") if isinstance(profile, dict) else None
            if isinstance(cands, list) and cands:
                cand_top = cands[0]
                if isinstance(cand_top, dict):
                    auto_col = cand_top.get("column")
                    if auto_col and auto_col in df.columns:
                        target = str(auto_col)  # 자동 승격
        except (TypeError, AttributeError):
            pass
    if target and target in df.columns:
        X = df.drop(columns=[target])
        y = df[target]
        # .values(numpy) 제거 → DataFrame 유지로 컬럼명 보존. 기존엔 여기서 이름이
        #   소실돼 모델이 nameless 학습(feature_names_in_ 미설정)되고 X_val 도 numpy → SHAP/진단이
        #   'feature_9' 폴백을 써 사용자가 실제 컬럼명을 못 봤다. DataFrame 으로 두면 학습 시
        #   feature_names_in_ 설정 + X_val.columns 로 SHAP·인사이트·리포트·프론트 전부 실제/파생
        #   이름(예: Sex_male, Age) 표시. 하류 슬라이싱은 X[:n]/X[n:] 위치 행슬라이스라 DataFrame 에서도
        #   동일 동작(컬럼 위치 인덱싱 X[:,j] 없음) → 회귀 없음.
        return X.select_dtypes(include=[np.number, "bool"]).fillna(0), y.values
    return df.select_dtypes(include=[np.number]).fillna(0), np.zeros(len(df))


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
    uses_llm = False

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

            target_col = state.target_column
            X, y = _split_xy(df, target_col, state)  # 등급 2 #8 — state 유지(자동승격 이중 안전망)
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
            heavy_used: list[str] = []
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
                if is_heavy_model(model_name):
                    # ── worker-training 위임 (heavy 모델) ────────────
                    #   여러 heavy 모델이 gather 로 동시에 apply_async 발사 → GPU 워커 병렬 처리.
                    info = await self._train_remote(state=state, model_name=model_name, params=params)
                    if info is not None:
                        heavy_used.append(model_name)
                        trained.append(info)  # asyncio 단일 스레드 — append 는 원자적
                        _emit_trained(info)
                        return
                    self.logger.warning("heavy_model_remote_failed_fallback_cpu", model=model_name)

                # ── CPU 인라인 학습 (light + heavy 폴백) — 모델별 스레드 병렬 ─────────────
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

            self.logger.info(
                "training_done",
                trained=len(trained),
                heavy_dispatched=heavy_used,
                heavy_known=sorted(HEAVY_MODELS),
            )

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

    # ------------------------------------------------------------------
    async def _train_remote(
        self,
        *,
        state: PipelineState,
        model_name: str,
        params: dict[str, Any],
    ) -> dict[str, Any] | None:
        """heavy 모델을 ``ada.training.run`` 태스크로 위임 후 sync wait.

        반환:
            성공 시 train_model_task 의 dict 결과 (단, "error" 키 있으면 None 반환).
            타임아웃·통신 실패·기타 예외 시 None 반환 → caller 가 CPU 인라인 폴백.
        """
        from orchestrator.training_tasks import train_model_task

        timeout = settings.training_task_timeout_sec
        try:
            async_result = train_model_task.apply_async(
                args=[
                    state.job_id,
                    state.file_id,
                    state.category,
                    state.target_column,
                    model_name,
                    params,
                ],
                queue="training",
            )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("remote_dispatch_failed", model=model_name, error=str(e))
            return None

        try:
            # AsyncResult.get 은 동기 블로킹 → asyncio.to_thread 로 이벤트 루프 해방.
            info = await asyncio.to_thread(async_result.get, timeout=timeout)
        except Exception:  # noqa: BLE001  (celery                self.logger.warning("remote_train_timeout", model=model_name, timeout=timeout, error=str(e))
            # 큐에 남은 태스크 revoke (워커가 늦게 받더라도 결과는 폐기)
            try:
                async_result.revoke(terminate=False)
            except Exception:  # noqa: BLE001
                pass
            return None

        if not isinstance(info, dict):
            self.logger.warning("remote_train_bad_payload", model=model_name, payload_type=type(info).__name__)
            return None
        if info.get("error"):
            self.logger.warning(
                "remote_train_returned_error",
                model=model_name,
                error=info["error"],
            )
            return None
        return info
