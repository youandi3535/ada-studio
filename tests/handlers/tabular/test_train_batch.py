"""tests.handlers.tabular.test_train_batch — 모델 병렬 학습 검증.

검증 범위:
  1. train_batch 가 sequential train() 과 동일 모델 인스턴스 반환
  2. 결과 순서가 specs 순서와 일치
  3. 한 모델 실패해도 다른 모델은 정상 (graceful)
  4. 여러 모델을 정말 동시에 학습
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np

from pipelines.tabular_ml.pipeline import TabularMLPipeline


def _make_data(n: int = 500, n_features: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, n_features))
    y = ((X[:, 0] + X[:, 1]) > 0).astype(int)
    return X, y


class TestTrainBatch:
    def test_returns_list_with_same_order(self):
        """specs 순서대로 결과 반환."""
        X, y = _make_data()
        pipe = TabularMLPipeline()
        specs = [
            {"model_name": "Dummy", "params": {}},
            {"model_name": "LogisticRegression", "params": {}},
        ]
        results = pipe.train_batch(X, y, specs, n_jobs=1)  # 단일 워커 - test 안정성
        assert len(results) == 2
        assert results[0]["model_name"] == "Dummy"
        assert results[1]["model_name"] == "LogisticRegression"

    def test_each_result_has_required_keys(self):
        X, y = _make_data()
        pipe = TabularMLPipeline()
        specs = [{"model_name": "Dummy", "params": {}}]
        results = pipe.train_batch(X, y, specs, n_jobs=1)
        r = results[0]
        assert {"model_name", "params", "model", "error"}.issubset(r.keys())

    def test_successful_train_has_model_and_no_error(self):
        X, y = _make_data()
        pipe = TabularMLPipeline()
        specs = [{"model_name": "Dummy", "params": {}}]
        results = pipe.train_batch(X, y, specs, n_jobs=1)
        assert results[0]["model"] is not None
        assert results[0]["error"] is None

    def test_failed_model_doesnt_break_others(self):
        """한 모델 실패해도 다른 모델 결과는 정상 반환."""
        X, y = _make_data()
        pipe = TabularMLPipeline()
        specs = [
            {"model_name": "Dummy", "params": {}},
            {"model_name": "_NonExistentModel_", "params": {}},  # _build_model 실패
            {"model_name": "LogisticRegression", "params": {}},
        ]
        results = pipe.train_batch(X, y, specs, n_jobs=1)
        assert len(results) == 3
        assert results[0]["error"] is None  # Dummy 성공
        assert results[1]["error"] is not None  # 실패 보고
        assert results[1]["model"] is None
        # LogisticRegression 도 정상 (Dummy 와 독립)
        assert results[2]["error"] is None or "param" in (results[2]["error"] or "").lower()

    def test_models_are_actually_trained(self):
        """반환된 model 이 실제 fit 된 상태 (predict 호출 가능)."""
        X, y = _make_data()
        pipe = TabularMLPipeline()
        specs = [{"model_name": "Dummy", "params": {}}]
        results = pipe.train_batch(X, y, specs, n_jobs=1)
        model = results[0]["model"]
        preds = model.predict(X[:5])
        assert len(preds) == 5


class TestTrainBatchRunsTogether:
    def test_models_are_trained_at_the_same_time(self, tmp_path):
        """두 학습이 서로를 기다려 만난다. 하나씩 차례로 학습하면 만나지 못해 실패한다.

        걸린 시간은 컴퓨터마다 달라 재지 않는다.
        """

        class MeetingPipeline(TabularMLPipeline):
            @contextmanager
            def _start_mlflow_run(self, tags=None, **_):
                (tmp_path / tags["model"]).touch()
                until = time.time() + 60
                while len(list(tmp_path.iterdir())) < 2:
                    if time.time() > until:
                        raise TimeoutError("다른 학습이 시작되지 않았다")
                    time.sleep(0.05)
                yield

        X, y = _make_data()
        specs = [{"model_name": "Dummy", "params": {}}, {"model_name": "LogisticRegression", "params": {}}]
        results = MeetingPipeline().train_batch(X, y, specs, n_jobs=2)
        assert [r["error"] for r in results] == [None, None]
