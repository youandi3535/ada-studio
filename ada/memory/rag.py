"""ada.memory.rag — pgvector 기반 RAG (Stack 3).

dataset_embeddings / intent_embeddings / lesson_embeddings 3 컬렉션.
임베딩 모델: SentenceTransformer (KB 인용 R-501).
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ada.core.logger import get_logger
from ada.db.models import (
    SelfLearningKB,
)

log = get_logger("rag")


# ---------------------------------------------------------------------------
# 임베더 싱글톤 — 프로세스당 1회 로드·전역 재사용.
# ---------------------------------------------------------------------------
# 기존엔 KBRAG 인스턴스마다 _embedder 를 따로 들어, 오류처리·KB검색이 KBRAG 를 매번 새로 만들 때마다
# 1GB SentenceTransformer 를 재적재했다. 파이썬/torch 가 그 메모리를 OS 로 잘 반환하지 않아 RSS 가
# 고수위로 래칫(ratchet)·단편화 → guardian 워커가 컨테이너 한도까지 차오르던 근본 원인.
# 모듈 전역에 1회만 로드해 모든 KBRAG(및 api/worker 전 프로세스)가 공유하면 작업셋이 평평해진다.
# api 컨테이너는 멀티스레드라 동시 첫 로드 경합을 Lock 으로 막는다(double-checked locking).
# 모델은 scripts/fetch_models.sh 로 models_cache 볼륨(HF_HOME)에 미리 받아 둔다(컨테이너는 오프라인).
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

_EMBEDDER_SINGLETON: Any = None
_EMBEDDER_FAILED = False
_EMBEDDER_LOCK = threading.Lock()


def _load_shared_embedder() -> Any:
    """프로세스 전역 SentenceTransformer 싱글톤 — 1회 로드 후 재사용.

    로드 실패 시 ``_EMBEDDER_FAILED`` 로 표시해 재시도 폭주를 막고 호출측의 0 벡터 폴백을 유도한다.
    """
    global _EMBEDDER_SINGLETON, _EMBEDDER_FAILED  # noqa: PLW0603 — 프로세스 공용 싱글턴
    if _EMBEDDER_SINGLETON is not None:
        return _EMBEDDER_SINGLETON
    if _EMBEDDER_FAILED:
        return None
    with _EMBEDDER_LOCK:
        # double-check — Lock 대기 중 다른 스레드가 이미 로드/실패 처리했을 수 있음
        if _EMBEDDER_SINGLETON is not None:
            return _EMBEDDER_SINGLETON
        if _EMBEDDER_FAILED:
            return None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            _EMBEDDER_SINGLETON = SentenceTransformer(EMBED_MODEL)
        except Exception as e:
            # 임베더 미설치/로드 실패 → 0 벡터 폴백. silent 가 아니라 명시적으로 경고한다
            # (KB 벡터검색이 무력화되어 R-501 인용 품질이 보장되지 않는 상태 신호).
            _EMBEDDER_FAILED = True
            log.warning(
                "rag_embedder_unavailable",
                error=str(e),
                impact="KB 색인·검색을 건너뜀 — scripts/fetch_models.sh 로 모델을 받아 두세요",
            )
            return None
    return _EMBEDDER_SINGLETON


_INSERT_LESSON_SQL = """
    INSERT INTO lesson_embeddings (kb_id, target, embedding)
    VALUES (:key, :target, CAST(:emb AS vector))
    ON CONFLICT (kb_id) DO UPDATE
        SET target    = EXCLUDED.target,
            embedding = EXCLUDED.embedding
"""
_INSERT_INTENT_SQL = """
    INSERT INTO intent_embeddings (job_id, target, embedding)
    VALUES (:key, :target, CAST(:emb AS vector))
"""
_INSERT_DATASET_SQL = """
    INSERT INTO dataset_embeddings (upload_id, target, embedding)
    VALUES (:key, :target, CAST(:emb AS vector))
"""


class KBRAG:
    """pgvector 코사인 유사도 검색 + 인용 강제."""

    EMBED_DIM = 768

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self._embedder: Any | None = None

    # ------------------------------------------------------------------
    def _get_embedder(self) -> Any:
        # 인스턴스별 재적재 폐지. 프로세스 전역 싱글톤을 참조만 한다(매 KBRAG 1GB 재로드 방지).
        if self._embedder is None:
            self._embedder = _load_shared_embedder()
        return self._embedder

    def embedding_available(self) -> bool:
        """임베딩 모델을 쓸 수 있는지. 없으면 색인·검색을 건너뛴다(0 벡터를 저장·비교하지 않는다)."""
        return self._get_embedder() is not None

    def embed(self, text_in: str) -> list[float]:
        emb_model = self._get_embedder()
        if emb_model is None:
            # 임베더 없으면 0 벡터. 색인·검색 함수는 embedding_available() 로 먼저 걸러
            # 0 벡터가 DB 의 기존 벡터를 덮어쓰거나 유사도 계산(NaN)에 쓰이지 않게 한다.
            return [0.0] * self.EMBED_DIM
        vec = emb_model.encode(text_in, convert_to_numpy=True)
        if vec.shape[0] != self.EMBED_DIM:
            # 차원 맞추기 (paraphrase-mpnet은 768)
            vec = np.resize(vec, self.EMBED_DIM)
        return vec.astype(float).tolist()

    def _skip_without_embedder(self, action: str) -> bool:
        if self.embedding_available():
            return False
        log.warning("rag_skipped_no_embedder", action=action)
        return True

    # ------------------------------------------------------------------
    async def search_lessons(self, query: str, top_k: int = 5, *, cite: bool = True) -> list[dict[str, Any]]:
        """failure_lesson 검색."""
        if self._skip_without_embedder("search_lessons"):
            return []
        emb = self.embed(query)
        sql = text(
            """
            SELECT le.kb_id, kb.payload, kb.confidence, kb.success_count,
                   1 - (le.embedding <=> CAST(:emb AS vector)) AS similarity
            FROM lesson_embeddings le
            JOIN self_learning_kb kb ON kb.id = le.kb_id
            WHERE kb.kb_type = 'failure_lesson'
              AND COALESCE((kb.payload ->> 'retracted')::boolean, false) = false
            ORDER BY le.embedding <=> CAST(:emb AS vector)
            LIMIT :k
            """
        )
        try:
            rows = await self.session.execute(sql, {"emb": str(emb), "k": top_k})
            results = [dict(r._mapping) for r in rows]
        except Exception as e:
            log.warning("rag_search_failed", error=str(e))
            return []
        # 관련 매칭(유사도>=0.7)을 KB 인용으로 카운트 (RAG 공통 단일 집계점)
        if cite and results:
            try:
                from ada.observability.metrics import record_kb_citation

                for _r in results:
                    if float(_r.get("similarity") or 0.0) >= 0.7:
                        record_kb_citation(source="lessons_kb")
            except Exception:
                pass
        return results

    # ------------------------------------------------------------------
    async def fetch_warm_start_map(self, category: str) -> dict[str, dict[str, Any]]:
        """hpo_warm_start KB → {model_name: best_params}. 인용은 실제 적용 시 호출측에서."""
        try:
            rows = await self.session.scalars(
                select(SelfLearningKB)
                .where(
                    SelfLearningKB.kb_type == "hpo_warm_start",
                    SelfLearningKB.category == category,
                    SelfLearningKB.confidence >= 0.20,
                )
                .order_by(SelfLearningKB.success_count.desc())
            )
        except Exception as e:  # noqa: BLE001
            log.warning("warm_start_fetch_failed", error=str(e))
            return {}
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            pl = r.payload if isinstance(r.payload, dict) else {}
            if pl.get("retracted"):
                continue
            model = pl.get("model")
            params = pl.get("best_params")
            if model and isinstance(params, dict) and params and model not in out:
                out[model] = params  # 동일 모델은 success_count 최상위 1건
        return out

    async def fetch_eda_template(self, category: str, *, cite: bool = True) -> dict[str, Any] | None:
        """eda_template KB(카테고리) 최상위 1건 payload. cite=True 면 인용 카운트."""
        try:
            row = await self.session.scalar(
                select(SelfLearningKB)
                .where(
                    SelfLearningKB.kb_type == "eda_template",
                    SelfLearningKB.category == category,
                    SelfLearningKB.confidence >= 0.20,
                )
                .order_by(SelfLearningKB.success_count.desc())
                .limit(1)
            )
        except Exception as e:  # noqa: BLE001
            log.warning("eda_template_fetch_failed", error=str(e))
            return None
        if row is None or not isinstance(row.payload, dict) or row.payload.get("retracted"):
            return None
        if cite:
            try:
                from ada.observability.metrics import record_kb_citation

                record_kb_citation(source="eda_template_kb")
            except Exception:
                pass
        return row.payload

    async def fetch_success_patterns(self, category: str, top_k: int = 3, *, cite: bool = True) -> list[dict[str, Any]]:
        """success_pattern KB(카테고리) 상위 N건 payload. cite=True 면 사용분만큼 인용."""
        try:
            rows = await self.session.scalars(
                select(SelfLearningKB)
                .where(
                    SelfLearningKB.kb_type == "success_pattern",
                    SelfLearningKB.category == category,
                    SelfLearningKB.confidence >= 0.20,
                )
                .order_by(SelfLearningKB.success_count.desc())
                .limit(top_k)
            )
        except Exception as e:  # noqa: BLE001
            log.warning("success_pattern_fetch_failed", error=str(e))
            return []
        out = [r.payload for r in rows if isinstance(r.payload, dict) and not r.payload.get("retracted")]
        if cite and out:
            try:
                from ada.observability.metrics import record_kb_citation

                for _ in out:
                    record_kb_citation(source="success_pattern_kb")
            except Exception:
                pass
        return out

    async def index_lesson(self, kb_id: Any, summary: str) -> None:
        """교훈 요약을 lesson_embeddings 에 색인. 같은 kb_id 를 다시 색인하면 덮어쓴다."""
        await self._insert_embedding("index_lesson", _INSERT_LESSON_SQL, kb_id, summary)

    async def index_intent(self, job_id: Any, intent_text: str) -> None:
        """분석 의도를 intent_embeddings 에 색인."""
        await self._insert_embedding("index_intent", _INSERT_INTENT_SQL, job_id, intent_text)

    async def index_dataset(self, upload_id: Any, summary: str) -> None:
        """데이터셋 요약을 dataset_embeddings 에 색인."""
        await self._insert_embedding("index_dataset", _INSERT_DATASET_SQL, upload_id, summary)

    # ------------------------------------------------------------------
    # 과거 진단 사례 — 1단계 에이전트가 쓰는 기억
    # ------------------------------------------------------------------
    async def remember_dataset(self, file_id: str, summary: str) -> None:
        """진단이 끝난 자료의 요약을 남긴다. 임베딩은 작업이 끝난 뒤 ``embed_pending_datasets`` 가 채운다.

        진단 중에 임베딩 모델(약 1GB)을 올리면 사람이 다음 화면을 기다리게 되므로 나눈다.
        """
        params = {"file_id": str(file_id), "target": summary[:1000]}
        await self.session.execute(
            text("DELETE FROM dataset_embeddings WHERE upload_id = (SELECT id FROM uploads WHERE file_id = :file_id)"),
            {"file_id": params["file_id"]},
        )
        await self.session.execute(
            text(
                "INSERT INTO dataset_embeddings (id, upload_id, target, created_by, created_at) "
                "SELECT gen_random_uuid(), id, :target, user_id, now() FROM uploads WHERE file_id = :file_id"
            ),
            params,
        )

    async def embed_pending_datasets(self, limit: int = 20) -> int:
        """임베딩이 비어 있는 사례를 채운다. 채운 개수를 돌려준다."""
        rows = (
            await self.session.execute(
                text("SELECT id, target FROM dataset_embeddings WHERE embedding IS NULL LIMIT :n"), {"n": limit}
            )
        ).all()
        if not rows or self._skip_without_embedder("embed_pending_datasets"):
            return 0
        for row in rows:
            await self.session.execute(
                text("UPDATE dataset_embeddings SET embedding = CAST(:emb AS vector) WHERE id = :id"),
                {"emb": str(self.embed(row.target or "")), "id": row.id},
            )
        return len(rows)

    async def search_datasets(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """비슷한 과거 진단 사례. 기억이 비어 있으면 임베딩 모델을 올리지 않고 바로 끝낸다."""
        try:
            known = await self.session.scalar(
                text("SELECT count(*) FROM dataset_embeddings WHERE embedding IS NOT NULL")
            )
            if not known or self._skip_without_embedder("search_datasets"):
                return []
            # 색인이 자료가 쌓이기 전에 만들어져 기본 설정으로는 가까운 사례를 놓칠 수 있다 — 전부 훑는다
            await self.session.execute(text("SET LOCAL ivfflat.probes = 100"))
            rows = await self.session.execute(
                text(
                    "SELECT id, target, 1 - (embedding <=> CAST(:emb AS vector)) AS similarity "
                    "FROM dataset_embeddings WHERE embedding IS NOT NULL "
                    "ORDER BY embedding <=> CAST(:emb AS vector) LIMIT :k"
                ),
                {"emb": str(self.embed(query)), "k": top_k},
            )
            found = [
                {"id": f"case-{str(r.id)[:8]}", "case": r.target, "similarity": round(float(r.similarity), 2)}
                for r in rows
                if float(r.similarity) >= 0.5
            ]
        except Exception as e:  # noqa: BLE001
            log.warning("rag_dataset_search_failed", error=str(e))
            return []
        if found:
            from ada.observability.metrics import record_kb_citation

            for _ in found:
                record_kb_citation(source="dataset_cases")
        return found

    async def _insert_embedding(self, action: str, sql: str, key: Any, target_text: str) -> None:
        """target_text 를 임베딩해 sql(:key, :target, :emb)로 한 행 넣는다. 임베더가 없으면 건너뛴다."""
        if self._skip_without_embedder(action):
            return
        emb = self.embed(target_text)
        await self.session.execute(text(sql), {"key": str(key), "target": target_text[:1000], "emb": str(emb)})
