"""임베딩 모델이 없을 때 0 벡터를 저장·검색하지 않는지 확인한다."""

from __future__ import annotations

import asyncio

import numpy as np

from ada.harness import rag


class _Session:
    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, *args, **kwargs):
        self.calls += 1
        return []


class _Embedder:
    def encode(self, text, convert_to_numpy=True):
        return np.ones(rag.KBRAG.EMBED_DIM)


def test_index_and_search_skip_without_embedder(monkeypatch):
    monkeypatch.setattr(rag, "_load_shared_embedder", lambda: None)
    session = _Session()
    kb = rag.KBRAG(session)
    asyncio.run(kb.index_lesson("kb-1", "요약"))
    asyncio.run(kb.index_intent("job-1", "의도"))
    asyncio.run(kb.index_dataset("up-1", "요약"))
    assert asyncio.run(kb.search_lessons("질문")) == []
    assert session.calls == 0


def test_index_writes_with_embedder(monkeypatch):
    monkeypatch.setattr(rag, "_load_shared_embedder", lambda: _Embedder())
    session = _Session()
    asyncio.run(rag.KBRAG(session).index_lesson("kb-1", "요약"))
    assert session.calls == 1
