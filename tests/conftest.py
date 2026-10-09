from __future__ import annotations

from pathlib import Path

import pytest

from rag_app.chunking import ParagraphChunker
from rag_app.core.config import Settings
from rag_app.llm.query_rewrite import QueryRewriter
from rag_app.parsers import DocumentParser
from rag_app.retrieval.bm25 import BM25Retriever
from rag_app.retrieval.dense import DenseRetriever
from rag_app.retrieval.hybrid import HybridRetriever
from rag_app.services.container import ApplicationServices
from rag_app.services.document_service import DocumentService
from rag_app.services.rag_service import RAGService
from rag_app.vectorstores.memory_store import MemoryVectorStore


class FakeEmbedding:
    model_name = 'fake-embedding'
    loaded = True
    available = True

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            float(lowered.count('rag') + lowered.count('检索')),
            float(lowered.count('bm25') + lowered.count('关键词')),
            float(lowered.count('cross') + lowered.count('重排')),
            1.0,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    configured = True
    loaded = True
    model = 'fake-llm'

    def complete(self, messages, temperature=0.1):
        return '基于检索证据的测试回答 [1]'

    def stream(self, messages, temperature=0.1):
        yield '测试'
        yield '回答 [1]'


class FakeReranker:
    enabled = False
    available = False

    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        upload_dir=tmp_path / 'uploads',
        vector_store='memory',
        chunk_size=80,
        chunk_overlap=10,
        dense_top_k=10,
        bm25_top_k=10,
        hybrid_top_k=10,
        rerank_top_n=10,
        final_top_k=3,
        enable_reranker=False,
        enable_query_rewrite=False,
        async_indexing=False,
    )


@pytest.fixture()
def services(settings: Settings) -> ApplicationServices:
    embedding = FakeEmbedding()
    store = MemoryVectorStore()
    sparse = BM25Retriever()
    dense = DenseRetriever(embedding, store)
    hybrid = HybridRetriever(dense, sparse, 10, 10, 10, 60)
    llm = FakeLLM()
    documents = DocumentService(
        DocumentParser(), ParagraphChunker(settings.chunk_size, settings.chunk_overlap),
        embedding, store, sparse, async_indexing=False,
    )
    rag = RAGService(settings, hybrid, FakeReranker(), llm,
                     QueryRewriter(llm, enabled=False))
    return ApplicationServices(documents=documents, rag=rag)
