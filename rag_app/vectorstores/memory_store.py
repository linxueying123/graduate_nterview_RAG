"""In-process vector store used by tests and lightweight demos."""

import threading
import math

from rag_app.models import Chunk, SearchResult
from rag_app.vectorstores.base import VectorStore


class MemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._items: dict[str, tuple[Chunk, list[float]]] = {}
        self._lock = threading.RLock()

    def add_documents(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError('chunks and embeddings must have equal lengths')
        with self._lock:
            for chunk, embedding in zip(chunks, embeddings):
                self._items[chunk.chunk_id] = (chunk, [float(value) for value in embedding])

    def search(self, query_embedding: list[float], top_k: int,
               doc_id: str | None = None) -> list[SearchResult]:
        query = [float(value) for value in query_embedding]
        candidates: list[tuple[float, Chunk]] = []
        with self._lock:
            for chunk, vector in self._items.values():
                if doc_id and chunk.doc_id != doc_id:
                    continue
                denominator = math.sqrt(sum(value * value for value in query)) * math.sqrt(
                    sum(value * value for value in vector))
                dot_product = sum(left * right for left, right in zip(query, vector))
                candidates.append((dot_product / (denominator or 1.0), chunk))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [SearchResult(chunk=chunk, dense_score=score, retrieval_score=score)
                for score, chunk in candidates[:top_k]]

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self._items = {key: value for key, value in self._items.items()
                           if value[0].doc_id != doc_id}

    def list_chunks(self) -> list[Chunk]:
        with self._lock:
            return [value[0] for value in self._items.values()]
