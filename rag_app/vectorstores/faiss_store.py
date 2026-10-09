"""Persistent FAISS implementation with JSON metadata sidecar."""

import json
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag_app.models import Chunk, SearchResult
from rag_app.vectorstores.base import VectorStore


class FAISSVectorStore(VectorStore):
    def __init__(self, persist_dir: Path) -> None:
        import faiss

        self._faiss = faiss
        self._dir = persist_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / 'index.faiss'
        self._metadata_path = self._dir / 'chunks.json'
        self._vectors_path = self._dir / 'vectors.npy'
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._vectors = np.empty((0, 0), dtype='float32')
        self._index = None
        self._load()

    def _load(self) -> None:
        if self._metadata_path.exists() and self._vectors_path.exists():
            rows = json.loads(self._metadata_path.read_text(encoding='utf-8'))
            self._chunks = [Chunk(**row) for row in rows]
            self._vectors = np.load(self._vectors_path).astype('float32')
            self._rebuild()

    def _rebuild(self) -> None:
        if self._vectors.size == 0:
            self._index = None
            return
        self._index = self._faiss.IndexFlatIP(int(self._vectors.shape[1]))
        self._index.add(self._vectors)

    def _persist(self) -> None:
        self._metadata_path.write_text(json.dumps([asdict(item) for item in self._chunks],
                                                  ensure_ascii=False), encoding='utf-8')
        np.save(self._vectors_path, self._vectors)
        if self._index is not None:
            self._faiss.write_index(self._index, str(self._index_path))

    def add_documents(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError('chunks and embeddings must have equal lengths')
        if not chunks:
            return
        matrix = np.asarray(embeddings, dtype='float32')
        with self._lock:
            replaced_docs = {chunk.doc_id for chunk in chunks}
            keep = [index for index, chunk in enumerate(self._chunks) if chunk.doc_id not in replaced_docs]
            existing = self._vectors[keep] if keep and self._vectors.size else np.empty((0, matrix.shape[1]), dtype='float32')
            self._chunks = [self._chunks[index] for index in keep] + chunks
            self._vectors = np.vstack([existing, matrix])
            self._rebuild()
            self._persist()

    def search(self, query_embedding: list[float], top_k: int,
               doc_id: str | None = None) -> list[SearchResult]:
        with self._lock:
            if self._index is None:
                return []
            query = np.asarray([query_embedding], dtype='float32')
            limit = len(self._chunks) if doc_id else min(top_k, len(self._chunks))
            scores, indices = self._index.search(query, limit)
            results = []
            for score, index in zip(scores[0], indices[0]):
                if index < 0:
                    continue
                chunk = self._chunks[int(index)]
                if doc_id and chunk.doc_id != doc_id:
                    continue
                results.append(SearchResult(chunk=chunk, dense_score=float(score),
                                            retrieval_score=float(score)))
                if len(results) >= top_k:
                    break
            return results

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            keep = [index for index, chunk in enumerate(self._chunks) if chunk.doc_id != doc_id]
            self._chunks = [self._chunks[index] for index in keep]
            self._vectors = self._vectors[keep] if keep and self._vectors.size else np.empty((0, 0), dtype='float32')
            self._rebuild()
            self._persist()

    def list_chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)
