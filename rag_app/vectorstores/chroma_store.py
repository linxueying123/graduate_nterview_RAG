"""Persistent Chroma implementation of the vector store interface."""

from pathlib import Path
from typing import Any

from rag_app.models import Chunk, SearchResult
from rag_app.vectorstores.base import VectorStore


def _chunk_from(metadata: dict[str, Any], text: str, chunk_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=str(metadata['doc_id']),
        filename=str(metadata['filename']),
        text=text,
        page=int(metadata['page']) if metadata.get('page') is not None else None,
        section=str(metadata['section']) if metadata.get('section') else None,
        position=int(metadata.get('position', 0)),
    )


class ChromaVectorStore(VectorStore):
    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        import chromadb

        persist_dir.mkdir(parents=True, exist_ok=True)
        self._collection = chromadb.PersistentClient(path=str(persist_dir)).get_or_create_collection(
            name=collection_name,
            metadata={'hnsw:space': 'cosine'},
        )

    def add_documents(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError('chunks and embeddings must have equal lengths')
        if not chunks:
            return
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[chunk.metadata() for chunk in chunks],
        )

    def search(self, query_embedding: list[float], top_k: int,
               doc_id: str | None = None) -> list[SearchResult]:
        kwargs: dict[str, Any] = {
            'query_embeddings': [query_embedding],
            'n_results': top_k,
            'include': ['documents', 'metadatas', 'distances'],
        }
        if doc_id:
            kwargs['where'] = {'doc_id': doc_id}
        payload = self._collection.query(**kwargs)
        results: list[SearchResult] = []
        ids = payload.get('ids', [[]])[0]
        documents = payload.get('documents', [[]])[0]
        metadatas = payload.get('metadatas', [[]])[0]
        distances = payload.get('distances', [[]])[0]
        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            score = 1.0 - float(distance)
            results.append(SearchResult(
                chunk=_chunk_from(metadata, text, chunk_id),
                dense_score=score,
                retrieval_score=score,
            ))
        return results

    def delete_document(self, doc_id: str) -> None:
        self._collection.delete(where={'doc_id': doc_id})

    def list_chunks(self) -> list[Chunk]:
        payload = self._collection.get(include=['documents', 'metadatas'])
        return [_chunk_from(metadata, text, chunk_id) for chunk_id, text, metadata in zip(
            payload.get('ids', []), payload.get('documents', []), payload.get('metadatas', []))]
