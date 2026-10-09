"""Vector store abstraction shared by Chroma, FAISS, and tests."""

from abc import ABC, abstractmethod

from rag_app.models import Chunk, SearchResult


class VectorStore(ABC):
    @abstractmethod
    def add_documents(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Persist chunks and their precomputed embeddings."""

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int,
               doc_id: str | None = None) -> list[SearchResult]:
        """Search without recomputing any document embedding."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> None:
        """Delete all chunks belonging to one document."""

    @abstractmethod
    def list_chunks(self) -> list[Chunk]:
        """Return stored metadata/text for sparse-index rebuilding."""
