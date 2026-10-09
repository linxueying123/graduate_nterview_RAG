"""Dense retrieval adapter."""

from rag_app.embeddings.embedding_model import EmbeddingModel
from rag_app.models import SearchResult
from rag_app.vectorstores.base import VectorStore


class DenseRetriever:
    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def search(self, query: str, top_k: int, doc_id: str | None = None) -> list[SearchResult]:
        query_vector = self.embedding_model.embed_query(query)
        return self.vector_store.search(query_vector, top_k=top_k, doc_id=doc_id)
