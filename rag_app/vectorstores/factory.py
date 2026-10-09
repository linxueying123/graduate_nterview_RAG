"""Vector store factory driven by centralized settings."""

from rag_app.core.config import Settings
from rag_app.vectorstores.base import VectorStore


def create_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_store == 'memory':
        from rag_app.vectorstores.memory_store import MemoryVectorStore
        return MemoryVectorStore()
    if settings.vector_store == 'chroma':
        from rag_app.vectorstores.chroma_store import ChromaVectorStore
        return ChromaVectorStore(settings.chroma_dir, settings.chroma_collection)
    if settings.vector_store == 'faiss':
        from rag_app.vectorstores.faiss_store import FAISSVectorStore
        return FAISSVectorStore(settings.faiss_dir)
    raise ValueError(f'Unknown vector store: {settings.vector_store}')
