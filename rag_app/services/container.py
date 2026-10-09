"""Dependency assembly for Web, CLI, evaluation, and tests."""

from dataclasses import dataclass

from rag_app.chunking.chunker import ParagraphChunker
from rag_app.core.config import Settings
from rag_app.embeddings.embedding_model import SentenceTransformerEmbedding
from rag_app.llm.client import LLMClient
from rag_app.llm.query_rewrite import QueryRewriter
from rag_app.parsers.document_parser import DocumentParser
from rag_app.retrieval.bm25 import BM25Retriever
from rag_app.retrieval.dense import DenseRetriever
from rag_app.retrieval.hybrid import HybridRetriever
from rag_app.retrieval.reranker import CrossEncoderReranker
from rag_app.services.document_service import DocumentService
from rag_app.services.rag_service import RAGService
from rag_app.vectorstores.factory import create_vector_store


@dataclass(slots=True)
class ApplicationServices:
    documents: DocumentService
    rag: RAGService


def create_services(settings: Settings) -> ApplicationServices:
    embedding = SentenceTransformerEmbedding(
        settings.embedding_model,
        settings.embedding_batch_size,
        settings.query_cache_size,
        settings.query_cache_ttl_seconds,
    )
    store = create_vector_store(settings)
    sparse = BM25Retriever()
    dense = DenseRetriever(embedding, store)
    hybrid = HybridRetriever(
        dense, sparse, settings.dense_top_k, settings.bm25_top_k,
        settings.hybrid_top_k, settings.rrf_k,
    )
    llm = LLMClient(settings.llm_api_key, settings.llm_base_url, settings.llm_model)
    reranker = CrossEncoderReranker(settings.reranker_model, settings.enable_reranker)
    rewriter = QueryRewriter(llm, settings.enable_query_rewrite, settings.conversation_turns)
    documents = DocumentService(
        DocumentParser(), ParagraphChunker(settings.chunk_size, settings.chunk_overlap),
        embedding, store, sparse, settings.async_indexing,
    )
    rag = RAGService(settings, hybrid, reranker, llm, rewriter)
    return ApplicationServices(documents=documents, rag=rag)
