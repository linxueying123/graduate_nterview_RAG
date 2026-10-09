"""Centralized, validated application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.lower() in {'1', 'true', 'yes', 'on'}


def _int(name: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f'{name} must be an integer') from exc
    if value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    '''Validated settings shared by Web, CLI, and evaluation.'''

    host: str = '0.0.0.0'
    port: int = 7860
    max_upload_mb: int = 20
    upload_dir: Path = Path('uploads')
    llm_api_key: str = ''
    llm_base_url: str = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
    llm_model: str = 'qwen-turbo'
    embedding_model: str = 'BAAI/bge-small-zh-v1.5'
    reranker_model: str = 'BAAI/bge-reranker-base'
    embedding_batch_size: int = 16
    chunk_size: int = 500
    chunk_overlap: int = 100
    vector_store: str = 'chroma'
    chroma_dir: Path = Path('storage/chroma')
    chroma_collection: str = 'graduate_interview_rag'
    faiss_dir: Path = Path('storage/faiss')
    dense_top_k: int = 20
    bm25_top_k: int = 20
    hybrid_top_k: int = 20
    rerank_top_n: int = 20
    final_top_k: int = 5
    rrf_k: int = 60
    enable_hybrid_retrieval: bool = True
    enable_reranker: bool = True
    enable_query_rewrite: bool = True
    enable_multi_query: bool = False
    async_indexing: bool = True
    query_cache_ttl_seconds: int = 300
    query_cache_size: int = 256
    conversation_turns: int = 6
    log_level: str = 'INFO'

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError('CHUNK_OVERLAP must be smaller than CHUNK_SIZE')
        if self.vector_store not in {'chroma', 'faiss', 'memory'}:
            raise ValueError('VECTOR_STORE must be chroma, faiss, or memory')
        if self.final_top_k > self.rerank_top_n:
            raise ValueError('FINAL_TOP_K cannot exceed RERANK_TOP_N')
        if self.rerank_top_n > self.hybrid_top_k:
            raise ValueError('RERANK_TOP_N cannot exceed HYBRID_TOP_K')

    @classmethod
    def from_env(cls, env_file: str | None = '.env') -> 'Settings':
        '''Load configuration without logging secret values.'''
        if env_file:
            load_dotenv(env_file, override=False)
        api_key = os.getenv('LLM_API_KEY') or os.getenv('DASHSCOPE_API_KEY') or os.getenv('OPENAI_API_KEY', '')
        base_url = (os.getenv('LLM_BASE_URL') or os.getenv('OPENAI_API_BASE')
                    or os.getenv('DASHSCOPE_API_BASE')
                    or 'https://dashscope.aliyuncs.com/compatible-mode/v1')
        return cls(
            host=os.getenv('HOST', '0.0.0.0'), port=_int('PORT', 7860),
            max_upload_mb=_int('MAX_UPLOAD_MB', 20), upload_dir=Path(os.getenv('UPLOAD_DIR', './uploads')),
            llm_api_key=api_key, llm_base_url=base_url, llm_model=os.getenv('LLM_MODEL', 'qwen-turbo'),
            embedding_model=os.getenv('EMBEDDING_MODEL', os.getenv('EMBEDDINGS_MODEL', 'BAAI/bge-small-zh-v1.5')),
            reranker_model=os.getenv('RERANKER_MODEL', 'BAAI/bge-reranker-base'),
            embedding_batch_size=_int('EMBEDDING_BATCH_SIZE', 16), chunk_size=_int('CHUNK_SIZE', 500),
            chunk_overlap=_int('CHUNK_OVERLAP', 100, 0), vector_store=os.getenv('VECTOR_STORE', 'chroma').lower(),
            chroma_dir=Path(os.getenv('CHROMA_DIR', './storage/chroma')),
            chroma_collection=os.getenv('CHROMA_COLLECTION', 'graduate_interview_rag'),
            faiss_dir=Path(os.getenv('FAISS_DIR', './storage/faiss')), dense_top_k=_int('DENSE_TOP_K', 20),
            bm25_top_k=_int('BM25_TOP_K', 20), hybrid_top_k=_int('HYBRID_TOP_K', 20),
            rerank_top_n=_int('RERANK_TOP_N', 20), final_top_k=_int('FINAL_TOP_K', 5), rrf_k=_int('RRF_K', 60),
            enable_hybrid_retrieval=_bool('ENABLE_HYBRID_RETRIEVAL', True),
            enable_reranker=_bool('ENABLE_RERANKER', True), enable_query_rewrite=_bool('ENABLE_QUERY_REWRITE', True),
            enable_multi_query=_bool('ENABLE_MULTI_QUERY', False), async_indexing=_bool('ASYNC_INDEXING', True),
            query_cache_ttl_seconds=_int('QUERY_CACHE_TTL_SECONDS', 300, 0),
            query_cache_size=_int('QUERY_CACHE_SIZE', 256),
            conversation_turns=_int('CONVERSATION_TURNS', 6),
            log_level=os.getenv('LOG_LEVEL', 'INFO').upper(),
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def allowed_extensions(self) -> frozenset[str]:
        return frozenset({'.pdf', '.txt', '.docx'})
