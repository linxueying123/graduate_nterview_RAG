"""Document parsing, chunking, embedding, and indexing orchestration."""

import logging
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag_app.chunking.chunker import ParagraphChunker
from rag_app.core.errors import DocumentNotFoundError, IndexBuildError
from rag_app.embeddings.embedding_model import EmbeddingModel
from rag_app.models import DocumentRecord, DocumentStatus
from rag_app.parsers.document_parser import DocumentParser
from rag_app.retrieval.bm25 import BM25Retriever
from rag_app.vectorstores.base import VectorStore


logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(self, parser: DocumentParser, chunker: ParagraphChunker,
                 embedding_model: EmbeddingModel, vector_store: VectorStore,
                 sparse_retriever: BM25Retriever, async_indexing: bool = True) -> None:
        self.parser = parser
        self.chunker = chunker
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.sparse_retriever = sparse_retriever
        self.async_indexing = async_indexing
        self._records: dict[str, DocumentRecord] = {}
        self._paths: dict[str, Path] = {}
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='indexer')
        self.sparse_retriever.replace(self.vector_store.list_chunks())

    def submit(self, path: Path, filename: str) -> DocumentRecord:
        doc_id = _content_id(path)
        record = DocumentRecord(doc_id=doc_id, filename=filename, status=DocumentStatus.INDEXING)
        with self._lock:
            self._records[doc_id] = record
            self._paths[doc_id] = path
        if self.async_indexing:
            self._executor.submit(self._index, doc_id, path, filename)
        else:
            self._index(doc_id, path, filename)
        return self.get_status(doc_id)

    def _index(self, doc_id: str, path: Path, filename: str) -> None:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        try:
            step = time.perf_counter()
            blocks = self.parser.parse(path)
            timings['parsing'] = _elapsed_ms(step)

            step = time.perf_counter()
            chunks = self.chunker.chunk(blocks, doc_id=doc_id, filename=filename)
            timings['chunking'] = _elapsed_ms(step)
            if not chunks:
                raise IndexBuildError('文档未生成有效 chunk。')

            step = time.perf_counter()
            embeddings = self.embedding_model.embed_documents([chunk.text for chunk in chunks])
            timings['embedding'] = _elapsed_ms(step)
            if len(embeddings) != len(chunks):
                raise IndexBuildError('向量数量与 chunk 数量不一致。')

            step = time.perf_counter()
            self.vector_store.add_documents(chunks, embeddings)
            self.sparse_retriever.add(chunks)
            timings['index_write'] = _elapsed_ms(step)
            timings['total'] = _elapsed_ms(started)
            with self._lock:
                record = self._records[doc_id]
                record.status = DocumentStatus.READY
                record.chunk_count = len(chunks)
                record.timings_ms = timings
            logger.info('document_indexed doc_id=%s chunks=%d timings_ms=%s',
                        doc_id, len(chunks), timings)
        except Exception as exc:
            timings['total'] = _elapsed_ms(started)
            with self._lock:
                record = self._records[doc_id]
                record.status = DocumentStatus.FAILED
                record.error = str(exc)
                record.timings_ms = timings
            logger.exception('document_index_failed doc_id=%s error=%s', doc_id, type(exc).__name__)

    def get_status(self, doc_id: str) -> DocumentRecord:
        with self._lock:
            record = self._records.get(doc_id)
            if record is None:
                raise DocumentNotFoundError('文档不存在。')
            return DocumentRecord(**{
                'doc_id': record.doc_id, 'filename': record.filename, 'status': record.status,
                'chunk_count': record.chunk_count, 'error': record.error,
                'timings_ms': dict(record.timings_ms),
            })

    def delete(self, doc_id: str) -> None:
        with self._lock:
            path = self._paths.pop(doc_id, None)
            if doc_id not in self._records:
                raise DocumentNotFoundError('文档不存在。')
            self._records.pop(doc_id)
        self.vector_store.delete_document(doc_id)
        self.sparse_retriever.delete_document(doc_id)
        if path:
            path.unlink(missing_ok=True)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def _content_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()[:24]
