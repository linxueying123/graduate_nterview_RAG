'''Shared typed data structures.'''

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


@dataclass(slots=True)
class DocumentBlock:
    text: str
    source: str
    page: int | None = None
    section: str | None = None
    paragraph_index: int | None = None
    line_start: int | None = None
    block_index: int = 0


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    text: str
    page: int | None = None
    section: str | None = None
    position: int = 0

    def metadata(self) -> dict[str, Any]:
        values = {'chunk_id': self.chunk_id, 'doc_id': self.doc_id, 'filename': self.filename,
                  'page': self.page, 'section': self.section, 'position': self.position}
        return {key: value for key, value in values.items() if value is not None}


@dataclass(slots=True)
class SearchResult:
    chunk: Chunk
    dense_score: float | None = None
    sparse_score: float | None = None
    retrieval_score: float = 0.0
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'chunk': asdict(self.chunk),
            'dense_score': self.dense_score,
            'sparse_score': self.sparse_score,
            'retrieval_score': self.retrieval_score,
            'rerank_score': self.rerank_score,
        }


@dataclass(slots=True)
class Citation:
    filename: str
    page: int | None
    chunk_id: str
    text: str
    score: float
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChatResponse:
    answer: str
    citations: list[Citation]
    rewritten_query: str
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {'answer': self.answer, 'citations': [item.to_dict() for item in self.citations],
                'rewritten_query': self.rewritten_query, 'timings_ms': self.timings_ms}


class DocumentStatus(str, Enum):
    INDEXING = 'INDEXING'
    READY = 'READY'
    FAILED = 'FAILED'


@dataclass(slots=True)
class DocumentRecord:
    doc_id: str
    filename: str
    status: DocumentStatus
    chunk_count: int = 0
    error: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data['status'] = self.status.value
        return data
