"""Chinese-aware BM25 sparse retrieval."""

import math
import re
import threading
from collections import Counter

from rag_app.models import Chunk, SearchResult


def tokenize(text: str) -> list[str]:
    """Tokenize Latin words plus Chinese unigrams/bigrams without a jieba dependency."""
    lowered = text.lower()
    words = re.findall(r'[a-z0-9_]+', lowered)
    chinese_runs = re.findall(r'[\u4e00-\u9fff]+', lowered)
    chinese: list[str] = []
    for run in chinese_runs:
        chinese.extend(run)
        chinese.extend(run[index:index + 2] for index in range(len(run) - 1))
    return words + chinese


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._tokens: list[list[str]] = []
        self._frequencies: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._average_length = 0.0
        self._lock = threading.RLock()

    def replace(self, chunks: list[Chunk]) -> None:
        with self._lock:
            self._chunks = list(chunks)
            self._tokens = [tokenize(chunk.text) for chunk in chunks]
            self._frequencies = [Counter(tokens) for tokens in self._tokens]
            count = len(chunks)
            self._average_length = (sum(map(len, self._tokens)) / count) if count else 0.0
            document_frequency: Counter[str] = Counter()
            for tokens in self._tokens:
                document_frequency.update(set(tokens))
            self._idf = {
                token: math.log(1.0 + (count - frequency + 0.5) / (frequency + 0.5))
                for token, frequency in document_frequency.items()
            }

    def add(self, chunks: list[Chunk]) -> None:
        with self._lock:
            doc_ids = {chunk.doc_id for chunk in chunks}
            existing = [chunk for chunk in self._chunks if chunk.doc_id not in doc_ids]
            self.replace(existing + chunks)

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self.replace([chunk for chunk in self._chunks if chunk.doc_id != doc_id])

    def search(self, query: str, top_k: int, doc_id: str | None = None) -> list[SearchResult]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        with self._lock:
            scored: list[tuple[float, Chunk]] = []
            for chunk, tokens, frequencies in zip(self._chunks, self._tokens, self._frequencies):
                if doc_id and chunk.doc_id != doc_id:
                    continue
                length = len(tokens)
                score = 0.0
                for token in query_tokens:
                    frequency = frequencies.get(token, 0)
                    if not frequency:
                        continue
                    normalizer = frequency + self.k1 * (
                        1 - self.b + self.b * length / (self._average_length or 1.0))
                    score += self._idf.get(token, 0.0) * frequency * (self.k1 + 1) / normalizer
                if score > 0:
                    scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [SearchResult(chunk=chunk, sparse_score=score, retrieval_score=score)
                for score, chunk in scored[:top_k]]
