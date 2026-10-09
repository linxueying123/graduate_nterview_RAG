"""Lazy-loaded embedding adapter used for indexing and querying."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from typing import Protocol


class EmbeddingModel(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks once during indexing."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a query, possibly using a short-lived cache."""


class SentenceTransformerEmbedding:
    """Thread-safe SentenceTransformer wrapper with a TTL query cache."""

    def __init__(self, model_name: str, batch_size: int = 16,
                 cache_size: int = 256, cache_ttl_seconds: int = 300) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.cache_ttl_seconds = cache_ttl_seconds
        self._model = None
        self._load_failed = False
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()

    def _get_model(self):
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                    self._model = SentenceTransformer(self.model_name, device='cpu')
                except Exception:
                    self._load_failed = True
                    raise
            return self._model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def available(self) -> bool:
        return not self._load_failed

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist() if hasattr(vectors, 'tolist') else list(vectors)

    def embed_query(self, text: str) -> list[float]:
        key = hashlib.sha256(text.strip().encode('utf-8')).hexdigest()
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(key)
            if cached and now - cached[0] <= self.cache_ttl_seconds:
                self._cache.move_to_end(key)
                return list(cached[1])
        vector = self.embed_documents([text])[0]
        with self._lock:
            self._cache[key] = (now, vector)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return list(vector)
