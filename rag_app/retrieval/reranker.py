"""Lazy singleton-style CrossEncoder reranking adapter."""

import logging
import threading

from rag_app.models import SearchResult


logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str, enabled: bool = True) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self._model = None
        self._load_failed = False
        self._failure_count = 0
        self._last_error: str | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.enabled and not self._load_failed

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def failure_count(self) -> int:
        return self._failure_count

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _get_model(self):
        if self._model is None and not self._load_failed:
            with self._lock:
                if self._model is None and not self._load_failed:
                    try:
                        from sentence_transformers import CrossEncoder
                        self._model = CrossEncoder(self.model_name, device='cpu')
                    except Exception as exc:
                        self._load_failed = True
                        self._failure_count += 1
                        self._last_error = f'load:{type(exc).__name__}'
                        logger.warning('reranker_unavailable model=%s error=%s',
                                       self.model_name, type(exc).__name__)
        return self._model

    def rerank(self, query: str, candidates: list[SearchResult],
               top_k: int) -> list[SearchResult]:
        if not self.enabled or not candidates:
            return candidates[:top_k]
        model = self._get_model()
        if model is None:
            return candidates[:top_k]
        try:
            scores = model.predict([(query, result.chunk.text) for result in candidates],
                                   show_progress_bar=False)
            for result, score in zip(candidates, scores):
                result.rerank_score = float(score)
            return sorted(candidates,
                          key=lambda item: item.rerank_score if item.rerank_score is not None else float('-inf'),
                          reverse=True)[:top_k]
        except Exception as exc:
            self._failure_count += 1
            self._last_error = f'predict:{type(exc).__name__}'
            logger.warning('rerank_failed error=%s', type(exc).__name__)
            return candidates[:top_k]
