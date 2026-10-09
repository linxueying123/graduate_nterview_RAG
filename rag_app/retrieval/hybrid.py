"""Hybrid retrieval using Reciprocal Rank Fusion (RRF)."""

from rag_app.models import SearchResult
from rag_app.retrieval.bm25 import BM25Retriever
from rag_app.retrieval.dense import DenseRetriever


def reciprocal_rank_fusion(rankings: list[list[SearchResult]], k: int = 60,
                           top_k: int | None = None) -> list[SearchResult]:
    fused: dict[str, SearchResult] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result.chunk.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk_id not in fused:
                fused[chunk_id] = SearchResult(chunk=result.chunk)
            target = fused[chunk_id]
            if result.dense_score is not None:
                target.dense_score = result.dense_score
            if result.sparse_score is not None:
                target.sparse_score = result.sparse_score
    output = list(fused.values())
    for result in output:
        result.retrieval_score = scores[result.chunk.chunk_id]
    output.sort(key=lambda item: item.retrieval_score, reverse=True)
    return output[:top_k] if top_k is not None else output


class HybridRetriever:
    def __init__(self, dense: DenseRetriever, sparse: BM25Retriever,
                 dense_top_k: int = 20, sparse_top_k: int = 20,
                 hybrid_top_k: int = 20, rrf_k: int = 60) -> None:
        self.dense = dense
        self.sparse = sparse
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.hybrid_top_k = hybrid_top_k
        self.rrf_k = rrf_k

    def search(self, query: str, doc_id: str | None = None,
               enable_hybrid: bool = True) -> list[SearchResult]:
        dense_results = self.dense.search(query, self.dense_top_k, doc_id)
        if not enable_hybrid:
            return dense_results[:self.hybrid_top_k]
        sparse_results = self.sparse.search(query, self.sparse_top_k, doc_id)
        return reciprocal_rank_fusion([dense_results, sparse_results], self.rrf_k,
                                      self.hybrid_top_k)
