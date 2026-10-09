"""End-to-end retrieval, reranking, grounded generation, and citation service."""

import json
import logging
import time
from collections.abc import Iterator

from rag_app.core.config import Settings
from rag_app.core.errors import LLMError
from rag_app.llm.client import LLMClient
from rag_app.llm.prompt import answer_messages
from rag_app.llm.query_rewrite import QueryRewriter
from rag_app.models import ChatResponse, Citation, SearchResult
from rag_app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag_app.retrieval.reranker import CrossEncoderReranker


logger = logging.getLogger(__name__)


class RAGService:
    def __init__(self, settings: Settings, retriever: HybridRetriever,
                 reranker: CrossEncoderReranker, llm: LLMClient,
                 query_rewriter: QueryRewriter) -> None:
        self.settings = settings
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.query_rewriter = query_rewriter

    def retrieve(self, query: str, doc_id: str | None = None,
                 strategy: str = 'configured', rerank: bool | None = None) -> tuple[str, list[SearchResult], dict[str, float]]:
        started = time.perf_counter()
        rewritten_query = query
        enable_hybrid = self.settings.enable_hybrid_retrieval
        if strategy == 'dense':
            enable_hybrid = False
        elif strategy == 'hybrid':
            enable_hybrid = True

        retrieval_started = time.perf_counter()
        queries = [rewritten_query]
        if self.settings.enable_multi_query:
            queries = self.query_rewriter.expand(rewritten_query)
        rankings = [self.retriever.search(item, doc_id=doc_id, enable_hybrid=enable_hybrid)
                    for item in queries]
        candidates = (rankings[0] if len(rankings) == 1 else
                      reciprocal_rank_fusion(rankings, self.settings.rrf_k,
                                             self.settings.hybrid_top_k))
        retrieval_ms = _elapsed_ms(retrieval_started)

        should_rerank = self.settings.enable_reranker if rerank is None else rerank
        rerank_started = time.perf_counter()
        if should_rerank:
            candidates = self.reranker.rerank(
                rewritten_query, candidates[:self.settings.rerank_top_n], self.settings.final_top_k)
        else:
            candidates = candidates[:self.settings.final_top_k]
        timings = {
            'retrieval': retrieval_ms,
            'reranking': _elapsed_ms(rerank_started) if should_rerank else 0.0,
            'total_retrieval': _elapsed_ms(started),
        }
        return rewritten_query, candidates, timings

    def chat(self, question: str, doc_id: str | None,
             history: list[dict[str, str]] | None = None) -> ChatResponse:
        total_started = time.perf_counter()
        rewrite_started = time.perf_counter()
        rewritten = self.query_rewriter.rewrite(question, history)
        rewrite_ms = _elapsed_ms(rewrite_started)
        _, results, timings = self.retrieve(rewritten, doc_id=doc_id)
        llm_started = time.perf_counter()
        if self.llm.configured:
            answer = self.llm.complete(answer_messages(question, results))
        else:
            answer = '未配置 LLM_API_KEY，已完成检索并在下方返回可核验来源。'
        timings['query_rewrite'] = rewrite_ms
        timings['llm'] = _elapsed_ms(llm_started)
        timings['total'] = _elapsed_ms(total_started)
        citations = _citations(results)
        logger.info('chat_complete doc_id=%s query_chars=%d timings_ms=%s',
                    doc_id or '-', len(question), timings)
        return ChatResponse(answer=answer, citations=citations,
                            rewritten_query=rewritten, timings_ms=timings)

    def stream_chat(self, question: str, doc_id: str | None,
                    history: list[dict[str, str]] | None = None) -> Iterator[str]:
        total_started = time.perf_counter()
        rewrite_started = time.perf_counter()
        rewritten = self.query_rewriter.rewrite(question, history)
        rewrite_ms = _elapsed_ms(rewrite_started)
        _, results, timings = self.retrieve(rewritten, doc_id=doc_id)
        llm_started = time.perf_counter()
        try:
            if self.llm.configured:
                for token in self.llm.stream(answer_messages(question, results)):
                    yield _sse('answer', {'content': token})
            else:
                yield _sse('answer', {'content': '未配置 LLM_API_KEY，已返回检索来源。'})
        except LLMError as exc:
            yield _sse('error', {'message': str(exc)})
        timings['query_rewrite'] = rewrite_ms
        timings['llm'] = _elapsed_ms(llm_started)
        timings['total'] = _elapsed_ms(total_started)
        yield _sse('citations', {'items': [item.to_dict() for item in _citations(results)]})
        yield _sse('done', {'rewritten_query': rewritten, 'timings_ms': timings})


def _citations(results: list[SearchResult]) -> list[Citation]:
    return [Citation(
        filename=result.chunk.filename,
        page=result.chunk.page,
        chunk_id=result.chunk.chunk_id,
        text=result.chunk.text,
        score=result.retrieval_score,
        rerank_score=result.rerank_score,
    ) for result in results]


def _sse(event: str, data: dict) -> str:
    return f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)
