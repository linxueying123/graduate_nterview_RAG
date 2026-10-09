from rag_app.models import Chunk, SearchResult
from rag_app.retrieval.bm25 import BM25Retriever
from rag_app.retrieval.hybrid import reciprocal_rank_fusion
from rag_app.vectorstores.memory_store import MemoryVectorStore


def chunks():
    return [
        Chunk('d:00000', 'd', 'x.txt', 'RAG 使用语义检索', position=0),
        Chunk('d:00001', 'd', 'x.txt', 'BM25 擅长关键词匹配', position=1),
        Chunk('d:00002', 'd', 'x.txt', 'Cross Encoder 用于重排', position=2),
    ]


def test_dense_search_uses_stored_vectors():
    store = MemoryVectorStore()
    store.add_documents(chunks(), [[1, 0], [0, 1], [0.5, 0.5]])
    assert store.search([1, 0], 1)[0].chunk.chunk_id == 'd:00000'


def test_bm25_finds_exact_term():
    retriever = BM25Retriever()
    retriever.replace(chunks())
    result = retriever.search('BM25 关键词', 2)
    assert result[0].chunk.chunk_id == 'd:00001'
    assert result[0].sparse_score > 0


def test_rrf_merges_without_adding_raw_scores():
    source = chunks()
    dense = [SearchResult(source[0], dense_score=0.9), SearchResult(source[1], dense_score=0.8)]
    sparse = [SearchResult(source[1], sparse_score=12.0), SearchResult(source[2], sparse_score=10.0)]
    result = reciprocal_rank_fusion([dense, sparse], k=60)
    assert result[0].chunk.chunk_id == 'd:00001'
    assert result[0].dense_score == 0.8
    assert result[0].sparse_score == 12.0
    assert result[0].retrieval_score < 1


def test_delete_document_removes_vectors():
    store = MemoryVectorStore()
    store.add_documents(chunks(), [[1, 0], [0, 1], [0.5, 0.5]])
    store.delete_document('d')
    assert store.list_chunks() == []
