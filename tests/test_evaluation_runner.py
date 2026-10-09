import json

import pytest

from evaluation.gold_builder import benchmark_status, dataset_stats, load_reviewed_gold
from evaluation.run import evaluate
from rag_app.models import Chunk, SearchResult


class StubService:
    def retrieve(self, query, doc_id, strategy, rerank):
        relevant = SearchResult(Chunk('doc:00001', 'doc', 'x.txt', 'evidence'))
        distractor = SearchResult(Chunk('doc:00002', 'doc', 'x.txt', 'other'))
        results = [relevant, distractor] if strategy == 'hybrid' else [distractor, relevant]
        return query, results, {}


def test_ablation_runner_computes_three_real_methods():
    rows = [{'question': 'q', 'relevant_chunk_ids': ['doc:00001']}]
    results = evaluate(StubService(), rows, 'doc')
    assert [row['method'] for row in results] == ['Dense', 'Hybrid', 'Hybrid+Reranker']
    assert results[0]['mrr'] == 0.5
    assert results[1]['mrr'] == 1.0
    assert all(row['mean_latency_ms'] >= 0 for row in results)
    assert all(row['p50_latency_ms'] >= 0 for row in results)
    assert all(row['p95_latency_ms'] >= 0 for row in results)


def gold_row(identifier='q001', reviewed=True):
    return {
        'id': identifier,
        'question': '问题',
        'reference_answer': '答案',
        'relevant_chunk_ids': ['doc:00001'],
        'source_filename': 'sample.txt',
        'source_page': None,
        'difficulty': 'medium',
        'query_type': 'semantic',
        'reviewed': reviewed,
    }


def test_gold_loader_only_accepts_reviewed_rows(tmp_path):
    path = tmp_path / 'gold.jsonl'
    path.write_text('\n'.join([
        json.dumps(gold_row('q001', True), ensure_ascii=False),
        json.dumps(gold_row('q002', False), ensure_ascii=False),
    ]), encoding='utf-8')
    rows, skipped = load_reviewed_gold(path)
    assert [row['id'] for row in rows] == ['q001']
    assert skipped == 1
    assert dataset_stats(rows)['benchmark_status'] == 'PRELIMINARY'


def test_gold_official_gate_requires_fifty_reviewed_rows():
    assert benchmark_status(49) == 'PRELIMINARY'
    assert benchmark_status(50) == 'OFFICIAL_LOCAL_BENCHMARK'


def test_gold_loader_rejects_invalid_schema(tmp_path):
    path = tmp_path / 'invalid.jsonl'
    path.write_text(json.dumps({'question': 'missing fields'}), encoding='utf-8')
    with pytest.raises(ValueError, match='missing fields'):
        load_reviewed_gold(path)
