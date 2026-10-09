"""Run dense/hybrid/reranked ablations against a gold JSONL dataset."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from evaluation.gold_builder import benchmark_status, load_reviewed_gold
from evaluation.metrics import hit_at_k, recall_at_k, reciprocal_rank
from rag_app.core.config import Settings
from rag_app.models import DocumentStatus
from rag_app.services import create_services


METHODS = {
    'Dense': ('dense', False),
    'Hybrid': ('hybrid', False),
    'Hybrid+Reranker': ('hybrid', True),
}

METRIC_FIELDS = (
    'recall@5', 'recall@10', 'mrr', 'hit@5',
    'mean_latency_ms', 'p50_latency_ms', 'p95_latency_ms',
)


def evaluate(service, rows: list[dict], doc_id: str) -> list[dict]:
    results = []
    for method, (strategy, rerank) in METHODS.items():
        metrics = {'recall@5': [], 'recall@10': [], 'hit@5': [], 'mrr': [], 'latency_ms': []}
        for row in rows:
            started = time.perf_counter()
            _, candidates, _ = service.retrieve(
                row['question'], doc_id=doc_id, strategy=strategy, rerank=rerank)
            metrics['latency_ms'].append((time.perf_counter() - started) * 1000)
            ids = [item.chunk.chunk_id for item in candidates]
            relevant = set(row['relevant_chunk_ids'])
            metrics['recall@5'].append(recall_at_k(ids, relevant, 5))
            metrics['recall@10'].append(recall_at_k(ids, relevant, 10))
            metrics['hit@5'].append(hit_at_k(ids, relevant, 5))
            metrics['mrr'].append(reciprocal_rank(ids, relevant))
        latencies = metrics.pop('latency_ms')
        results.append({
            'method': method,
            **{name: round(statistics.fmean(values), 4) if values else 0.0
               for name, values in metrics.items()},
            'mean_latency_ms': round(statistics.fmean(latencies), 4) if latencies else 0.0,
            'p50_latency_ms': round(_percentile(latencies, 50), 4),
            'p95_latency_ms': round(_percentile(latencies, 95), 4),
        })
    return results


def calculate_comparisons(results: list[dict]) -> list[dict]:
    """Calculate report-only pairwise deltas without changing retrieval metrics."""
    by_method = {row['method']: row for row in results}
    pairs = (
        ('Hybrid vs Dense', 'Dense', 'Hybrid'),
        ('Hybrid+Reranker vs Dense', 'Dense', 'Hybrid+Reranker'),
        ('Hybrid+Reranker vs Hybrid', 'Hybrid', 'Hybrid+Reranker'),
    )
    comparisons = []
    for label, baseline_name, new_name in pairs:
        baseline = by_method[baseline_name]
        new = by_method[new_name]
        deltas = {}
        for metric in METRIC_FIELDS:
            absolute = new[metric] - baseline[metric]
            percent = None if baseline[metric] == 0 else absolute / baseline[metric] * 100
            deltas[metric] = {
                'absolute': round(absolute, 4),
                'percent': None if percent is None else round(percent, 2),
            }
        comparisons.append({
            'comparison': label,
            'baseline': baseline_name,
            'new': new_name,
            'deltas': deltas,
        })
    return comparisons


def write_results(results: list[dict], comparisons: list[dict],
                  output_dir: Path, metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'evaluation_results.json').write_text(
        json.dumps(
            {'metadata': metadata, 'results': results, 'comparisons': comparisons},
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8')
    with (output_dir / 'evaluation_results.csv').open('w', newline='', encoding='utf-8-sig') as target:
        writer = csv.DictWriter(target, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    # Some managed Windows hosts automatically wrap .csv files with SafeNet.
    # Keep an equivalent UTF-8 CSV-formatted text fallback for machine verification.
    with (output_dir / 'evaluation_results_csv_utf8.txt').open(
        'w', newline='', encoding='utf-8-sig'
    ) as target:
        writer = csv.DictWriter(target, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    lines = [
        '# OFFICIAL_LOCAL_BENCHMARK Evaluation Report', '',
        '> Generated from an actual run. Values are not hand-written.', '',
        '> Scope: Local Demo Benchmark for this project corpus; not an industry, general RAG, or production benchmark.', '',
        f"- Status: **{metadata['benchmark_status']}**",
        f"- Gold QA count: {metadata['gold_qa_count']}",
        f"- Gold SHA-256: `{metadata['gold_sha256']}`",
        f"- Corpus: `{metadata['corpus_filename']}`",
        f"- Python: {metadata['python']}",
        f"- Torch: {metadata['torch']}",
        f"- sentence-transformers: {metadata['sentence_transformers']}",
        f"- Device: {metadata['device']}",
        f"- Vector store: {metadata['vector_store']}",
        f"- Embedding: {metadata['embedding_model']}",
        f"- Reranker: {metadata['reranker_model']}",
        f"- Chunk config: size={metadata['chunk_size']}, overlap={metadata['chunk_overlap']}",
        f"- Retrieval config: {json.dumps(metadata['retrieval_config'], ensure_ascii=False)}",
        f"- Timestamp (UTC): {metadata['timestamp_utc']}", '',
        '| Method | Recall@5 | Recall@10 | Hit@5 | MRR | Mean ms | P50 ms | P95 ms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    lines.extend(
        f"| {row['method']} | {row['recall@5']:.4f} | {row['recall@10']:.4f} | "
        f"{row['hit@5']:.4f} | {row['mrr']:.4f} | {row['mean_latency_ms']:.2f} | "
        f"{row['p50_latency_ms']:.2f} | {row['p95_latency_ms']:.2f} |"
        for row in results
    )
    lines.extend([
        '', '## Runtime validation', '',
        f"- Real embedding loaded: {metadata['runtime_validation']['embedding_loaded']}",
        f"- Real reranker loaded: {metadata['runtime_validation']['reranker_loaded']}",
        f"- Reranker failures: {metadata['runtime_validation']['reranker_failure_count']}",
        f"- Degraded: {metadata['runtime_validation']['degraded']}",
        '', '## Limitations', '',
        '- This is a Local Demo Benchmark over one purpose-built public Chinese corpus.',
        '- Generation quality is outside this retrieval-only ablation.',
        '- Latency is local CPU wall-clock latency after model warm-up; query cache is disabled.',
        '- On this managed host, SafeNet wraps `.csv`; `evaluation_results_csv_utf8.txt` is the equivalent plaintext CSV fallback.',
        '',
    ])
    (output_dir / 'EVALUATION_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_ablation_analysis(comparisons, output_dir, metadata)


def write_ablation_analysis(comparisons: list[dict], output_dir: Path,
                            metadata: dict) -> None:
    lines = [
        '# Ablation Analysis', '',
        f"- Benchmark: **{metadata['benchmark_status']}** (Local Demo Benchmark)",
        f"- Gold QA: {metadata['gold_qa_count']}",
        f"- Gold SHA-256: `{metadata['gold_sha256']}`",
        '- Delta definition: `new - baseline`.',
        '- Percentage definition: `(new - baseline) / baseline × 100%`.',
        '- Positive latency deltas mean the new method is slower.', '',
    ]
    for comparison in comparisons:
        lines.extend([
            f"## {comparison['comparison']}", '',
            '| Metric | Absolute delta | Relative delta |',
            '|---|---:|---:|',
        ])
        for metric in METRIC_FIELDS:
            delta = comparison['deltas'][metric]
            relative = 'N/A' if delta['percent'] is None else f"{delta['percent']:+.2f}%"
            lines.append(f"| {metric} | {delta['absolute']:+.4f} | {relative} |")
        lines.append('')
    lines.extend([
        '## Interpretation guardrails', '',
        '- Values above are computed directly from the saved official run.',
        '- No assumption is made that Hybrid or Reranker must improve retrieval quality.',
        '- Gold labels were frozen before the run and were not changed from model outcomes.',
        '',
    ])
    (output_dir / 'ABLATION_ANALYSIS.md').write_text('\n'.join(lines), encoding='utf-8')


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'not-installed'


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _warm_up_official_components(service, row: dict, doc_id: str,
                                 rerank_top_n: int, final_top_k: int) -> None:
    """Load the real models before timed queries without retaining query cache entries."""
    _, candidates, _ = service.retrieve(
        row['question'], doc_id=doc_id, strategy='hybrid', rerank=False
    )
    if not candidates:
        raise RuntimeError('Official warm-up returned no retrieval candidates.')
    service.reranker.rerank(
        row['question'], candidates[:rerank_top_n], min(final_top_k, len(candidates))
    )


def _runtime_validation(services) -> dict:
    embedding = services.documents.embedding_model
    reranker = services.rag.reranker
    vector_store = services.documents.vector_store
    embedding_is_real = type(embedding).__name__ == 'SentenceTransformerEmbedding'
    reranker_is_real = type(reranker).__name__ == 'CrossEncoderReranker'
    memory_store_used = type(vector_store).__name__ == 'MemoryVectorStore'
    failure_count = getattr(reranker, 'failure_count', 0)
    last_error = getattr(reranker, 'last_error', None)
    embedding_loaded = bool(getattr(embedding, 'loaded', False))
    reranker_loaded = bool(getattr(reranker, 'loaded', False))
    reranker_available = bool(getattr(reranker, 'available', False))
    degraded = (
        not embedding_is_real
        or not reranker_is_real
        or memory_store_used
        or not embedding_loaded
        or not reranker_loaded
        or not reranker_available
        or failure_count != 0
    )
    return {
        'embedding_class': type(embedding).__name__,
        'embedding_loaded': embedding_loaded,
        'reranker_class': type(reranker).__name__,
        'reranker_loaded': reranker_loaded,
        'reranker_available': reranker_available,
        'reranker_failure_count': failure_count,
        'reranker_last_error': last_error,
        'vector_store_class': type(vector_store).__name__,
        'memory_store_used': memory_store_used,
        'degraded': degraded,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--document', type=Path,
                        help='Index this document before evaluating; otherwise --doc-id is required')
    parser.add_argument('--doc-id')
    parser.add_argument('--output-dir', type=Path, default=Path('evaluation'))
    parser.add_argument('--require-official', action='store_true',
                        help='Fail unless at least 50 reviewed QA are available')
    args = parser.parse_args()
    rows, skipped = load_reviewed_gold(args.dataset)
    status = benchmark_status(len(rows))
    if not rows:
        raise SystemExit('No reviewed=true QA rows found.')
    if args.require_official and status != 'OFFICIAL_LOCAL_BENCHMARK':
        raise SystemExit(f'Gold hard gate failed: {len(rows)} reviewed QA; at least 50 required.')
    if args.require_official and not args.document:
        raise SystemExit('Official run requires --document to rebuild the corpus index.')
    gold_sha256 = _sha256(args.dataset)
    corpus_sha256 = _sha256(args.document) if args.document else None
    timestamp = datetime.now(timezone.utc)
    run_id = timestamp.strftime('%Y%m%dT%H%M%S%fZ')
    base_settings = Settings.from_env()
    if (base_settings.chunk_size, base_settings.chunk_overlap) != (300, 60):
        raise SystemExit(
            'Official run requires CHUNK_SIZE=300 and CHUNK_OVERLAP=60; '
            f'got {base_settings.chunk_size}/{base_settings.chunk_overlap}.'
        )
    if args.require_official and base_settings.vector_store == 'memory':
        raise SystemExit('Official run forbids MemoryVectorStore.')
    settings = replace(
        base_settings,
        async_indexing=False,
        enable_reranker=True,
        enable_multi_query=False,
        query_cache_ttl_seconds=0,
        dense_top_k=max(10, base_settings.dense_top_k),
        bm25_top_k=max(10, base_settings.bm25_top_k),
        final_top_k=max(10, base_settings.final_top_k),
        rerank_top_n=max(10, base_settings.rerank_top_n),
        hybrid_top_k=max(10, base_settings.hybrid_top_k),
        chroma_dir=(args.output_dir / '.ablation_chroma'
                    if base_settings.vector_store == 'chroma' else base_settings.chroma_dir),
        chroma_collection=(f'official_local_benchmark_{run_id}'
                           if base_settings.vector_store == 'chroma'
                           else base_settings.chroma_collection),
    )
    services = create_services(settings)
    doc_id = args.doc_id
    record = None
    if args.document:
        record = services.documents.submit(args.document, args.document.name)
        if record.status != DocumentStatus.READY:
            raise SystemExit(f'Index failed: {record.error}')
        doc_id = record.doc_id
    if not doc_id:
        parser.error('--document or --doc-id is required')
    if args.require_official:
        _warm_up_official_components(
            services.rag, rows[0], doc_id, settings.rerank_top_n, settings.final_top_k
        )
        warm_validation = _runtime_validation(services)
        if warm_validation['degraded']:
            raise SystemExit(
                'Official runtime validation failed before evaluation: '
                + json.dumps(warm_validation, ensure_ascii=False)
            )
    results = evaluate(services.rag, rows, doc_id)
    runtime_validation = _runtime_validation(services)
    if args.require_official and runtime_validation['degraded']:
        raise SystemExit(
            'Official runtime degraded during evaluation: '
            + json.dumps(runtime_validation, ensure_ascii=False)
        )
    if _sha256(args.dataset) != gold_sha256:
        raise SystemExit('Frozen Gold dataset changed during evaluation.')
    if args.document and _sha256(args.document) != corpus_sha256:
        raise SystemExit('Corpus changed during evaluation.')
    metadata = {
        'benchmark_status': status,
        'benchmark_scope': 'Local Demo Benchmark',
        'gold_qa_count': len(rows),
        'dataset_size': len(rows),
        'unreviewed_skipped': skipped,
        'gold_filename': args.dataset.name,
        'gold_sha256': gold_sha256,
        'corpus_filename': args.document.name if args.document else None,
        'corpus_sha256': corpus_sha256,
        'document_id': doc_id,
        'chunk_count': record.chunk_count if record else None,
        'timestamp_utc': timestamp.isoformat(),
        'python': platform.python_version(),
        'torch': _package_version('torch'),
        'sentence_transformers': _package_version('sentence-transformers'),
        'chromadb': _package_version('chromadb'),
        'faiss': _package_version('faiss-cpu'),
        'numpy': _package_version('numpy'),
        'vector_store': settings.vector_store,
        'vector_store_class': type(services.documents.vector_store).__name__,
        'vector_store_collection': (settings.chroma_collection
                                    if settings.vector_store == 'chroma' else None),
        'embedding_model': settings.embedding_model,
        'reranker_model': settings.reranker_model,
        'device': 'cpu',
        'chunk_size': settings.chunk_size,
        'chunk_overlap': settings.chunk_overlap,
        'query_cache_ttl_seconds': settings.query_cache_ttl_seconds,
        'multi_query_enabled': settings.enable_multi_query,
        'retrieval_config': {
            'dense_top_k': settings.dense_top_k,
            'bm25_top_k': settings.bm25_top_k,
            'hybrid_top_k': settings.hybrid_top_k,
            'rerank_top_n': settings.rerank_top_n,
            'final_top_k': settings.final_top_k,
            'rrf_k': settings.rrf_k,
        },
        'methods': {
            'Dense': 'BGE Dense Retrieval only',
            'Hybrid': 'BGE Dense + BM25 + RRF',
            'Hybrid+Reranker': 'BGE Dense + BM25 + RRF + Cross-Encoder Reranker',
        },
        'latency_protocol': 'local CPU wall clock; models warmed; query cache disabled',
        'runtime_validation': runtime_validation,
    }
    comparisons = calculate_comparisons(results)
    write_results(results, comparisons, args.output_dir, metadata)


if __name__ == '__main__':
    main()
