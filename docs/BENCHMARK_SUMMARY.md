# Benchmark Summary

## Benchmark Scope

This is a **Local Demo Benchmark** over a purpose-built public Chinese RAG corpus. It verifies the retrieval pipeline implemented in this repository. It is not an industry benchmark, production benchmark, or general RAG benchmark.

## Dataset

- 86 manually reviewed Gold QA
- Difficulty: 27 easy, 30 medium, 29 hard
- Query types: 18 `exact_term`, 4 `number`, 7 `acronym`, 26 `semantic`, 14 `paraphrase`, and 17 `multi_evidence`
- Retrieval-only evaluation; the frozen Gold data and per-query raw results are intentionally not published

## Environment

- Python 3.11.9
- CPU inference
- Embedding: `BAAI/bge-small-zh-v1.5`
- Reranker: `BAAI/bge-reranker-base`
- Vector store: Chroma
- Chunk size / overlap: 300 / 60
- Dense Top-K: 20
- BM25 Top-K: 20
- Hybrid Top-K: 20
- Rerank Top-N: 20
- Evaluation Final Top-K: 10
- RRF k: 60

Online generation defaults to Top-5 evidence. Offline evaluation retains at least Top-10 rankings through `final_top_k=max(10, base_settings.final_top_k)` so Recall@10 can be calculated.

## Results

| Method | Recall@5 | Recall@10 | Hit@5 | MRR | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 0.9942 | 1.0000 | 1.0000 | 0.9767 | 19.34 | 16.82 | 24.21 |
| Hybrid | 0.9942 | 1.0000 | 1.0000 | 0.9661 | 18.87 | 18.14 | 25.02 |
| Hybrid + Reranker | 1.0000 | 1.0000 | 1.0000 | 0.9884 | 2871.68 | 2842.56 | 3525.72 |

Latency is local CPU wall-clock latency after model warm-up with the query cache disabled for method-level comparability.

## Key Findings

- Dense retrieval is already close to the Recall ceiling on this purpose-built corpus, limiting the benchmark's ability to separate additional Hybrid gains.
- Hybrid produces no net aggregate Recall@5 improvement over Dense, and its aggregate MRR is lower. It does, however, improve MRR for the `exact_term` group.
- Within `multi_evidence`, Hybrid improves some queries and lowers others, so its aggregate Recall@5 gain cancels out.
- The Cross-Encoder raises Recall@5 from 0.9942 to 1.0000 and raises MRR from Hybrid's 0.9661 to 0.9884, a relative MRR improvement of about 2.31%.
- Reranking improves `multi_evidence` Recall@5 most clearly and improves MRR for `acronym` and `semantic` groups, while lowering some individual relevant-chunk ranks.
- CPU mean latency rises from about 19 ms to about 2.87 s with reranking. This is a quality-latency trade-off, not evidence that reranking should always be enabled online.

## Limitations

- One purpose-built Chinese corpus and 86 Gold QA
- Retrieval-only ablation; generation quality is outside this benchmark
- CPU-only latency measurement on one local machine
- Not representative of enterprise/private data
- No large-scale or multi-tenant knowledge-base evaluation
- No claim of industry-wide or production performance
- Docker configuration is provided, but Docker runtime validation is pending on another Docker-capable host
