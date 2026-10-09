# Graduate Interview RAG

> Engineering-oriented Chinese Document RAG System

## Overview

面向中文 PDF、TXT、DOCX 的单机文档问答系统。主链路覆盖文档解析、段落感知切块、BGE 向量化、Dense + BM25 双路召回、RRF 融合、Cross-Encoder 重排、grounded LLM、结构化 Citation 与 SSE 流式响应。项目重点是可验证的 RAG 工程链路，而不是堆叠未接入的组件。

## Key Features

- PDF / TXT / DOCX 解析与来源 metadata 保留
- 段落感知 chunk、稳定 `doc_id` / `chunk_id`
- BGE Dense Retrieval 与持久化文档向量
- 中文 BM25、RRF Hybrid Retrieval
- 真实 Cross-Encoder Top-N Reranking 与失败降级
- Chroma / FAISS 可切换 Vector Store
- Query Rewrite、可选 Multi-Query、query embedding cache
- Grounded Prompt 与 retrieval metadata Citation
- JSON API、SSE `answer` / `citations` / `done`
- 异步索引状态、pytest、Ruff、CI 与 retrieval evaluation
- Dockerfile / Docker Compose configuration provided（runtime validation pending）

## Architecture

```mermaid
flowchart LR
    subgraph Document Pipeline
        U[Upload PDF/TXT/DOCX] --> P[Parse]
        P --> C[Paragraph-aware Chunk]
        C --> E[BGE Embedding]
        E --> V[(Chroma / FAISS)]
        C --> B[(BM25 Index)]
    end

    subgraph Query Pipeline
        Q[Question + History] --> W[Query Rewrite]
        W --> D[Dense Retrieval]
        W --> S[BM25 Retrieval]
        D --> R[RRF]
        S --> R
        R --> X[Cross-Encoder]
        X --> T[Top-K Evidence]
        T --> L[Grounded LLM]
        L --> A[Answer + Citation + SSE]
    end
```

## Benchmark

本项目完成了一次 `OFFICIAL_LOCAL_BENCHMARK`：在 purpose-built 公开中文 Demo corpus 上，使用 86 条人工审核 Gold QA，对 Dense、Hybrid、Hybrid+Reranker 做 retrieval-only 消融。该结果用于验证本项目检索链路，不是行业、通用 RAG 或生产环境 Benchmark。

环境：Python 3.11.9、CPU、`BAAI/bge-small-zh-v1.5`、`BAAI/bge-reranker-base`、Chroma，chunk size/overlap 为 300/60。

| Method | Recall@5 | Recall@10 | Hit@5 | MRR | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 0.9942 | 1.0000 | 1.0000 | 0.9767 | 19.34 | 16.82 | 24.21 |
| Hybrid | 0.9942 | 1.0000 | 1.0000 | 0.9661 | 18.87 | 18.14 | 25.02 |
| Hybrid + Reranker | 1.0000 | 1.0000 | 1.0000 | 0.9884 | 2871.68 | 2842.56 | 3525.72 |

## Benchmark Findings

- Dense 在当前 Local Demo corpus 上已接近 Recall ceiling。
- Hybrid 对总体 Recall@5 没有净提升，MRR 也没有优于 Dense；但 `exact_term` 分组的 MRR 有局部正向收益。
- `multi_evidence` 中 Hybrid 同时出现改善和下降案例，聚合 Recall@5 收益相互抵消。
- Cross-Encoder 将 Hybrid 的 Recall@5 从 0.9942 提升到 1.0000、MRR 从 0.9661 提升到 0.9884（相对约 +2.31%），但 CPU mean latency 从约 19 ms 增至约 2.87 s。
- Reranker 在 `multi_evidence` 上的 Recall@5 改善最明显，在 `acronym` / `semantic` 上也观察到 MRR 改善；部分 relevant chunk 也会被下调。因此是否开启 Reranker 应结合 query complexity 与 latency budget。

公开、安全的聚合说明见 [Benchmark Summary](docs/BENCHMARK_SUMMARY.md)。

## Quick Start

推荐使用 Python 3.11：

```powershell
git clone <your-clean-release-repository>
cd graduate_nterview_RAG_release
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

打开 `http://127.0.0.1:7860`。未配置有效 `LLM_API_KEY` 时，系统不会用 FakeLLM 冒充真实生成。

CLI 使用相同 service：

```powershell
python cli_rag.py --file .\notes.pdf
```

## Environment Variables

完整非敏感模板见 `.env.example`。API Key 只应在本地 `.env` 或 runtime environment 中注入。

| Variable | Default | Meaning |
|---|---:|---|
| `LLM_API_KEY` | empty | OpenAI-compatible provider key |
| `LLM_BASE_URL` | DashScope compatible endpoint | provider endpoint |
| `LLM_MODEL` | `qwen-turbo` | generation model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | Dense embedding model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-Encoder model |
| `VECTOR_STORE` | `chroma` | `chroma`, `faiss`, or test-only `memory` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | online/default chunk settings |
| `DENSE_TOP_K` / `BM25_TOP_K` | `20` / `20` | first-stage candidates |
| `HYBRID_TOP_K` / `RERANK_TOP_N` | `20` / `20` | fused / reranked candidates |
| `FINAL_TOP_K` | `5` | online evidence count |
| `ENABLE_QUERY_REWRITE` | `true` | conversation query condensation |
| `ENABLE_MULTI_QUERY` | `false` | optional query expansion |

Online generation defaults to Top-5 evidence. Offline evaluation uses `final_top_k=max(10, base_settings.final_top_k)` and retains Top-10 rankings so Recall@10 can be calculated; the online default remains 5.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | component status |
| `POST` | `/api/upload` | upload document and return `doc_id` |
| `GET` | `/api/documents/{doc_id}/status` | `INDEXING` / `READY` / `FAILED` |
| `DELETE` | `/api/documents/{doc_id}` | delete document and index entries |
| `POST` | `/api/chat` | synchronous answer and citations |
| `POST` | `/api/chat/stream` | SSE answer, citations and timings |

## Retrieval Design

1. BGE Bi-Encoder 为文档离线编码，query 在线编码，负责语义召回。
2. 中文 unigram/bigram BM25 补充精确术语、英文缩写、数字与稀有词。
3. RRF 使用 `1 / (k + rank)` 融合排名，避免直接相加不同量纲的 Dense/BM25 原始分数。
4. Cross-Encoder 只对 Hybrid Top-N 做联合判断，避免对全库逐条推理。

## Citation Design

Parser 保存 filename/page/section，chunker 生成稳定 chunk ID，retriever 返回同一 `SearchResult` metadata。Prompt 中的 Sources 与 API Citation 都由检索结果构造，不让 LLM 自己生成文件名、页码或 chunk ID。

## Evaluation

私有人工 Gold 与逐题原始结果位于 Git 忽略目录，不进入公开仓库。公开 `evaluation/sample_corpus.txt` 与 `evaluation/gold_qa.example.jsonl` 只用于验证框架。

正式实验固定 corpus、86 条 Gold QA、Parser、Chunker、Embedding、Vector Store、query 与 Top-K，只改变检索方法。公开聚合结果与限制见 [docs/BENCHMARK_SUMMARY.md](docs/BENCHMARK_SUMMARY.md)。

## Testing

```powershell
python -m pip install -r requirements-ci.txt
python -m pytest -q
python -m ruff check .
python -m compileall -q rag_app evaluation tests
```

当前结果：**26 passed**；Ruff 通过；第一方 `rag_app`、`evaluation`、`tests` compileall 通过。单元/API 测试中的 deterministic fakes 不会被当作真实 retrieval benchmark。

## Docker

Dockerfile and Docker Compose configurations are provided. The current Windows development host cannot run Docker Desktop, so Docker runtime validation is pending and will be completed on another Docker-capable host. Container build, API, volume and restart validation are not claimed as completed.

## Security

- `.env`、私有文档、uploads、storage、日志、cache、模型文件和 `evaluation/private/` 均被忽略。
- 上传接口包含扩展名 allowlist、大小限制、`secure_filename` 与随机存储名。
- Web 仅提供明确的 templates/static 路由，不提供任意项目根目录文件。
- Citation 与错误响应不暴露 Secret；日志不应记录完整 API Key。
- 公开发布使用独立 clean-history repo，不推送旧 Git 历史。

## Limitations

- 单一 purpose-built 中文 Demo corpus，只有 86 条 Gold QA；不代表企业数据或通用 RAG 性能。
- Retrieval-only ablation，不评估 generation quality。
- CPU Reranker mean latency 约 2.87 秒；是否启用需结合效果与延迟预算。
- 单节点设计，未验证百万级知识库，也未实现企业级认证、RBAC 或多租户权限执行。
- 无 OCR、rate limiting、magic-byte 校验与恶意文件扫描。
- task registry 为进程内状态；BM25 可从持久化 Vector Store 重建。
- Docker runtime validation pending on another host.
- Upstream attribution/license confirmation remains pending.

## License

License status is pending while the original upstream attribution/license is being confirmed. No MIT, Apache, GPL, or other open-source license is declared. See `UPSTREAM_LICENSE_NOTICE.md`.
