# Gold QA Construction Guide

## Purpose

Gold QA 用于比较 Dense、Hybrid、Hybrid+Reranker，必须由人工核对问题、参考答案和相关 chunk。LLM 可以辅助产生候选，但 `reviewed=false` 的候选绝不能进入正式 benchmark。

## Schema

每行一个 JSON 对象，字段见 `gold_template.jsonl`：

- `id`：稳定且唯一，例如 `q001`。
- `question`：只依赖目标 corpus 可回答的问题。
- `reference_answer`：人工依据原文核对的简洁答案。
- `relevant_chunk_ids`：至少一个真正包含证据的 chunk ID；多证据题应完整标注。
- `source_filename` / `source_page`：人工溯源信息；TXT/DOCX 无页码时允许 `null`。
- `difficulty`：`easy` / `medium` / `hard`。
- `query_type`：`semantic`、`exact_term`、`acronym`、`number`、`multi_evidence`、`paraphrase`、`follow_up`。
- `reviewed`：只有人工完成全部检查后才能改为 `true`。

## Human Review Workflow

1. 将私有 corpus 和候选 QA 放在 `evaluation/private/`，该目录被 Git 忽略。
2. 固定 corpus、chunk size/overlap、embedding model 和 vector store，再记录 chunk IDs。
3. 逐条核对问题是否明确、答案是否完全由来源支持、所有相关 chunk 是否标全。
4. 排除重复问题、无法回答问题、依赖外部常识的问题以及答案泄漏问题。
5. 设置 difficulty/query_type，并填写 reviewer notes；确认后将 `reviewed` 改为 `true`。
6. 运行校验和统计：

```bash
python -m evaluation.gold_builder \
  --input evaluation/private/gold_candidates.jsonl \
  --reviewed-output evaluation/private/gold_reviewed.jsonl \
  --stats-output evaluation/private/GOLD_DATASET_STATS.md \
  --review-csv evaluation/private/GOLD_REVIEW.csv
```

7. reviewed QA 少于 50 时状态只能是 `PRELIMINARY`；达到 50 后才是 `OFFICIAL_LOCAL_BENCHMARK`。

## Project Status

公开 `gold_qa.example.jsonl` 只有 6 条 reviewed QA，状态仍是 `PRELIMINARY`，用途是验证 schema 与 runner。项目另以公开 Demo corpus 完成了 86 条人工审核 Gold QA 的 `OFFICIAL_LOCAL_BENCHMARK`；冻结 Gold、审核表和逐题 raw results 保持在 Git 忽略的 private 目录，不随公开仓库发布。公开仓库只提供聚合指标与限制说明，见 `docs/BENCHMARK_SUMMARY.md`。

## Recommended Distribution

- 20% exact term / keyword
- 30% semantic paraphrase
- 15% acronym / entity / number
- 20% multi-evidence / hard
- 15% conversational / follow-up

easy、medium、hard 应尽可能均衡。不要为了让某种检索方法获胜而修改 Gold 标注。

## Privacy

公开仓库只保留 `sample_corpus.txt` 和 `gold_qa.example.jsonl`。私人原文、候选、review CSV、正式 Gold 和逐题结果只能保存在 `evaluation/private/`。公开 README 可以展示真实运行后的聚合指标，但不得泄漏原文。
