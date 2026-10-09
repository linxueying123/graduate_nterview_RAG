"""Conversation condensation and optional multi-query generation."""

import logging

from rag_app.llm.client import LLMClient


logger = logging.getLogger(__name__)


class QueryRewriter:
    def __init__(self, llm: LLMClient, enabled: bool = True, max_turns: int = 6) -> None:
        self.llm = llm
        self.enabled = enabled
        self.max_turns = max_turns

    def rewrite(self, query: str, history: list[dict[str, str]] | None) -> str:
        if not self.enabled or not history or not self.llm.configured:
            return query
        recent = history[-self.max_turns * 2:]
        conversation = '\n'.join(f"{item.get('role', 'user')}: {item.get('content', '')}"
                                 for item in recent)
        messages = [
            {'role': 'system', 'content': '将追问改写为可独立检索的问题。只输出改写后的问题，不回答。'},
            {'role': 'user', 'content': f'对话：\n{conversation}\n\n追问：{query}'},
        ]
        try:
            rewritten = self.llm.complete(messages, temperature=0.0).strip()
            return rewritten or query
        except Exception as exc:
            logger.warning('query_rewrite_failed error=%s', type(exc).__name__)
            return query

    def expand(self, query: str, count: int = 3) -> list[str]:
        if not self.llm.configured:
            return [query]
        messages = [
            {'role': 'system', 'content': f'生成 {count} 个语义等价的中文检索查询，每行一个，不编号。'},
            {'role': 'user', 'content': query},
        ]
        try:
            generated = [line.strip('- 1234567890.').strip()
                         for line in self.llm.complete(messages, temperature=0.2).splitlines()]
            return list(dict.fromkeys([query] + [item for item in generated if item]))[:count + 1]
        except Exception as exc:
            logger.warning('multi_query_failed error=%s', type(exc).__name__)
            return [query]
