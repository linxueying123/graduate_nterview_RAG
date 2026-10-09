"""Grounded answer prompt construction."""

from rag_app.models import SearchResult


SYSTEM_PROMPT = """你是中文文档问答助手。只能依据 Sources 中的证据回答。
每个事实后使用 [1]、[2] 形式标注来源编号，不得编造来源。
若证据不足，明确回答“根据当前文档内容无法确定”。回答简洁、准确。"""


def build_context(results: list[SearchResult]) -> str:
    sources: list[str] = []
    for index, result in enumerate(results, start=1):
        page = str(result.chunk.page) if result.chunk.page is not None else 'N/A'
        sources.append(
            f'[Source {index}]\nfile: {result.chunk.filename}\npage: {page}\n'
            f'chunk_id: {result.chunk.chunk_id}\ncontent: {result.chunk.text}'
        )
    return '\n\n'.join(sources)


def answer_messages(question: str, results: list[SearchResult]) -> list[dict[str, str]]:
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': f'问题：{question}\n\nSources:\n{build_context(results)}'},
    ]
