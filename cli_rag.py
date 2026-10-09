"""CLI client using the exact same services as the web application."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

from rag_app.core.config import Settings
from rag_app.models import DocumentStatus
from rag_app.services import create_services


def main() -> None:
    parser = argparse.ArgumentParser(description='Chinese document RAG CLI')
    parser.add_argument('--file', required=True, help='PDF, TXT, or DOCX path')
    parser.add_argument('--top-k', type=int, default=None)
    args = parser.parse_args()
    source = Path(args.file)
    if not source.is_file():
        parser.error(f'file not found: {source}')
    settings = Settings.from_env()
    if args.top_k is not None:
        settings = replace(
            settings,
            final_top_k=args.top_k,
            rerank_top_n=max(args.top_k, settings.rerank_top_n),
            hybrid_top_k=max(args.top_k, settings.hybrid_top_k),
        )
    services = create_services(settings)
    record = services.documents.submit(source, source.name)
    while record.status == DocumentStatus.INDEXING:
        time.sleep(0.2)
        record = services.documents.get_status(record.doc_id)
    if record.status == DocumentStatus.FAILED:
        raise SystemExit(f'Indexing failed: {record.error}')
    print(f'Indexed {record.chunk_count} chunks. Enter /exit to quit.')
    while True:
        question = input('Q> ').strip()
        if question.lower() in {'/exit', 'exit', 'quit', ':q'}:
            break
        if not question:
            continue
        response = services.rag.chat(question, record.doc_id)
        print(f'\n{response.answer}\n')
        for index, citation in enumerate(response.citations, start=1):
            location = f'page {citation.page}' if citation.page else 'page N/A'
            print(f'[{index}] {citation.filename} · {location} · {citation.chunk_id}')
        print()


if __name__ == '__main__':
    main()
