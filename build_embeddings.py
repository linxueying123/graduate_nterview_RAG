"""Batch-index documents using the shared document service."""

import argparse
from dataclasses import replace
from pathlib import Path

from rag_app.core.config import Settings
from rag_app.services import create_services


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', nargs='+', help='PDF/TXT/DOCX files or directories')
    args = parser.parse_args()
    settings = replace(Settings.from_env(), async_indexing=False)
    services = create_services(settings)
    files: list[Path] = []
    for value in args.inputs:
        path = Path(value)
        if path.is_dir():
            files.extend(
                item for item in path.rglob('*')
                if item.suffix.lower() in settings.allowed_extensions
            )
        else:
            files.append(path)
    for path in files:
        record = services.documents.submit(path, path.name)
        print(f'{path}: {record.status.value}, chunks={record.chunk_count}')


if __name__ == '__main__':
    main()
