"""Build the FAISS backend through the shared indexing pipeline."""

import argparse
from dataclasses import replace
from pathlib import Path

from rag_app.core.config import Settings
from rag_app.services import create_services


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Document file or directory')
    parser.add_argument('--out', default='./storage/faiss')
    args = parser.parse_args()
    settings = replace(
        Settings.from_env(),
        vector_store='faiss',
        faiss_dir=Path(args.out),
        async_indexing=False,
    )
    services = create_services(settings)
    source = Path(args.input)
    files = (
        [source]
        if source.is_file()
        else [
            item for item in source.rglob('*')
            if item.suffix.lower() in settings.allowed_extensions
        ]
    )
    for path in files:
        record = services.documents.submit(path, path.name)
        print(f'{path}: {record.status.value}, chunks={record.chunk_count}')


if __name__ == '__main__':
    main()
