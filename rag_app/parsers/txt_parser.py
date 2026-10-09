"""Plain-text parser with common Chinese encoding fallbacks."""

import re
from pathlib import Path

from rag_app.core.errors import DocumentParseError
from rag_app.models import DocumentBlock


class TXTParser:
    encodings = ('utf-8', 'utf-8-sig', 'gb18030', 'gbk')

    def parse(self, path: Path) -> list[DocumentBlock]:
        text: str | None = None
        for encoding in self.encodings:
            try:
                text = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
            except OSError as exc:
                raise DocumentParseError(f'TXT 读取失败：{path.name}') from exc
        if text is None:
            raise DocumentParseError(f'无法识别 TXT 编码：{path.name}')

        blocks: list[DocumentBlock] = []
        line_number = 1
        for value in re.split(r'\n\s*\n', text.replace('\r\n', '\n').replace('\r', '\n')):
            stripped = value.strip()
            if stripped:
                blocks.append(DocumentBlock(
                    text=stripped,
                    source=path.name,
                    line_start=line_number,
                    block_index=len(blocks),
                ))
            line_number += value.count('\n') + 2
        if not blocks:
            raise DocumentParseError('TXT 文档为空。')
        return blocks
