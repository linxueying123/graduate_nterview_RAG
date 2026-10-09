"""DOCX parser retaining paragraph and heading information."""

from pathlib import Path

from rag_app.core.errors import DocumentParseError
from rag_app.models import DocumentBlock


class DOCXParser:
    def parse(self, path: Path) -> list[DocumentBlock]:
        try:
            from docx import Document

            document = Document(path)
            blocks: list[DocumentBlock] = []
            heading: str | None = None
            for paragraph_index, paragraph in enumerate(document.paragraphs):
                text = paragraph.text.strip()
                if not text:
                    continue
                style_name = paragraph.style.name if paragraph.style else ''
                if style_name.lower().startswith('heading'):
                    heading = text
                blocks.append(DocumentBlock(
                    text=text,
                    source=path.name,
                    section=heading,
                    paragraph_index=paragraph_index,
                    block_index=len(blocks),
                ))
            if not blocks:
                raise DocumentParseError('DOCX 文档为空。')
            return blocks
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(f'DOCX 解析失败：{path.name}') from exc
