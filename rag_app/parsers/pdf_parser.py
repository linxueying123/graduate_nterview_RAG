"""PDF parsing with page metadata using PyMuPDF."""

from pathlib import Path

from rag_app.core.errors import DocumentParseError
from rag_app.models import DocumentBlock


class PDFParser:
    def parse(self, path: Path) -> list[DocumentBlock]:
        try:
            import fitz

            blocks: list[DocumentBlock] = []
            with fitz.open(path) as document:
                for page_number, page in enumerate(document, start=1):
                    text = page.get_text('text').strip()
                    if text:
                        blocks.append(DocumentBlock(
                            text=text,
                            source=path.name,
                            page=page_number,
                            block_index=len(blocks),
                        ))
            if not blocks:
                raise DocumentParseError('PDF 中未提取到文本；扫描件需要先执行 OCR。')
            return blocks
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(f'PDF 解析失败：{path.name}') from exc
