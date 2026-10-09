"""Extension-based parser selection with a uniform result type."""

from pathlib import Path

from rag_app.core.errors import UnsupportedFileTypeError
from rag_app.models import DocumentBlock
from rag_app.parsers.docx_parser import DOCXParser
from rag_app.parsers.pdf_parser import PDFParser
from rag_app.parsers.txt_parser import TXTParser


class DocumentParser:
    def __init__(self) -> None:
        self._parsers = {'.pdf': PDFParser(), '.txt': TXTParser(), '.docx': DOCXParser()}

    def parse(self, path: str | Path) -> list[DocumentBlock]:
        source_path = Path(path)
        parser = self._parsers.get(source_path.suffix.lower())
        if parser is None:
            raise UnsupportedFileTypeError(f'不支持的文件类型：{source_path.suffix or "无扩展名"}')
        return parser.parse(source_path)


def parse_document(path: str | Path) -> list[DocumentBlock]:
    return DocumentParser().parse(path)
