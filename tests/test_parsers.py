from pathlib import Path

import fitz
from docx import Document

from rag_app.parsers import DocumentParser


def test_txt_parser_utf8_metadata(tmp_path: Path):
    path = tmp_path / 'notes.txt'
    path.write_text('第一段\n\n第二段', encoding='utf-8')
    blocks = DocumentParser().parse(path)
    assert [block.text for block in blocks] == ['第一段', '第二段']
    assert blocks[0].line_start == 1
    assert blocks[1].source == 'notes.txt'


def test_txt_parser_gbk_fallback(tmp_path: Path):
    path = tmp_path / 'gbk.txt'
    path.write_bytes('中文编码'.encode('gbk'))
    assert DocumentParser().parse(path)[0].text == '中文编码'


def test_pdf_parser_keeps_page(tmp_path: Path):
    path = tmp_path / 'sample.pdf'
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), 'retrieval augmented generation')
    document.save(path)
    document.close()
    blocks = DocumentParser().parse(path)
    assert blocks[0].page == 1
    assert blocks[0].source == 'sample.pdf'


def test_docx_parser_keeps_heading_and_paragraph_index(tmp_path: Path):
    path = tmp_path / 'sample.docx'
    document = Document()
    document.add_heading('Architecture', level=1)
    document.add_paragraph('Dense plus sparse retrieval.')
    document.save(path)
    blocks = DocumentParser().parse(path)
    assert blocks[-1].section == 'Architecture'
    assert blocks[-1].paragraph_index == 1
