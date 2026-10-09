from rag_app.chunking import ParagraphChunker
from rag_app.models import DocumentBlock


def test_chunk_size_overlap_and_metadata():
    chunker = ParagraphChunker(chunk_size=20, overlap=5)
    blocks = [DocumentBlock(text='甲' * 45, source='a.pdf', page=3)]
    chunks = chunker.chunk(blocks, 'doc', 'a.pdf')
    assert all(0 < len(chunk.text) <= 20 for chunk in chunks)
    assert chunks[0].text[-5:] == chunks[1].text[:5]
    assert chunks[0].page == 3
    assert chunks[0].chunk_id == 'doc:00000'
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_empty_document_returns_no_chunks():
    assert ParagraphChunker().chunk([], 'doc', 'empty.txt') == []


def test_invalid_overlap_rejected():
    try:
        ParagraphChunker(chunk_size=10, overlap=10)
    except ValueError:
        return
    raise AssertionError('Expected ValueError')
