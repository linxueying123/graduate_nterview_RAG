"""Paragraph-aware chunking that preserves source metadata."""

import re

from rag_app.models import Chunk, DocumentBlock


class ParagraphChunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 100) -> None:
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive')
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError('overlap must satisfy 0 <= overlap < chunk_size')
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, blocks: list[DocumentBlock], doc_id: str, filename: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        for block in blocks:
            for text in self._split(block.text):
                cleaned = text.strip()
                if not cleaned:
                    continue
                position = len(chunks)
                chunks.append(Chunk(
                    chunk_id=f'{doc_id}:{position:05d}',
                    doc_id=doc_id,
                    filename=filename,
                    text=cleaned,
                    page=block.page,
                    section=block.section,
                    position=position,
                ))
        return chunks

    def _split(self, text: str) -> list[str]:
        normalized = re.sub(r'\r\n?', '\n', text).strip()
        if not normalized:
            return []
        paragraphs = [item.strip() for item in re.split(r'\n{2,}', normalized) if item.strip()]
        output: list[str] = []
        current = ''
        for paragraph in paragraphs:
            if len(paragraph) > self.chunk_size:
                if current:
                    output.append(current)
                    current = ''
                output.extend(self._windows(paragraph))
                continue
            candidate = f'{current}\n\n{paragraph}' if current else paragraph
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                output.append(current)
                prefix = current[-self.overlap:] if self.overlap else ''
                candidate = f'{prefix}\n\n{paragraph}'.strip() if prefix else paragraph
                if len(candidate) <= self.chunk_size:
                    current = candidate
                else:
                    output.extend(self._windows(candidate))
                    current = ''
        if current:
            output.append(current)
        return output

    def _windows(self, text: str) -> list[str]:
        step = self.chunk_size - self.overlap
        return [text[start:start + self.chunk_size] for start in range(0, len(text), step)
                if text[start:start + self.chunk_size].strip()]
