"""Parser protocol shared by supported document formats."""

from pathlib import Path
from typing import Protocol

from rag_app.models import DocumentBlock


class Parser(Protocol):
    def parse(self, path: Path) -> list[DocumentBlock]:
        """Parse one file into source-aware blocks."""
