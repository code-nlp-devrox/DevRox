"""
Shared data types for Hotspot Agent.

Contains dataclasses used across multiple modules.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Chunk:
    """Represents a code chunk."""
    file_path: str
    content: str
    line_start: int
    line_end: int
    chunk_type: str  # 'whole_file' | 'semantic_chunk'
    language: Optional[str] = None


@dataclass
class SearchResult:
    """Represents a search result."""
    id: str
    file_path: str
    content: str
    line_start: int
    line_end: int
    language: Optional[str]
    score: Optional[float] = None  # similarity or rank

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "file_path": self.file_path,
            "content": self.content,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "language": self.language,
            "score": self.score,
        }
