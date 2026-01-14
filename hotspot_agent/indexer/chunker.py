"""
Code chunking with semantic awareness for Hotspot Agent.

Implements intelligent chunking that respects code structure:
- Small files (<=500 lines) are stored whole
- Large files are chunked at semantic boundaries (class/function definitions)
- Chunks have configurable overlap for context preservation
"""

import re
import logging
from typing import Optional

from hotspot_agent.core.config import HotspotConfig
from hotspot_agent.core.types import Chunk

logger = logging.getLogger(__name__)


class CodeChunker:
    """
    Chunks code files with semantic awareness.

    Files <=500 lines are stored whole. Larger files are chunked
    at semantic boundaries (class/function definitions) with overlap.
    """

    # Regex patterns for semantic breaks in different languages
    SEMANTIC_BREAKS = {
        "python": [
            r"^class \w+",
            r"^def \w+",
            r"^async def \w+",
            r"^@\w+",  # Decorators often start new logical blocks
        ],
        "typescript": [
            r"^export ",
            r"^function \w+",
            r"^async function \w+",
            r"^class \w+",
            r"^interface \w+",
            r"^type \w+ =",
            r"^const \w+ = \(",  # Arrow functions
            r"^const \w+ = async \(",
        ],
        "javascript": [
            r"^export ",
            r"^function \w+",
            r"^async function \w+",
            r"^class \w+",
            r"^const \w+ = \(",  # Arrow functions
            r"^const \w+ = async \(",
            r"^module\.exports",
        ],
        "go": [
            r"^func ",
            r"^type \w+ struct",
            r"^type \w+ interface",
            r"^var \(",  # Variable blocks
            r"^const \(",  # Constant blocks
        ],
        "ruby": [
            r"^class ",
            r"^module ",
            r"^def ",
            r"^private$",
            r"^protected$",
            r"^public$",
        ],
        "java": [
            r"^public class ",
            r"^private class ",
            r"^protected class ",
            r"^class ",
            r"^public interface ",
            r"^interface ",
            r"^public \w+ \w+\(",  # Method definitions
            r"^private \w+ \w+\(",
            r"^protected \w+ \w+\(",
        ],
        "rust": [
            r"^fn ",
            r"^pub fn ",
            r"^async fn ",
            r"^pub async fn ",
            r"^struct ",
            r"^pub struct ",
            r"^enum ",
            r"^pub enum ",
            r"^impl ",
            r"^trait ",
            r"^pub trait ",
            r"^mod ",
            r"^pub mod ",
        ],
        "cpp": [
            r"^class ",
            r"^struct ",
            r"^namespace ",
            r"^\w+ \w+::\w+\(",  # Method definitions
            r"^void \w+\(",
            r"^int \w+\(",
            r"^bool \w+\(",
        ],
        "csharp": [
            r"^public class ",
            r"^private class ",
            r"^internal class ",
            r"^class ",
            r"^interface ",
            r"^namespace ",
            r"^public \w+ \w+\(",
            r"^private \w+ \w+\(",
        ],
        "default": [
            r"^class ",
            r"^def ",
            r"^function ",
            r"^export ",
            r"^public ",
            r"^private ",
        ],
    }

    def __init__(self, config: Optional[HotspotConfig] = None):
        """
        Initialize the chunker.

        Args:
            config: Hotspot configuration (uses defaults if not provided)
        """
        self.config = config or HotspotConfig()
        self.whole_file_threshold = self.config.whole_file_threshold
        self.max_chunk_size = self.config.max_chunk_size
        self.chunk_overlap = self.config.chunk_overlap

    def chunk_file(
        self,
        file_path: str,
        content: str,
        language: Optional[str] = None,
    ) -> list[Chunk]:
        """
        Chunk a file based on its size and structure.

        Args:
            file_path: Path to the file
            content: File content
            language: Programming language (for semantic chunking)

        Returns:
            List of Chunk objects
        """
        lines = content.split("\n")
        total_lines = len(lines)

        # Small files: store whole
        if total_lines <= self.whole_file_threshold:
            return [
                Chunk(
                    file_path=file_path,
                    content=content,
                    line_start=1,
                    line_end=total_lines,
                    chunk_type="whole_file",
                    language=language,
                )
            ]

        # Large files: chunk at semantic breaks
        break_points = self._find_semantic_breaks(lines, language)
        break_points = sorted(set([0] + break_points + [total_lines]))

        chunks = []
        chunk_start = 0

        while chunk_start < total_lines:
            chunk_end = self._find_chunk_end(chunk_start, break_points, total_lines)

            chunk_content = "\n".join(lines[chunk_start:chunk_end])

            chunks.append(
                Chunk(
                    file_path=file_path,
                    content=chunk_content,
                    line_start=chunk_start + 1,  # 1-indexed
                    line_end=chunk_end,
                    chunk_type="semantic_chunk",
                    language=language,
                )
            )

            # Move to next chunk with overlap
            chunk_start = chunk_end - self.chunk_overlap
            if chunk_start >= total_lines - self.chunk_overlap:
                break

        logger.debug(
            f"Chunked {file_path}: {total_lines} lines -> {len(chunks)} chunks"
        )
        return chunks

    def _find_semantic_breaks(
        self,
        lines: list[str],
        language: Optional[str],
    ) -> list[int]:
        """
        Find semantic break points in the code.

        Args:
            lines: List of code lines
            language: Programming language

        Returns:
            List of line indices where semantic breaks occur
        """
        patterns = self.SEMANTIC_BREAKS.get(
            language or "default",
            self.SEMANTIC_BREAKS["default"],
        )

        breaks = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            for pattern in patterns:
                if re.match(pattern, stripped):
                    breaks.append(i)
                    break

        return breaks

    def _find_chunk_end(
        self,
        start: int,
        break_points: list[int],
        total_lines: int,
    ) -> int:
        """
        Find the optimal end point for a chunk.

        Tries to end at a semantic break point near the target size,
        but not exceeding max_chunk_size.

        Args:
            start: Starting line index
            break_points: List of semantic break points
            total_lines: Total number of lines in file

        Returns:
            Line index to end the chunk at
        """
        target = start + 400  # Target ~400 lines per chunk
        max_end = min(start + self.max_chunk_size, total_lines)

        # Find valid break points (after min distance, before max)
        min_chunk = start + 100  # At least 100 lines per chunk
        valid_breaks = [
            bp for bp in break_points
            if min_chunk < bp <= max_end
        ]

        if valid_breaks:
            # Choose the break point closest to target
            return min(valid_breaks, key=lambda x: abs(x - target))

        # No good break points, just use max
        return max_end

    def estimate_tokens(self, text: str) -> int:
        """
        Rough estimate of token count for a text.

        Uses a simple heuristic: ~4 characters per token for code.

        Args:
            text: Text to estimate tokens for

        Returns:
            Estimated token count
        """
        return len(text) // 4


def chunk_files(
    files: list[tuple[str, str, Optional[str]]],
    config: Optional[HotspotConfig] = None,
) -> list[Chunk]:
    """
    Chunk multiple files.

    Args:
        files: List of (path, content, language) tuples
        config: Hotspot configuration

    Returns:
        List of all chunks from all files
    """
    chunker = CodeChunker(config)
    all_chunks = []

    for path, content, language in files:
        chunks = chunker.chunk_file(path, content, language)
        all_chunks.extend(chunks)

    logger.info(f"Chunked {len(files)} files into {len(all_chunks)} chunks")
    return all_chunks
