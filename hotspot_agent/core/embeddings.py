"""
Embedding generation for Hotspot Agent.

Uses OpenAI's text-embedding-3-small model to generate embeddings
for code chunks, enabling semantic search.
"""

import asyncio
import logging
from typing import Optional

from openai import OpenAI, AsyncOpenAI

from hotspot_agent.core.config import HotspotConfig
from hotspot_agent.core.types import Chunk

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates embeddings for code chunks using OpenAI.

    Uses text-embedding-3-small by default (1536 dimensions).
    """

    def __init__(self, config: Optional[HotspotConfig] = None):
        """
        Initialize the embedding generator.

        Args:
            config: Hotspot configuration
        """
        self.config = config or HotspotConfig.from_env()
        self._client = OpenAI(api_key=self.config.openai_api_key)
        self._async_client: Optional[AsyncOpenAI] = None

    @property
    def async_client(self) -> AsyncOpenAI:
        """Lazy initialization of async client."""
        if self._async_client is None:
            self._async_client = AsyncOpenAI(api_key=self.config.openai_api_key)
        return self._async_client

    def _prepare_text(self, chunk: Chunk) -> str:
        """
        Prepare text for embedding.

        Prepends file path and language context for better retrieval.

        Args:
            chunk: Code chunk to prepare

        Returns:
            Prepared text for embedding
        """
        parts = []

        # Add file context
        if chunk.language:
            parts.append(f"[{chunk.language}]")

        parts.append(f"File: {chunk.file_path}")

        if chunk.chunk_type == "semantic_chunk":
            parts.append(f"Lines {chunk.line_start}-{chunk.line_end}")

        parts.append("")  # Empty line before content
        parts.append(chunk.content)

        return "\n".join(parts)

    def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector (list of floats)
        """
        # Truncate if too long (max ~8k tokens for embedding model)
        max_chars = 30000  # ~7.5k tokens at 4 chars/token
        if len(text) > max_chars:
            text = text[:max_chars]

        response = self._client.embeddings.create(
            model=self.config.embedding_model,
            input=text,
        )
        return response.data[0].embedding

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for multiple texts in a batch.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        # Truncate texts
        max_chars = 30000
        truncated = [t[:max_chars] if len(t) > max_chars else t for t in texts]

        response = self._client.embeddings.create(
            model=self.config.embedding_model,
            input=truncated,
        )

        # Sort by index to maintain order
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [d.embedding for d in sorted_data]

    def embed_chunk(self, chunk: Chunk) -> list[float]:
        """
        Generate embedding for a code chunk.

        Args:
            chunk: Code chunk to embed

        Returns:
            Embedding vector
        """
        text = self._prepare_text(chunk)
        return self.embed_text(text)

    def embed_chunks(
        self,
        chunks: list[Chunk],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple chunks.

        Processes in batches for efficiency.

        Args:
            chunks: List of chunks to embed
            batch_size: Batch size (default from config)
            show_progress: Whether to log progress

        Returns:
            List of embedding vectors
        """
        batch_size = batch_size or self.config.embedding_batch_size
        texts = [self._prepare_text(c) for c in chunks]

        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_num = i // batch_size + 1

            if show_progress:
                logger.info(f"Embedding batch {batch_num}/{total_batches}")

            embeddings = self.embed_texts(batch)
            all_embeddings.extend(embeddings)

        return all_embeddings

    async def embed_text_async(self, text: str) -> list[float]:
        """
        Async version of embed_text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        max_chars = 30000
        if len(text) > max_chars:
            text = text[:max_chars]

        response = await self.async_client.embeddings.create(
            model=self.config.embedding_model,
            input=text,
        )
        return response.data[0].embedding

    async def embed_texts_async(self, texts: list[str]) -> list[list[float]]:
        """
        Async version of embed_texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        max_chars = 30000
        truncated = [t[:max_chars] if len(t) > max_chars else t for t in texts]

        response = await self.async_client.embeddings.create(
            model=self.config.embedding_model,
            input=truncated,
        )

        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [d.embedding for d in sorted_data]

    async def embed_chunks_async(
        self,
        chunks: list[Chunk],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
    ) -> list[list[float]]:
        """
        Async version of embed_chunks.

        Args:
            chunks: List of chunks to embed
            batch_size: Batch size
            show_progress: Whether to log progress

        Returns:
            List of embedding vectors
        """
        batch_size = batch_size or self.config.embedding_batch_size
        texts = [self._prepare_text(c) for c in chunks]

        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_num = i // batch_size + 1

            if show_progress:
                logger.info(f"Embedding batch {batch_num}/{total_batches}")

            embeddings = await self.embed_texts_async(batch)
            all_embeddings.extend(embeddings)

        return all_embeddings


def embed_query(query: str, config: Optional[HotspotConfig] = None) -> list[float]:
    """
    Embed a search query.

    Convenience function for embedding queries without chunk context.

    Args:
        query: Search query text
        config: Hotspot configuration

    Returns:
        Embedding vector
    """
    config = config or HotspotConfig.from_env()
    generator = EmbeddingGenerator(config)
    return generator.embed_text(query)


async def embed_query_async(
    query: str,
    config: Optional[HotspotConfig] = None,
) -> list[float]:
    """
    Async version of embed_query.

    Args:
        query: Search query text
        config: Hotspot configuration

    Returns:
        Embedding vector
    """
    config = config or HotspotConfig.from_env()
    generator = EmbeddingGenerator(config)
    return await generator.embed_text_async(query)
