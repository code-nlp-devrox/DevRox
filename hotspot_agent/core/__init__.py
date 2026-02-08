"""
Hotspot Agent Core Components

Shared utilities used by both the indexer and agent:
- Configuration management
- Supabase storage client
- Embedding generation
- Shared data types
"""

from hotspot_agent.core.config import (
    HotspotConfig,
    LANGUAGE_EXTENSIONS,
    EXTENSION_TO_LANGUAGE,
    SKIP_PATTERNS,
    BINARY_EXTENSIONS,
)
from hotspot_agent.core.storage import SupabaseStorage
from hotspot_agent.core.embeddings import (
    EmbeddingGenerator,
    embed_query,
    embed_query_async,
)
from hotspot_agent.core.types import Chunk, SearchResult

__all__ = [
    # Config
    "HotspotConfig",
    "LANGUAGE_EXTENSIONS",
    "EXTENSION_TO_LANGUAGE",
    "SKIP_PATTERNS",
    "BINARY_EXTENSIONS",
    # Storage
    "SupabaseStorage",
    # Embeddings
    "EmbeddingGenerator",
    "embed_query",
    "embed_query_async",
    # Types
    "Chunk",
    "SearchResult",
]
