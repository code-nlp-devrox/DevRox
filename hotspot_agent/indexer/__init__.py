"""
Hotspot Agent Indexer

Components for indexing GitHub codebases:
- GitHub repository fetching
- Semantic code chunking
- Embedding generation and storage
- Search functionality
"""

from hotspot_agent.indexer.github_fetcher import GitHubFetcher, FileContent, fetch_repo_async
from hotspot_agent.indexer.chunker import CodeChunker, chunk_files
from hotspot_agent.indexer.indexer import CodebaseIndexer, IndexingResult, index_repo
from hotspot_agent.indexer.search import SearchTools

# Re-export Chunk and SearchResult from core for convenience
from hotspot_agent.core.types import Chunk, SearchResult

__all__ = [
    # GitHub
    "GitHubFetcher",
    "FileContent",
    "fetch_repo_async",
    # Chunking
    "CodeChunker",
    "Chunk",
    "chunk_files",
    # Indexing
    "CodebaseIndexer",
    "IndexingResult",
    "index_repo",
    # Search
    "SearchTools",
    "SearchResult",
]
