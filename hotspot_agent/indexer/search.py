"""
Search tools for Hotspot Agent.

Provides multiple search methods:
- Semantic search (vector similarity)
- Keyword search (BM25 full-text)
- Grep search (regex patterns)
- File navigation (list, tree, read)
"""

import logging
from typing import Optional

from supabase import create_client, Client

from hotspot_agent.core.config import HotspotConfig
from hotspot_agent.core.embeddings import embed_query, embed_query_async
from hotspot_agent.core.types import SearchResult

logger = logging.getLogger(__name__)


class SearchTools:
    """
    Search tools for AI agent codebase exploration.

    Provides:
    - semantic_search: Search by meaning/concepts
    - keyword_search: Search by keywords (BM25)
    - grep: Search by regex pattern
    - read_file: Read file content
    - list_files: List files in directory
    - get_file_tree: Get directory structure
    """

    def __init__(
        self,
        project_id: str,
        config: Optional[HotspotConfig] = None,
    ):
        """
        Initialize search tools.

        Args:
            project_id: Project UUID
            config: Hotspot configuration
        """
        self.project_id = project_id
        self.config = config or HotspotConfig.from_env()
        self._client: Optional[Client] = None

    @property
    def client(self) -> Client:
        """Lazy initialization of Supabase client."""
        if self._client is None:
            self._client = create_client(
                self.config.supabase_url,
                self.config.supabase_service_key,
            )
        return self._client

    def semantic_search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[SearchResult]:
        """
        Search code by meaning/concepts using vector similarity.

        Args:
            query: Natural language query
            limit: Maximum results to return

        Returns:
            List of SearchResult objects
        """
        # Generate embedding for query
        embedding = embed_query(query, self.config)

        # Call Supabase RPC function
        result = self.client.rpc("search_semantic", {
            "p_project_id": self.project_id,
            "query_embedding": embedding,
            "match_count": limit,
        }).execute()

        return [
            SearchResult(
                id=r["id"],
                file_path=r["file_path"],
                content=r["content"],
                line_start=r["line_start"],
                line_end=r["line_end"],
                language=r.get("language"),
                score=r.get("similarity"),
            )
            for r in result.data
        ]

    async def semantic_search_async(
        self,
        query: str,
        limit: int = 10,
    ) -> list[SearchResult]:
        """
        Async version of semantic_search.

        Args:
            query: Natural language query
            limit: Maximum results to return

        Returns:
            List of SearchResult objects
        """
        embedding = await embed_query_async(query, self.config)

        result = self.client.rpc("search_semantic", {
            "p_project_id": self.project_id,
            "query_embedding": embedding,
            "match_count": limit,
        }).execute()

        return [
            SearchResult(
                id=r["id"],
                file_path=r["file_path"],
                content=r["content"],
                line_start=r["line_start"],
                line_end=r["line_end"],
                language=r.get("language"),
                score=r.get("similarity"),
            )
            for r in result.data
        ]

    def keyword_search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[SearchResult]:
        """
        Search code by keywords using BM25 full-text search.

        Args:
            query: Keywords to search for
            limit: Maximum results to return

        Returns:
            List of SearchResult objects
        """
        result = self.client.rpc("search_keyword", {
            "p_project_id": self.project_id,
            "query": query,
            "match_count": limit,
        }).execute()

        return [
            SearchResult(
                id=r["id"],
                file_path=r["file_path"],
                content=r["content"],
                line_start=r["line_start"],
                line_end=r["line_end"],
                language=r.get("language"),
                score=r.get("rank"),
            )
            for r in result.data
        ]

    def grep(
        self,
        pattern: str,
        file_pattern: str = "%",
        limit: int = 50,
        offset: int = 0,
    ) -> list[SearchResult]:
        """
        Search code by regex pattern.

        Args:
            pattern: Regex pattern to match
            file_pattern: SQL LIKE pattern for file paths
            limit: Maximum results to return
            offset: Result offset for pagination

        Returns:
            List of SearchResult objects
        """
        result = self.client.rpc("search_grep", {
            "p_project_id": self.project_id,
            "pattern": pattern,
            "file_pattern": file_pattern,
            "match_count": limit,
            "p_offset": offset,
        }).execute()

        return [
            SearchResult(
                id=r["id"],
                file_path=r["file_path"],
                content=r["content"],
                line_start=r["line_start"],
                line_end=r["line_end"],
                language=r.get("language"),
            )
            for r in result.data
        ]

    def read_file(self, file_path: str) -> Optional[dict]:
        """
        Read complete file content.

        Reconstructs file from chunks.

        Args:
            file_path: Path to the file

        Returns:
            Dict with file_path and content, or None if not found
        """
        result = self.client.table("code_chunks").select(
            "content", "line_start", "line_end", "chunk_type"
        ).eq("project_id", self.project_id).eq(
            "file_path", file_path
        ).order("line_start").execute()

        if not result.data:
            return None

        # For whole files, just return the content
        if len(result.data) == 1 and result.data[0]["chunk_type"] == "whole_file":
            return {
                "file_path": file_path,
                "content": result.data[0]["content"],
            }

        # For chunked files, reconstruct content
        # (Note: there may be overlaps, need to handle carefully)
        chunks = result.data
        lines = []
        last_end = 0

        for chunk in chunks:
            chunk_lines = chunk["content"].split("\n")
            start = chunk["line_start"]

            # If this chunk overlaps with previous, skip overlapping lines
            if start <= last_end and lines:
                skip = last_end - start + 1
                chunk_lines = chunk_lines[skip:]

            lines.extend(chunk_lines)
            last_end = chunk["line_end"]

        return {
            "file_path": file_path,
            "content": "\n".join(lines),
        }

    def list_files(
        self,
        directory: Optional[str] = None,
    ) -> list[dict]:
        """
        List files in the codebase.

        Args:
            directory: Optional directory prefix to filter

        Returns:
            List of dicts with file_path, language, chunk_count
        """
        result = self.client.rpc("list_project_files", {
            "p_project_id": self.project_id,
            "directory_prefix": directory,
        }).execute()

        return result.data

    def get_file_tree(self, max_depth: int = 3) -> dict:
        """
        Get directory structure as a tree.

        Args:
            max_depth: Maximum depth to include

        Returns:
            Nested dict representing directory structure
        """
        files_result = self.list_files()
        file_paths = [f["file_path"] for f in files_result]

        tree = {}
        for path in file_paths:
            parts = path.split("/")[:max_depth + 1]
            current = tree

            for i, part in enumerate(parts):
                if i == len(parts) - 1:
                    # Leaf node (file)
                    current[part] = None
                else:
                    # Directory
                    if part not in current:
                        current[part] = {}
                    current = current[part]

        return tree

    def get_file_stats(self) -> dict:
        """
        Get statistics about the indexed codebase.

        Returns:
            Dict with file counts, language breakdown, etc.
        """
        files_result = self.list_files()

        total_files = len(files_result)
        total_chunks = sum(f.get("chunk_count", 0) for f in files_result)

        # Language breakdown
        languages = {}
        for f in files_result:
            lang = f.get("language") or "other"
            languages[lang] = languages.get(lang, 0) + 1

        return {
            "total_files": total_files,
            "total_chunks": total_chunks,
            "languages": languages,
        }

    @property
    def tool_schemas(self) -> list[dict]:
        """
        Get tool schemas for LLM function calling.

        Returns:
            List of tool schema dicts
        """
        return [
            {
                "name": "semantic_search",
                "description": "Search code by meaning/concepts using vector similarity. "
                             "Use this when searching for implementations of ideas, "
                             "similar code patterns, or conceptually related code.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language description of what to search for",
                        },
                        "limit": {
                            "type": "integer",
                            "default": 10,
                            "description": "Maximum number of results",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "keyword_search",
                "description": "Search code by exact keywords using full-text search. "
                             "Use this when searching for specific identifiers, "
                             "function names, or exact terms.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Keywords to search for",
                        },
                        "limit": {
                            "type": "integer",
                            "default": 10,
                            "description": "Maximum number of results",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "grep",
                "description": "Search code by regex pattern. "
                             "Use this for pattern matching, finding definitions, "
                             "or structural code patterns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Regex pattern to match",
                        },
                        "file_pattern": {
                            "type": "string",
                            "default": "%",
                            "description": "SQL LIKE pattern for file paths (e.g., '%.py' for Python files)",
                        },
                    },
                    "required": ["pattern"],
                },
            },
            {
                "name": "read_file",
                "description": "Read the complete content of a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to read",
                        },
                    },
                    "required": ["file_path"],
                },
            },
            {
                "name": "list_files",
                "description": "List files in the codebase, optionally filtered by directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "directory": {
                            "type": "string",
                            "description": "Directory prefix to filter (e.g., 'src/')",
                        },
                    },
                },
            },
            {
                "name": "get_file_tree",
                "description": "Get the directory structure of the codebase as a tree.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "max_depth": {
                            "type": "integer",
                            "default": 3,
                            "description": "Maximum depth to include in tree",
                        },
                    },
                },
            },
        ]
