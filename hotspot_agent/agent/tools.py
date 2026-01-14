"""
Agent Tools for Hotspot Agent.

Provides all tools available to the agent for codebase exploration:
- Search: semantic, keyword, grep
- Read: file content, file list, file tree
- Save: rules, questions
- Control: finish exploration
"""

import json
import logging
from typing import Any, Callable, Optional

from supabase import create_client, Client

from hotspot_agent.core.config import HotspotConfig
from hotspot_agent.core.embeddings import embed_query
from hotspot_agent.agent.memory import ToolResult

logger = logging.getLogger(__name__)


class AgentTools:
    """
    Tools for agent codebase exploration.

    Provides methods that the agent can call during exploration,
    with schemas for LLM function calling.
    """

    def __init__(
        self,
        project_id: str,
        config: Optional[HotspotConfig] = None,
    ):
        """
        Initialize agent tools.

        Args:
            project_id: Project UUID
            config: Hotspot configuration
        """
        self.project_id = project_id
        self.config = config or HotspotConfig.from_env()
        self._client: Optional[Client] = None

        # Build tool registry
        self._tools: dict[str, Callable] = {
            "hybrid_search": self.hybrid_search,
            "semantic_search": self.semantic_search,
            "keyword_search": self.keyword_search,
            "grep": self.grep,
            "read_file": self.read_file,
            "read_files": self.read_files,
            "list_files": self.list_files,
            "get_file_tree": self.get_file_tree,
            "save_rule": self.save_rule,
            "save_question": self.save_question,
            "finish": self.finish,
        }

    @property
    def client(self) -> Client:
        """Lazy initialization of Supabase client."""
        if self._client is None:
            self._client = create_client(
                self.config.supabase_url,
                self.config.supabase_service_key,
            )
        return self._client

    def get_tool(self, name: str) -> Optional[Callable]:
        """Get a tool by name."""
        return self._tools.get(name)

    async def execute(self, name: str, params: dict) -> ToolResult:
        """
        Execute a tool by name with parameters.

        Args:
            name: Tool name
            params: Tool parameters

        Returns:
            ToolResult with success/failure and data
        """
        tool = self.get_tool(name)
        if not tool:
            return ToolResult(
                success=False,
                data=None,
                error=f"Unknown tool: {name}",
            )

        try:
            result = await tool(**params)
            return ToolResult(success=True, data=result)
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}")
            return ToolResult(success=False, data=None, error=str(e))

    def execute_sync(self, name: str, params: dict) -> ToolResult:
        """
        Synchronous version of execute.

        Args:
            name: Tool name
            params: Tool parameters

        Returns:
            ToolResult with success/failure and data
        """
        tool = self.get_tool(name)
        if not tool:
            return ToolResult(
                success=False,
                data=None,
                error=f"Unknown tool: {name}",
            )

        try:
            # Call the sync version of the tool
            sync_method = getattr(self, f"{name}_sync", None)
            if sync_method:
                result = sync_method(**params)
            else:
                # Fall back to the async method if no sync version
                import asyncio
                result = asyncio.get_event_loop().run_until_complete(
                    tool(**params)
                )
            return ToolResult(success=True, data=result)
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}")
            return ToolResult(success=False, data=None, error=str(e))

    # =========================================================================
    # SEARCH TOOLS
    # =========================================================================

    async def semantic_search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict]:
        """
        Search code by meaning/concepts using vector similarity.

        Args:
            query: Natural language query
            limit: Maximum results to return

        Returns:
            List of matching code chunks
        """
        embedding = embed_query(query, self.config)

        result = self.client.rpc("search_semantic", {
            "p_project_id": self.project_id,
            "query_embedding": embedding,
            "match_count": limit,
        }).execute()

        return [
            {
                "file_path": r["file_path"],
                "content": r["content"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "similarity": r.get("similarity"),
            }
            for r in result.data
        ]

    def semantic_search_sync(self, query: str, limit: int = 10) -> list[dict]:
        """Sync version of semantic_search."""
        embedding = embed_query(query, self.config)

        result = self.client.rpc("search_semantic", {
            "p_project_id": self.project_id,
            "query_embedding": embedding,
            "match_count": limit,
        }).execute()

        return [
            {
                "file_path": r["file_path"],
                "content": r["content"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "similarity": r.get("similarity"),
            }
            for r in result.data
        ]

    async def keyword_search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict]:
        """
        Search code by keywords using BM25 full-text search.

        Args:
            query: Keywords to search for
            limit: Maximum results to return

        Returns:
            List of matching code chunks
        """
        result = self.client.rpc("search_keyword", {
            "p_project_id": self.project_id,
            "query": query,
            "match_count": limit,
        }).execute()

        return [
            {
                "file_path": r["file_path"],
                "content": r["content"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "rank": r.get("rank"),
            }
            for r in result.data
        ]

    def keyword_search_sync(self, query: str, limit: int = 10) -> list[dict]:
        """Sync version of keyword_search."""
        result = self.client.rpc("search_keyword", {
            "p_project_id": self.project_id,
            "query": query,
            "match_count": limit,
        }).execute()

        return [
            {
                "file_path": r["file_path"],
                "content": r["content"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "rank": r.get("rank"),
            }
            for r in result.data
        ]

    async def grep(
        self,
        pattern: str,
        file_pattern: str = "%",
        limit: int = 50,
    ) -> list[dict]:
        """
        Search code by regex pattern.

        Args:
            pattern: Regex pattern to match
            file_pattern: SQL LIKE pattern for file paths
            limit: Maximum results to return

        Returns:
            List of matching code chunks
        """
        result = self.client.rpc("search_grep", {
            "p_project_id": self.project_id,
            "pattern": pattern,
            "file_pattern": file_pattern,
            "match_count": limit,
            "p_offset": 0,
        }).execute()

        return [
            {
                "file_path": r["file_path"],
                "content": r["content"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
            }
            for r in result.data
        ]

    def grep_sync(
        self,
        pattern: str,
        file_pattern: str = "%",
        limit: int = 50,
    ) -> list[dict]:
        """Sync version of grep."""
        result = self.client.rpc("search_grep", {
            "p_project_id": self.project_id,
            "pattern": pattern,
            "file_pattern": file_pattern,
            "match_count": limit,
            "p_offset": 0,
        }).execute()

        return [
            {
                "file_path": r["file_path"],
                "content": r["content"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
            }
            for r in result.data
        ]

    # =========================================================================
    # HYBRID SEARCH
    # =========================================================================

    # Minimum score threshold for hybrid search results
    HYBRID_SCORE_CUTOFF = 0.15  # Results below this combined score are dropped

    # Similarity threshold for content deduplication (Jaccard on trigrams)
    DEDUP_SIMILARITY_THRESHOLD = 0.7

    async def hybrid_search(
        self,
        query: str,
        limit: int = 15,
        score_cutoff: float = None,
    ) -> list[dict]:
        """
        Search code using vector similarity + keyword matching with result fusion.

        Combines semantic (vector) and BM25 (keyword) search for comprehensive
        results. Best for broad exploration when unsure which method works best.

        Args:
            query: Natural language query describing what to find
            limit: Maximum results to return after fusion
            score_cutoff: Minimum combined score (default: 0.15). Results below
                         this threshold are dropped even if under limit.

        Returns:
            List of fused, deduplicated results with combined scores
        """
        return self.hybrid_search_sync(query, limit, score_cutoff)

    def hybrid_search_sync(
        self,
        query: str,
        limit: int = 15,
        score_cutoff: float = None,
    ) -> list[dict]:
        """Sync version of hybrid_search."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        if score_cutoff is None:
            score_cutoff = self.HYBRID_SCORE_CUTOFF

        # Fetch more results than needed to allow for deduplication
        fetch_limit = limit * 2

        results_by_type = {
            "semantic": [],
            "keyword": [],
        }

        # Run vector and keyword searches in parallel
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                executor.submit(self.semantic_search_sync, query, fetch_limit): "semantic",
                executor.submit(self.keyword_search_sync, query, fetch_limit): "keyword",
            }

            for future in as_completed(futures):
                search_type = futures[future]
                try:
                    results_by_type[search_type] = future.result()
                except Exception as e:
                    logger.warning(f"Hybrid search {search_type} failed: {e}")

        # Fuse and deduplicate results
        fused = self._fuse_search_results(results_by_type, limit, score_cutoff)

        return fused

    def _fuse_search_results(
        self,
        results_by_type: dict[str, list[dict]],
        limit: int,
        score_cutoff: float,
    ) -> list[dict]:
        """
        Fuse results from vector and keyword search with Reciprocal Rank Fusion.

        Uses RRF (Reciprocal Rank Fusion) which is more robust than weighted
        averaging because it's based on rank positions rather than raw scores
        that may be on different scales.

        RRF Score = sum(1 / (k + rank)) for each search type where result appears
        k = 60 (standard RRF constant, prevents high ranks from dominating)

        Deduplication:
        - Groups results by (file_path, line_start) to preserve chunk identity
        - For chunks with similar content (>70% trigram Jaccard), keeps highest scored
        """
        RRF_K = 60  # Standard RRF constant

        # Build rank maps for each search type
        rank_maps: dict[str, dict[str, int]] = {}

        for search_type, results in results_by_type.items():
            rank_maps[search_type] = {}
            for rank, result in enumerate(results):
                # Create unique key: file_path + line_start to identify chunks
                chunk_key = f"{result.get('file_path', '')}:{result.get('line_start', 0)}"
                if chunk_key not in rank_maps[search_type]:
                    rank_maps[search_type][chunk_key] = rank

        # Collect all unique chunks with their data
        all_chunks: dict[str, dict] = {}

        for search_type, results in results_by_type.items():
            for result in results:
                chunk_key = f"{result.get('file_path', '')}:{result.get('line_start', 0)}"
                if chunk_key not in all_chunks:
                    all_chunks[chunk_key] = {
                        "file_path": result.get("file_path", ""),
                        "content": result.get("content", ""),
                        "line_start": result.get("line_start", 1),
                        "line_end": result.get("line_end", 1),
                        "search_types": [],
                    }
                if search_type not in all_chunks[chunk_key]["search_types"]:
                    all_chunks[chunk_key]["search_types"].append(search_type)

        # Calculate RRF scores
        scored_chunks: list[dict] = []

        for chunk_key, chunk_data in all_chunks.items():
            rrf_score = 0.0

            for search_type, ranks in rank_maps.items():
                if chunk_key in ranks:
                    rank = ranks[chunk_key]
                    rrf_score += 1.0 / (RRF_K + rank)

            # Normalize to 0-1 range (max possible = 2 search types at rank 0)
            max_rrf = len(results_by_type) / RRF_K
            normalized_score = rrf_score / max_rrf if max_rrf > 0 else 0

            # Apply score cutoff
            if normalized_score >= score_cutoff:
                chunk_data["score"] = round(normalized_score, 4)
                scored_chunks.append(chunk_data)

        # Sort by score descending
        scored_chunks.sort(key=lambda x: x["score"], reverse=True)

        # Content-based deduplication using trigram similarity
        deduplicated = self._deduplicate_by_content(scored_chunks, limit)

        return deduplicated

    def _deduplicate_by_content(
        self,
        chunks: list[dict],
        limit: int,
    ) -> list[dict]:
        """
        Remove near-duplicate chunks based on content similarity.

        Uses trigram Jaccard similarity. If two chunks have >70% similarity,
        keeps only the one with the higher score.

        Args:
            chunks: List of scored chunks, sorted by score descending
            limit: Maximum results to return

        Returns:
            Deduplicated list of chunks
        """
        if not chunks:
            return []

        deduplicated: list[dict] = []
        seen_trigrams: list[set] = []

        for chunk in chunks:
            if len(deduplicated) >= limit:
                break

            content = chunk.get("content", "")
            if not content:
                continue

            # Generate trigrams for this chunk
            chunk_trigrams = self._get_trigrams(content)

            # Check similarity against already-selected chunks
            is_duplicate = False
            for existing_trigrams in seen_trigrams:
                similarity = self._jaccard_similarity(chunk_trigrams, existing_trigrams)
                if similarity >= self.DEDUP_SIMILARITY_THRESHOLD:
                    is_duplicate = True
                    break

            if not is_duplicate:
                deduplicated.append(chunk)
                seen_trigrams.append(chunk_trigrams)

        return deduplicated

    def _get_trigrams(self, text: str) -> set:
        """Generate character trigrams from text."""
        # Normalize: lowercase, collapse whitespace
        text = " ".join(text.lower().split())
        if len(text) < 3:
            return {text}
        return {text[i:i+3] for i in range(len(text) - 2)}

    def _jaccard_similarity(self, set1: set, set2: set) -> float:
        """Calculate Jaccard similarity between two sets."""
        if not set1 or not set2:
            return 0.0
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0

    # =========================================================================
    # READ TOOLS
    # =========================================================================

    async def read_file(self, file_path: str) -> dict:
        """
        Read complete file content.

        Args:
            file_path: Path to the file

        Returns:
            Dict with file_path and content
        """
        result = self.client.table("code_chunks").select(
            "content", "line_start", "line_end", "chunk_type"
        ).eq("project_id", self.project_id).eq(
            "file_path", file_path
        ).order("line_start").execute()

        if not result.data:
            return {"file_path": file_path, "content": None, "error": "File not found"}

        # Reconstruct content
        if len(result.data) == 1 and result.data[0]["chunk_type"] == "whole_file":
            content = result.data[0]["content"]
        else:
            # Handle chunked files
            lines = []
            last_end = 0
            for chunk in result.data:
                chunk_lines = chunk["content"].split("\n")
                start = chunk["line_start"]
                if start <= last_end and lines:
                    skip = last_end - start + 1
                    chunk_lines = chunk_lines[skip:]
                lines.extend(chunk_lines)
                last_end = chunk["line_end"]
            content = "\n".join(lines)

        return {"file_path": file_path, "content": content}

    def read_file_sync(self, file_path: str) -> dict:
        """Sync version of read_file."""
        result = self.client.table("code_chunks").select(
            "content", "line_start", "line_end", "chunk_type"
        ).eq("project_id", self.project_id).eq(
            "file_path", file_path
        ).order("line_start").execute()

        if not result.data:
            return {"file_path": file_path, "content": None, "error": "File not found"}

        if len(result.data) == 1 and result.data[0]["chunk_type"] == "whole_file":
            content = result.data[0]["content"]
        else:
            lines = []
            last_end = 0
            for chunk in result.data:
                chunk_lines = chunk["content"].split("\n")
                start = chunk["line_start"]
                if start <= last_end and lines:
                    skip = last_end - start + 1
                    chunk_lines = chunk_lines[skip:]
                lines.extend(chunk_lines)
                last_end = chunk["line_end"]
            content = "\n".join(lines)

        return {"file_path": file_path, "content": content}

    async def read_files(
        self,
        file_paths: list[str],
        max_total_chars: int = 100000,
    ) -> list[dict]:
        """
        Read multiple files at once for batch exploration.

        Args:
            file_paths: List of file paths to read
            max_total_chars: Maximum total characters to return (prevents context overflow)

        Returns:
            List of file content dicts
        """
        return self.read_files_sync(file_paths, max_total_chars)

    def read_files_sync(
        self,
        file_paths: list[str],
        max_total_chars: int = 100000,
    ) -> list[dict]:
        """
        Sync version of read_files for batch file reading.

        Reads multiple files efficiently, stopping when token budget is reached.
        """
        from concurrent.futures import ThreadPoolExecutor

        results = []
        total_chars = 0

        # Read files in parallel
        with ThreadPoolExecutor(max_workers=5) as executor:
            future_to_path = {
                executor.submit(self.read_file_sync, path): path
                for path in file_paths
            }

            for future in future_to_path:
                try:
                    file_data = future.result()
                    content = file_data.get("content", "")

                    if content:
                        content_len = len(content)
                        # Check if we'd exceed budget
                        if total_chars + content_len > max_total_chars:
                            # Truncate this file to fit
                            remaining = max_total_chars - total_chars
                            if remaining > 500:  # Only include if meaningful
                                file_data["content"] = content[:remaining] + "\n... [truncated]"
                                file_data["truncated"] = True
                                results.append(file_data)
                            break
                        else:
                            total_chars += content_len
                            results.append(file_data)
                    else:
                        results.append(file_data)

                except Exception as e:
                    results.append({
                        "file_path": future_to_path[future],
                        "content": None,
                        "error": str(e)
                    })

        return results

    async def list_files(self, directory: Optional[str] = None) -> list[dict]:
        """
        List files in the codebase.

        Args:
            directory: Optional directory prefix to filter

        Returns:
            List of file info dicts
        """
        result = self.client.rpc("list_project_files", {
            "p_project_id": self.project_id,
            "directory_prefix": directory,
        }).execute()

        return result.data

    def list_files_sync(self, directory: Optional[str] = None) -> list[dict]:
        """Sync version of list_files."""
        result = self.client.rpc("list_project_files", {
            "p_project_id": self.project_id,
            "directory_prefix": directory,
        }).execute()

        return result.data

    async def get_file_tree(self, max_depth: int = 3) -> dict:
        """
        Get directory structure as a tree.

        Args:
            max_depth: Maximum depth to include

        Returns:
            Nested dict representing directory structure
        """
        files_data = await self.list_files()

        tree = {}
        for f in files_data:
            path = f["file_path"]
            parts = path.split("/")[:max_depth + 1]
            current = tree

            for i, part in enumerate(parts):
                if i == len(parts) - 1:
                    current[part] = None
                else:
                    if part not in current:
                        current[part] = {}
                    current = current[part]

        return tree

    def get_file_tree_sync(self, max_depth: int = 3) -> dict:
        """Sync version of get_file_tree."""
        files_data = self.list_files_sync()

        tree = {}
        for f in files_data:
            path = f["file_path"]
            parts = path.split("/")[:max_depth + 1]
            current = tree

            for i, part in enumerate(parts):
                if i == len(parts) - 1:
                    current[part] = None
                else:
                    if part not in current:
                        current[part] = {}
                    current = current[part]

        return tree

    # =========================================================================
    # SAVE TOOLS
    # =========================================================================

    async def save_rule(
        self,
        title: str,
        text: str,
        confidence: float = 0.5,
        evidence: Optional[list[dict]] = None,
        scope: str = "global",
        category: Optional[str] = None,
    ) -> str:
        """
        Save a discovered coding rule.

        Args:
            title: Rule title
            text: Rule description
            confidence: Confidence score (0-1)
            evidence: Supporting evidence
            scope: Rule scope (global or file pattern)
            category: Rule category

        Returns:
            Created rule ID
        """
        result = self.client.table("rules").insert({
            "project_id": self.project_id,
            "title": title,
            "rule_text": text,
            "confidence": confidence,
            "evidence": evidence or [],
            "scope": scope,
            "category": category,
            "status": "draft",
        }).execute()

        rule_id = result.data[0]["id"]
        logger.info(f"Saved rule: {title} (id: {rule_id})")
        return rule_id

    def save_rule_sync(
        self,
        title: str,
        text: str,
        confidence: float = 0.5,
        evidence: Optional[list[dict]] = None,
        scope: str = "global",
        category: Optional[str] = None,
    ) -> str:
        """Sync version of save_rule."""
        result = self.client.table("rules").insert({
            "project_id": self.project_id,
            "title": title,
            "rule_text": text,
            "confidence": confidence,
            "evidence": evidence or [],
            "scope": scope,
            "category": category,
            "status": "draft",
        }).execute()

        rule_id = result.data[0]["id"]
        logger.info(f"Saved rule: {title} (id: {rule_id})")
        return rule_id

    async def save_question(
        self,
        text: str,
        context: Optional[str] = None,
        examples: Optional[list[dict]] = None,
        priority: str = "medium",
    ) -> str:
        """
        Save a question for human review.

        Args:
            text: Question text
            context: Additional context
            examples: Supporting examples
            priority: Question priority

        Returns:
            Created question ID
        """
        result = self.client.table("questions").insert({
            "project_id": self.project_id,
            "question": text,
            "context": context,
            "examples": examples or [],
            "priority": priority,
            "status": "pending",
        }).execute()

        question_id = result.data[0]["id"]
        logger.info(f"Saved question: {text[:50]}... (id: {question_id})")
        return question_id

    def save_question_sync(
        self,
        text: str,
        context: Optional[str] = None,
        examples: Optional[list[dict]] = None,
        priority: str = "medium",
    ) -> str:
        """Sync version of save_question."""
        result = self.client.table("questions").insert({
            "project_id": self.project_id,
            "question": text,
            "context": context,
            "examples": examples or [],
            "priority": priority,
            "status": "pending",
        }).execute()

        question_id = result.data[0]["id"]
        logger.info(f"Saved question: {text[:50]}... (id: {question_id})")
        return question_id

    # =========================================================================
    # CONTROL TOOLS
    # =========================================================================

    async def finish(self, summary: Optional[str] = None) -> dict:
        """
        Signal that exploration is complete.

        Args:
            summary: Optional summary of findings

        Returns:
            Completion status
        """
        logger.info(f"Agent signaled completion: {summary or 'No summary'}")
        return {
            "status": "complete",
            "summary": summary,
        }

    def finish_sync(self, summary: Optional[str] = None) -> dict:
        """Sync version of finish."""
        logger.info(f"Agent signaled completion: {summary or 'No summary'}")
        return {
            "status": "complete",
            "summary": summary,
        }

    # =========================================================================
    # SCHEMAS
    # =========================================================================

    @property
    def schemas(self) -> list[dict]:
        """
        Get tool schemas for LLM function calling.

        Returns:
            List of tool schema dicts compatible with Claude/OpenAI
        """
        return [
            {
                "name": "hybrid_search",
                "description": "RECOMMENDED for broad exploration. Combines vector (semantic) and "
                             "BM25 (keyword) search using Reciprocal Rank Fusion. Use when exploring "
                             "new areas or want comprehensive results. Deduplicates similar content "
                             "(>70% similarity removed). Has score cutoff (default 0.15) to filter "
                             "low-relevance results.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language query describing what to find",
                        },
                        "limit": {
                            "type": "integer",
                            "default": 15,
                            "description": "Maximum results after fusion and deduplication",
                        },
                        "score_cutoff": {
                            "type": "number",
                            "default": 0.15,
                            "description": "Minimum RRF score (0-1). Results below this are dropped.",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "semantic_search",
                "description": "Search code by meaning/concepts using vector similarity. "
                             "Use INSTEAD of hybrid_search when you need pure conceptual matching, "
                             "looking for 'code similar to X'. Faster but may miss exact matches.",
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
                "description": "Search code by exact keywords using full-text search (BM25). "
                             "Use INSTEAD of hybrid_search when you know the exact identifier "
                             "(function name, class name, variable). Fastest for exact matches.",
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
                "description": "Search code by regex pattern for structural patterns. "
                             "Use INSTEAD of hybrid_search when finding ALL occurrences of a pattern, "
                             "like 'all class definitions' or 'functions starting with test_'.",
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
                        "limit": {
                            "type": "integer",
                            "default": 50,
                            "description": "Maximum number of results",
                        },
                    },
                    "required": ["pattern"],
                },
            },
            {
                "name": "read_file",
                "description": "Read a single file. Use for targeted deep dives into specific files.",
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
                "name": "read_files",
                "description": "RECOMMENDED: Read multiple files at once for efficient exploration. "
                             "Use in OVERVIEW phase to read many files quickly. "
                             "Respects token budget (default 100K chars). Files are read in parallel.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of file paths to read (e.g., ['src/main.py', 'src/utils.py'])",
                        },
                        "max_total_chars": {
                            "type": "integer",
                            "default": 100000,
                            "description": "Max total characters to return. Use 100000 for wide exploration, 30000 for focused.",
                        },
                    },
                    "required": ["file_paths"],
                },
            },
            {
                "name": "list_files",
                "description": "List files in the codebase, optionally filtered by directory. "
                             "Use this to discover what files exist in the project.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "directory": {
                            "type": "string",
                            "description": "Directory prefix to filter (e.g., 'src/', 'lib/')",
                        },
                    },
                },
            },
            {
                "name": "get_file_tree",
                "description": "Get the directory structure of the codebase as a tree. "
                             "Use this to understand the project's organization.",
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
            {
                "name": "save_rule",
                "description": "Save a discovered coding rule or pattern. "
                             "Use this when you find a consistent pattern, convention, "
                             "or constraint that AI coding tools should follow.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "Short, descriptive title for the rule",
                        },
                        "text": {
                            "type": "string",
                            "description": "Detailed description of the rule and how to follow it",
                        },
                        "confidence": {
                            "type": "number",
                            "default": 0.5,
                            "description": "Confidence score (0-1) based on evidence strength",
                        },
                        "evidence": {
                            "type": "array",
                            "description": "List of evidence dicts with file_path, line, snippet",
                            "items": {"type": "object"},
                        },
                        "scope": {
                            "type": "string",
                            "default": "global",
                            "description": "Scope: 'global' or file pattern like 'src/api/**'",
                        },
                        "category": {
                            "type": "string",
                            "description": "Category: architecture, security, style, testing, etc.",
                        },
                    },
                    "required": ["title", "text"],
                },
            },
            {
                "name": "save_question",
                "description": "Save a question for human review. "
                             "Use this when something is unclear, ambiguous, "
                             "or needs human input to resolve.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The question to ask",
                        },
                        "context": {
                            "type": "string",
                            "description": "Additional context about why this question matters",
                        },
                        "examples": {
                            "type": "array",
                            "description": "Examples that illustrate the question",
                            "items": {"type": "object"},
                        },
                        "priority": {
                            "type": "string",
                            "default": "medium",
                            "description": "Priority: low, medium, high",
                        },
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "finish",
                "description": "Signal that exploration is complete. "
                             "Call this when you have achieved the goal or "
                             "exhausted useful exploration paths.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {
                            "type": "string",
                            "description": "Summary of findings and what was accomplished",
                        },
                    },
                },
            },
        ]

    @property
    def tool_names(self) -> list[str]:
        """Get list of available tool names."""
        return list(self._tools.keys())

    def get_claude_tool_schemas(self) -> list[dict]:
        """
        Get tool schemas in Claude's native format for tool_use.

        Claude's tool format uses 'input_schema' instead of 'parameters'.

        Returns:
            List of tool schemas compatible with Claude's tool_use API
        """
        return [
            {
                "name": "hybrid_search",
                "description": "RECOMMENDED for broad exploration. Combines vector (semantic) and "
                             "BM25 (keyword) search using Reciprocal Rank Fusion. Use when exploring "
                             "new areas or want comprehensive results. Deduplicates similar content "
                             "(>70% trigram similarity removed). Has score cutoff to filter low-relevance. "
                             "Example: 'how does authentication work?', 'find error handling patterns'.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language query describing what to find",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results after fusion and deduplication (default: 15)",
                        },
                        "score_cutoff": {
                            "type": "number",
                            "description": "Minimum RRF score 0-1 (default: 0.15). Results below are dropped.",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "semantic_search",
                "description": "Search by meaning/concepts using vector similarity. "
                             "Use INSTEAD of hybrid_search when: you need conceptual matching, "
                             "looking for 'code similar to X', or want implementations of an idea. "
                             "Faster than hybrid but may miss exact matches.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language description of what to search for",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results (default: 10)",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "keyword_search",
                "description": "Search by exact keywords using full-text search (BM25). "
                             "Use INSTEAD of hybrid_search when: you know the exact identifier "
                             "(function name, class name, variable), searching for specific terms "
                             "like 'UserService' or 'handleError'. Fastest for exact matches.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Keywords to search for",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results (default: 10)",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "grep",
                "description": "Search by regex pattern for structural code patterns. "
                             "Use INSTEAD of hybrid_search when: finding ALL occurrences of a pattern, "
                             "structural queries like 'all class definitions', 'functions starting "
                             "with test_', 'all decorators'. Best for systematic pattern discovery.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Regex pattern (e.g., 'class \\w+:', 'def test_\\w+')",
                        },
                        "file_pattern": {
                            "type": "string",
                            "description": "File filter using SQL LIKE (e.g., '%.py', 'src/%')",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results (default: 50)",
                        },
                    },
                    "required": ["pattern"],
                },
            },
            {
                "name": "read_file",
                "description": "Read a single file for targeted deep dive. "
                             "Use for focused investigation of specific files.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file (e.g., 'src/utils/helpers.py')",
                        },
                    },
                    "required": ["file_path"],
                },
            },
            {
                "name": "read_files",
                "description": "RECOMMENDED: Read multiple files at once for efficient exploration. "
                             "Use in OVERVIEW phase to read many related files together. "
                             "Pass file paths from search results or file listing. "
                             "Respects token budget to prevent overflow.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of file paths to read",
                        },
                        "max_total_chars": {
                            "type": "integer",
                            "description": "Max chars to return (default: 100000 for wide, 30000 for focused)",
                        },
                    },
                    "required": ["file_paths"],
                },
            },
            {
                "name": "list_files",
                "description": "List files in the codebase, optionally filtered by directory. "
                             "Use to discover what files exist and their organization.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "directory": {
                            "type": "string",
                            "description": "Directory prefix filter (e.g., 'src/', 'tests/')",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "get_file_tree",
                "description": "Get the directory structure as a tree. "
                             "Use in OVERVIEW phase to understand project organization.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "max_depth": {
                            "type": "integer",
                            "description": "Maximum tree depth (default: 3)",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "save_rule",
                "description": "Save a discovered coding rule or pattern. "
                             "Only use when confidence >= 0.8 AND you have 3+ evidence examples. "
                             "For lower confidence patterns, use save_question instead.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "Short descriptive title",
                        },
                        "text": {
                            "type": "string",
                            "description": "Detailed rule description and how to follow it",
                        },
                        "confidence": {
                            "type": "number",
                            "description": "Confidence 0-1 (0.8+ required for rules)",
                        },
                        "evidence": {
                            "type": "array",
                            "description": "List of {file_path, line_start, line_end, snippet}",
                            "items": {"type": "object"},
                        },
                        "scope": {
                            "type": "string",
                            "description": "'global' or file pattern like 'src/api/**'",
                        },
                        "category": {
                            "type": "string",
                            "description": "One of: naming, architecture, patterns, error_handling, testing, security, logging, imports, typing, api, database",
                        },
                    },
                    "required": ["title", "text", "confidence", "evidence", "category"],
                },
            },
            {
                "name": "save_question",
                "description": "Save a question or uncertain pattern for human review. "
                             "Use when: confidence < 0.8, need human input, "
                             "pattern has variations, or something is ambiguous.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The question or uncertain pattern description",
                        },
                        "context": {
                            "type": "string",
                            "description": "Why this matters and what you observed",
                        },
                        "examples": {
                            "type": "array",
                            "description": "Examples illustrating the question",
                            "items": {"type": "object"},
                        },
                        "priority": {
                            "type": "string",
                            "description": "Priority: low, medium, high",
                        },
                    },
                    "required": ["text", "context"],
                },
            },
            {
                "name": "finish",
                "description": "Signal exploration is complete. "
                             "Use only when: goal is achieved, or no more useful exploration paths.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "summary": {
                            "type": "string",
                            "description": "Summary of findings and accomplishments",
                        },
                    },
                    "required": [],
                },
            },
        ]
