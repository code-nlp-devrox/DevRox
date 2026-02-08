"""
Main codebase indexing workflow for Hotspot Agent.

Orchestrates:
1. GitHub repository fetching
2. Code chunking
3. Embedding generation
4. Supabase storage
"""

import logging
from dataclasses import dataclass
from typing import Optional
from datetime import datetime

from hotspot_agent.core.config import HotspotConfig
from hotspot_agent.core.storage import SupabaseStorage
from hotspot_agent.core.embeddings import EmbeddingGenerator
from hotspot_agent.indexer.github_fetcher import GitHubFetcher, FileContent, fetch_repo_async
from hotspot_agent.indexer.chunker import CodeChunker
from hotspot_agent.indexer.search import SearchTools

logger = logging.getLogger(__name__)


@dataclass
class IndexingResult:
    """Result of a codebase indexing operation."""
    project_id: str
    status: str  # 'success' | 'error'
    total_files: int
    total_chunks: int
    error_message: Optional[str] = None
    duration_seconds: float = 0.0


class CodebaseIndexer:
    """
    Orchestrates the complete codebase indexing workflow.

    Usage:
        indexer = CodebaseIndexer.from_env()
        result = indexer.index_repository(
            user_id="user-123",
            repo="owner/repo",
            branch="main",
        )
    """

    def __init__(self, config: HotspotConfig):
        """
        Initialize the indexer.

        Args:
            config: Hotspot configuration
        """
        self.config = config
        self.chunker = CodeChunker(config)
        self.embedder = EmbeddingGenerator(config)
        self.storage = SupabaseStorage(config)

    @classmethod
    def from_env(cls) -> "CodebaseIndexer":
        """Create indexer from environment variables."""
        config = HotspotConfig.from_env()
        return cls(config)

    def index_repository(
        self,
        user_id: str,
        repo: str,
        branch: str = "main",
        github_token: Optional[str] = None,
        reindex: bool = False,
    ) -> IndexingResult:
        """
        Index a GitHub repository.

        Args:
            user_id: User identifier
            repo: Repository in format "owner/repo"
            branch: Branch to index
            github_token: GitHub OAuth token (uses config if not provided)
            reindex: If True, delete existing index first

        Returns:
            IndexingResult with status and stats
        """
        start_time = datetime.utcnow()
        token = github_token or self.config.github_token

        if not token:
            raise ValueError("GitHub token required")

        # Parse repo
        parts = repo.split("/")
        if len(parts) != 2:
            raise ValueError("Repository must be in format 'owner/repo'")
        repo_owner, repo_name = parts

        # Check for existing project
        existing = self.storage.get_project_by_repo(
            user_id, repo_owner, repo_name, branch
        )

        if existing and not reindex:
            logger.info(f"Project already indexed: {existing['id']}")
            return IndexingResult(
                project_id=existing["id"],
                status="exists",
                total_files=existing.get("total_files", 0),
                total_chunks=existing.get("total_chunks", 0),
            )

        # Create or reuse project
        if existing and reindex:
            project_id = existing["id"]
            logger.info(f"Reindexing project: {project_id}")
            self.storage.delete_project_chunks(project_id)
            self.storage.update_project_status(project_id, "indexing")
        else:
            project = self.storage.create_project(
                user_id=user_id,
                repo_owner=repo_owner,
                repo_name=repo_name,
                branch=branch,
            )
            project_id = project["id"]
            logger.info(f"Created project: {project_id}")

        try:
            # Fetch repository files
            self.storage.update_project_status(project_id, "indexing")
            logger.info(f"Fetching repository: {repo}")

            with GitHubFetcher(token, repo, branch) as fetcher:
                files = list(fetcher.fetch_files())

            logger.info(f"Fetched {len(files)} files")

            if not files:
                self.storage.update_project_status(
                    project_id, "complete",
                    total_files=0,
                    total_chunks=0,
                )
                return IndexingResult(
                    project_id=project_id,
                    status="success",
                    total_files=0,
                    total_chunks=0,
                    duration_seconds=(datetime.utcnow() - start_time).total_seconds(),
                )

            # Chunk files
            logger.info("Chunking files...")
            all_chunks = []
            for file in files:
                chunks = self.chunker.chunk_file(
                    file.path,
                    file.content,
                    file.language,
                )
                all_chunks.extend(chunks)

            logger.info(f"Created {len(all_chunks)} chunks")

            # Generate embeddings
            logger.info("Generating embeddings...")
            embeddings = self.embedder.embed_chunks(
                all_chunks,
                show_progress=True,
            )

            # Store chunks
            logger.info("Storing chunks...")
            stored = self.storage.store_chunks(
                project_id,
                all_chunks,
                embeddings,
            )

            # Update project status
            self.storage.update_project_status(
                project_id,
                "complete",
                total_files=len(files),
                total_chunks=stored,
            )

            duration = (datetime.utcnow() - start_time).total_seconds()
            logger.info(
                f"Indexing complete: {len(files)} files, "
                f"{stored} chunks in {duration:.1f}s"
            )

            return IndexingResult(
                project_id=project_id,
                status="success",
                total_files=len(files),
                total_chunks=stored,
                duration_seconds=duration,
            )

        except Exception as e:
            logger.error(f"Indexing failed: {e}")
            self.storage.update_project_status(
                project_id,
                "error",
                error_message=str(e),
            )
            return IndexingResult(
                project_id=project_id,
                status="error",
                total_files=0,
                total_chunks=0,
                error_message=str(e),
                duration_seconds=(datetime.utcnow() - start_time).total_seconds(),
            )

    def get_search_tools(self, project_id: str) -> SearchTools:
        """
        Get search tools for an indexed project.

        Args:
            project_id: Project UUID

        Returns:
            SearchTools instance for the project
        """
        return SearchTools(project_id, self.config)

    async def index_repository_async(
        self,
        user_id: str,
        repo: str,
        branch: str = "main",
        github_token: Optional[str] = None,
        reindex: bool = False,
    ) -> IndexingResult:
        """
        Async version of index_repository.

        Args:
            user_id: User identifier
            repo: Repository in format "owner/repo"
            branch: Branch to index
            github_token: GitHub OAuth token
            reindex: If True, delete existing index first

        Returns:
            IndexingResult with status and stats
        """
        start_time = datetime.utcnow()
        token = github_token or self.config.github_token

        if not token:
            raise ValueError("GitHub token required")

        parts = repo.split("/")
        if len(parts) != 2:
            raise ValueError("Repository must be in format 'owner/repo'")
        repo_owner, repo_name = parts

        existing = self.storage.get_project_by_repo(
            user_id, repo_owner, repo_name, branch
        )

        if existing and not reindex:
            return IndexingResult(
                project_id=existing["id"],
                status="exists",
                total_files=existing.get("total_files", 0),
                total_chunks=existing.get("total_chunks", 0),
            )

        if existing and reindex:
            project_id = existing["id"]
            self.storage.delete_project_chunks(project_id)
            self.storage.update_project_status(project_id, "indexing")
        else:
            project = self.storage.create_project(
                user_id=user_id,
                repo_owner=repo_owner,
                repo_name=repo_name,
                branch=branch,
            )
            project_id = project["id"]

        try:
            self.storage.update_project_status(project_id, "indexing")

            # Async fetch
            files = await fetch_repo_async(token, repo, branch)
            logger.info(f"Fetched {len(files)} files")

            if not files:
                self.storage.update_project_status(
                    project_id, "complete",
                    total_files=0,
                    total_chunks=0,
                )
                return IndexingResult(
                    project_id=project_id,
                    status="success",
                    total_files=0,
                    total_chunks=0,
                    duration_seconds=(datetime.utcnow() - start_time).total_seconds(),
                )

            # Chunk files
            all_chunks = []
            for file in files:
                chunks = self.chunker.chunk_file(
                    file.path,
                    file.content,
                    file.language,
                )
                all_chunks.extend(chunks)

            # Async embeddings
            embeddings = await self.embedder.embed_chunks_async(
                all_chunks,
                show_progress=True,
            )

            # Store
            stored = self.storage.store_chunks(
                project_id,
                all_chunks,
                embeddings,
            )

            self.storage.update_project_status(
                project_id,
                "complete",
                total_files=len(files),
                total_chunks=stored,
            )

            duration = (datetime.utcnow() - start_time).total_seconds()
            return IndexingResult(
                project_id=project_id,
                status="success",
                total_files=len(files),
                total_chunks=stored,
                duration_seconds=duration,
            )

        except Exception as e:
            logger.error(f"Indexing failed: {e}")
            self.storage.update_project_status(
                project_id,
                "error",
                error_message=str(e),
            )
            return IndexingResult(
                project_id=project_id,
                status="error",
                total_files=0,
                total_chunks=0,
                error_message=str(e),
                duration_seconds=(datetime.utcnow() - start_time).total_seconds(),
            )


def index_repo(
    user_id: str,
    repo: str,
    branch: str = "main",
    github_token: Optional[str] = None,
    reindex: bool = False,
) -> IndexingResult:
    """
    Convenience function to index a repository.

    Args:
        user_id: User identifier
        repo: Repository in format "owner/repo"
        branch: Branch to index
        github_token: GitHub OAuth token
        reindex: If True, delete existing index first

    Returns:
        IndexingResult
    """
    indexer = CodebaseIndexer.from_env()
    return indexer.index_repository(
        user_id=user_id,
        repo=repo,
        branch=branch,
        github_token=github_token,
        reindex=reindex,
    )
