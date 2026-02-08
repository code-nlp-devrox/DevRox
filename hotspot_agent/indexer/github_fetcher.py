"""
GitHub repository fetcher for Hotspot Agent.

Fetches repository contents via GitHub API after OAuth authentication.
"""

import base64
import logging
from dataclasses import dataclass
from typing import Iterator, Optional
from pathlib import Path

import httpx

from hotspot_agent.core.config import (
    SKIP_PATTERNS,
    BINARY_EXTENSIONS,
    EXTENSION_TO_LANGUAGE,
)

logger = logging.getLogger(__name__)


@dataclass
class FileContent:
    """Represents a file fetched from GitHub."""
    path: str
    content: str
    language: Optional[str]
    size: int


class GitHubFetcher:
    """Fetches repository contents from GitHub."""

    API_BASE = "https://api.github.com"

    def __init__(self, token: str, repo: str, branch: str = "main"):
        """
        Initialize the GitHub fetcher.

        Args:
            token: GitHub OAuth token or personal access token
            repo: Repository in format "owner/repo"
            branch: Branch to fetch (default: main)
        """
        self.token = token
        self.repo = repo
        self.branch = branch
        self.owner, self.repo_name = repo.split("/")

        self._client = httpx.Client(
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github.v3+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=30.0,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._client.close()

    def close(self):
        """Close the HTTP client."""
        self._client.close()

    def get_repo_info(self) -> dict:
        """Get repository metadata."""
        url = f"{self.API_BASE}/repos/{self.owner}/{self.repo_name}"
        response = self._client.get(url)
        response.raise_for_status()
        return response.json()

    def get_default_branch(self) -> str:
        """Get the default branch of the repository."""
        info = self.get_repo_info()
        return info.get("default_branch", "main")

    def _should_skip(self, path: str) -> bool:
        """Check if a path should be skipped."""
        parts = Path(path).parts
        for part in parts:
            if part in SKIP_PATTERNS:
                return True

        # Check file extension
        ext = Path(path).suffix.lower()
        if ext in BINARY_EXTENSIONS:
            return True

        return False

    def _get_language(self, path: str) -> Optional[str]:
        """Detect language from file extension."""
        ext = Path(path).suffix.lower()
        return EXTENSION_TO_LANGUAGE.get(ext)

    def _fetch_tree(self, tree_sha: str) -> list[dict]:
        """Fetch the full tree recursively."""
        url = f"{self.API_BASE}/repos/{self.owner}/{self.repo_name}/git/trees/{tree_sha}?recursive=1"
        response = self._client.get(url)
        response.raise_for_status()
        data = response.json()
        return data.get("tree", [])

    def _fetch_blob(self, sha: str) -> str:
        """Fetch a blob (file content) by SHA."""
        url = f"{self.API_BASE}/repos/{self.owner}/{self.repo_name}/git/blobs/{sha}"
        response = self._client.get(url)
        response.raise_for_status()
        data = response.json()

        # Content is base64 encoded
        content = data.get("content", "")
        encoding = data.get("encoding", "base64")

        if encoding == "base64":
            try:
                return base64.b64decode(content).decode("utf-8")
            except UnicodeDecodeError:
                logger.warning(f"Could not decode blob {sha} as UTF-8, skipping")
                return ""
        else:
            return content

    def fetch_files(
        self,
        max_file_size: int = 1_000_000,  # 1MB max
        languages: Optional[set[str]] = None,
    ) -> Iterator[FileContent]:
        """
        Fetch all code files from the repository.

        Args:
            max_file_size: Maximum file size in bytes to fetch
            languages: Optional set of languages to filter (None = all)

        Yields:
            FileContent objects for each file
        """
        # Get the branch ref
        ref_url = f"{self.API_BASE}/repos/{self.owner}/{self.repo_name}/git/ref/heads/{self.branch}"
        try:
            response = self._client.get(ref_url)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                # Try default branch
                self.branch = self.get_default_branch()
                ref_url = f"{self.API_BASE}/repos/{self.owner}/{self.repo_name}/git/ref/heads/{self.branch}"
                response = self._client.get(ref_url)
                response.raise_for_status()
            else:
                raise

        ref_data = response.json()
        commit_sha = ref_data["object"]["sha"]

        # Get the commit to find tree SHA
        commit_url = f"{self.API_BASE}/repos/{self.owner}/{self.repo_name}/git/commits/{commit_sha}"
        response = self._client.get(commit_url)
        response.raise_for_status()
        commit_data = response.json()
        tree_sha = commit_data["tree"]["sha"]

        # Get full tree
        tree = self._fetch_tree(tree_sha)
        logger.info(f"Found {len(tree)} items in repository tree")

        files_fetched = 0
        files_skipped = 0

        for item in tree:
            if item["type"] != "blob":
                continue

            path = item["path"]
            size = item.get("size", 0)

            # Skip checks
            if self._should_skip(path):
                files_skipped += 1
                continue

            if size > max_file_size:
                logger.debug(f"Skipping {path}: too large ({size} bytes)")
                files_skipped += 1
                continue

            language = self._get_language(path)

            # Filter by language if specified
            if languages and language not in languages:
                continue

            # Skip non-code files
            if language is None:
                # Allow some common text files
                if not path.endswith((".md", ".txt", ".json", ".yaml", ".yml", ".toml")):
                    continue

            # Fetch content
            try:
                content = self._fetch_blob(item["sha"])
                if not content:
                    continue

                files_fetched += 1
                yield FileContent(
                    path=path,
                    content=content,
                    language=language,
                    size=size,
                )
            except Exception as e:
                logger.error(f"Error fetching {path}: {e}")
                continue

        logger.info(f"Fetched {files_fetched} files, skipped {files_skipped}")

    def fetch_file(self, path: str) -> Optional[FileContent]:
        """
        Fetch a single file from the repository.

        Args:
            path: Path to the file within the repository

        Returns:
            FileContent or None if not found
        """
        url = f"{self.API_BASE}/repos/{self.owner}/{self.repo_name}/contents/{path}?ref={self.branch}"
        try:
            response = self._client.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            raise

        data = response.json()

        if data.get("type") != "file":
            return None

        content = data.get("content", "")
        encoding = data.get("encoding", "base64")

        if encoding == "base64":
            try:
                decoded = base64.b64decode(content).decode("utf-8")
            except UnicodeDecodeError:
                return None
        else:
            decoded = content

        return FileContent(
            path=path,
            content=decoded,
            language=self._get_language(path),
            size=data.get("size", 0),
        )


async def fetch_repo_async(
    token: str,
    repo: str,
    branch: str = "main",
    max_file_size: int = 1_000_000,
) -> list[FileContent]:
    """
    Async version of repository fetching.

    Args:
        token: GitHub OAuth token
        repo: Repository in format "owner/repo"
        branch: Branch to fetch
        max_file_size: Maximum file size to fetch

    Returns:
        List of FileContent objects
    """
    async with httpx.AsyncClient(
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github.v3+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        timeout=30.0,
    ) as client:
        owner, repo_name = repo.split("/")
        api_base = "https://api.github.com"

        # Get branch ref
        ref_url = f"{api_base}/repos/{owner}/{repo_name}/git/ref/heads/{branch}"
        response = await client.get(ref_url)
        response.raise_for_status()
        ref_data = response.json()
        commit_sha = ref_data["object"]["sha"]

        # Get commit
        commit_url = f"{api_base}/repos/{owner}/{repo_name}/git/commits/{commit_sha}"
        response = await client.get(commit_url)
        response.raise_for_status()
        commit_data = response.json()
        tree_sha = commit_data["tree"]["sha"]

        # Get tree
        tree_url = f"{api_base}/repos/{owner}/{repo_name}/git/trees/{tree_sha}?recursive=1"
        response = await client.get(tree_url)
        response.raise_for_status()
        tree_data = response.json()

        files = []
        for item in tree_data.get("tree", []):
            if item["type"] != "blob":
                continue

            path = item["path"]
            size = item.get("size", 0)

            # Skip patterns
            parts = Path(path).parts
            if any(p in SKIP_PATTERNS for p in parts):
                continue

            ext = Path(path).suffix.lower()
            if ext in BINARY_EXTENSIONS:
                continue

            if size > max_file_size:
                continue

            language = EXTENSION_TO_LANGUAGE.get(ext)
            if language is None and not path.endswith((".md", ".txt", ".json", ".yaml", ".yml", ".toml")):
                continue

            # Fetch blob
            blob_url = f"{api_base}/repos/{owner}/{repo_name}/git/blobs/{item['sha']}"
            response = await client.get(blob_url)
            response.raise_for_status()
            blob_data = response.json()

            content = blob_data.get("content", "")
            if blob_data.get("encoding") == "base64":
                try:
                    content = base64.b64decode(content).decode("utf-8")
                except UnicodeDecodeError:
                    continue

            files.append(FileContent(
                path=path,
                content=content,
                language=language,
                size=size,
            ))

        return files
