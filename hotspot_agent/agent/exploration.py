"""
Clustering and Exploration Logic for Continuous Codebase Exploration.

Based on EXPLORATION_WORKFLOW_DESIGN.md

Provides:
1. Hierarchical clustering from file embeddings
2. File tree generation
3. Cluster context building
"""

import logging
import os
from collections import defaultdict
from typing import Optional

import numpy as np
from supabase import create_client, Client

from hotspot_agent.core.config import HotspotConfig

logger = logging.getLogger(__name__)


class ClusteringManager:
    """
    Manages hierarchical clustering of codebase files.

    Uses embedding-based clustering to group related files,
    providing exploration guidance (not component definitions).
    """

    def __init__(
        self,
        project_id: str,
        config: Optional[HotspotConfig] = None,
    ):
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

    def get_file_embeddings(self) -> dict[str, list[float]]:
        """
        Retrieve all file embeddings from Supabase.

        Returns:
            Dict mapping file_path -> embedding vector
        """
        # Get embeddings from code_chunks table (whole_file chunks)
        result = self.client.table("code_chunks").select(
            "file_path", "embedding"
        ).eq("project_id", self.project_id).eq(
            "chunk_type", "whole_file"
        ).execute()

        embeddings = {}
        for row in result.data:
            file_path = row.get("file_path")
            embedding = row.get("embedding")
            if file_path and embedding:
                embeddings[file_path] = embedding

        logger.info(f"Retrieved {len(embeddings)} file embeddings")
        return embeddings

    def generate_clusters(
        self,
        n_clusters: Optional[int] = None,
        depth: int = 1,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """
        Generate hierarchical clusters from file embeddings.

        Args:
            n_clusters: Number of clusters (auto-determined if None)
            depth: Clustering depth (1 = flat, 2+ = hierarchical)

        Returns:
            Tuple of (clusters, hierarchy) where:
            - clusters: dict mapping cluster_id -> list of file paths
            - hierarchy: dict mapping parent_cluster -> list of child clusters
        """
        embeddings = self.get_file_embeddings()

        if not embeddings:
            logger.warning("No embeddings found for clustering")
            return {}, {}

        file_paths = list(embeddings.keys())

        # Convert embeddings to numpy array, handling various formats
        embedding_list = []
        for fp in file_paths:
            emb = embeddings[fp]
            # Handle string format from Supabase (e.g., "[0.1, 0.2, ...]")
            if isinstance(emb, str):
                import json
                emb = json.loads(emb)
            embedding_list.append(emb)

        embedding_matrix = np.array(embedding_list, dtype=np.float32)

        # Ensure 2D array
        if embedding_matrix.ndim == 1:
            logger.warning(f"Embedding matrix is 1D, reshaping. Shape: {embedding_matrix.shape}")
            embedding_matrix = embedding_matrix.reshape(-1, 1)

        # Auto-determine number of clusters based on codebase size
        file_count = len(file_paths)
        if n_clusters is None:
            if file_count < 20:
                n_clusters = min(3, file_count)
            elif file_count < 50:
                n_clusters = 5
            elif file_count < 200:
                n_clusters = 10
            elif file_count < 500:
                n_clusters = 15
            else:
                n_clusters = 20

        logger.info(f"Clustering {file_count} files into {n_clusters} clusters")

        # Reduce dimensionality with PCA for better clustering
        reduced = self._pca_reduce(embedding_matrix, n_components=min(50, file_count - 1))

        # Perform clustering
        labels = self._cluster(reduced, n_clusters)

        # Build cluster dict
        clusters = defaultdict(list)
        for file_path, label in zip(file_paths, labels):
            cluster_id = f"cluster_{label}"
            clusters[cluster_id].append(file_path)

        # Convert to regular dict
        clusters = dict(clusters)

        # Build hierarchy (for now, flat - could add hierarchical clustering later)
        hierarchy = {}

        logger.info(f"Generated {len(clusters)} clusters")
        for cid, files in clusters.items():
            logger.debug(f"  {cid}: {len(files)} files")

        return clusters, hierarchy

    def _pca_reduce(
        self,
        embeddings: np.ndarray,
        n_components: int = 50,
    ) -> np.ndarray:
        """
        Reduce embedding dimensionality using PCA.

        Args:
            embeddings: Matrix of embeddings (n_files x embedding_dim)
            n_components: Target dimensionality

        Returns:
            Reduced embedding matrix
        """
        try:
            from sklearn.decomposition import PCA

            n_samples, n_features = embeddings.shape
            n_components = min(n_components, n_samples, n_features)

            pca = PCA(n_components=n_components)
            reduced = pca.fit_transform(embeddings)

            logger.debug(
                f"PCA reduced {n_features}d to {n_components}d "
                f"(explained variance: {pca.explained_variance_ratio_.sum():.2%})"
            )
            return reduced

        except ImportError:
            logger.warning("sklearn not available, skipping PCA")
            return embeddings

    def _cluster(
        self,
        embeddings: np.ndarray,
        n_clusters: int,
    ) -> np.ndarray:
        """
        Perform clustering on embeddings.

        Uses Agglomerative Clustering for hierarchical results.

        Args:
            embeddings: Matrix of embeddings
            n_clusters: Number of clusters

        Returns:
            Array of cluster labels
        """
        try:
            from sklearn.cluster import AgglomerativeClustering

            n_samples = embeddings.shape[0]
            n_clusters = min(n_clusters, n_samples)

            clustering = AgglomerativeClustering(
                n_clusters=n_clusters,
                metric="euclidean",
                linkage="ward",
            )
            labels = clustering.fit_predict(embeddings)
            return labels

        except ImportError:
            logger.warning("sklearn not available, using fallback clustering")
            # Fallback: simple directory-based clustering
            n_samples = embeddings.shape[0]
            return np.arange(n_samples) % n_clusters


class FileTreeGenerator:
    """
    Generates file tree structure from project files.
    """

    def __init__(
        self,
        project_id: str,
        config: Optional[HotspotConfig] = None,
    ):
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

    def get_all_files(self) -> list[str]:
        """Get all file paths in the project."""
        result = self.client.table("code_chunks").select(
            "file_path"
        ).eq("project_id", self.project_id).eq(
            "chunk_type", "whole_file"
        ).execute()

        files = list(set(row["file_path"] for row in result.data if row.get("file_path")))
        return sorted(files)

    def generate_tree_string(self, max_depth: int = 5) -> str:
        """
        Generate a tree-formatted string of the directory structure.

        Args:
            max_depth: Maximum depth to show

        Returns:
            Tree-formatted string
        """
        files = self.get_all_files()

        if not files:
            return "(empty project)"

        # Build tree structure
        tree = {}
        for file_path in files:
            parts = file_path.split("/")
            current = tree
            for part in parts[:-1]:  # directories
                if part not in current:
                    current[part] = {}
                current = current[part]
            # File (mark with None)
            current[parts[-1]] = None

        # Render tree
        lines = []
        self._render_tree(tree, lines, "", max_depth, 0)
        return "\n".join(lines)

    def _render_tree(
        self,
        node: dict,
        lines: list,
        prefix: str,
        max_depth: int,
        current_depth: int,
    ) -> None:
        """Recursively render tree to lines."""
        if current_depth >= max_depth:
            if node:
                lines.append(f"{prefix}... ({len(node)} more items)")
            return

        items = sorted(node.items(), key=lambda x: (x[1] is not None, x[0]))

        for i, (name, children) in enumerate(items):
            is_last = (i == len(items) - 1)
            connector = "└── " if is_last else "├── "
            extension = "    " if is_last else "│   "

            if children is None:
                # File
                lines.append(f"{prefix}{connector}{name}")
            else:
                # Directory
                lines.append(f"{prefix}{connector}{name}/")
                self._render_tree(
                    children,
                    lines,
                    prefix + extension,
                    max_depth,
                    current_depth + 1,
                )

    def count_file_types(self) -> dict[str, int]:
        """Count files by extension."""
        files = self.get_all_files()
        counts = defaultdict(int)

        for file_path in files:
            _, ext = os.path.splitext(file_path)
            if ext:
                counts[ext] += 1
            else:
                counts["(no extension)"] += 1

        return dict(sorted(counts.items(), key=lambda x: -x[1]))


class ClusterContextBuilder:
    """
    Builds context for cluster exploration.
    """

    def __init__(
        self,
        project_id: str,
        config: Optional[HotspotConfig] = None,
    ):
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

    def read_files(
        self,
        file_paths: list[str],
        max_chars_per_file: int = 5000,
        max_total_chars: int = 50000,
    ) -> dict[str, str]:
        """
        Read multiple files with size limits.

        Args:
            file_paths: List of file paths to read
            max_chars_per_file: Max characters per file
            max_total_chars: Max total characters

        Returns:
            Dict mapping file_path -> content
        """
        contents = {}
        total_chars = 0

        for file_path in file_paths:
            if total_chars >= max_total_chars:
                break

            result = self.client.table("code_chunks").select(
                "content"
            ).eq("project_id", self.project_id).eq(
                "file_path", file_path
            ).eq("chunk_type", "whole_file").execute()

            if result.data:
                content = result.data[0].get("content", "")

                # Truncate if needed
                remaining = max_total_chars - total_chars
                max_for_this_file = min(max_chars_per_file, remaining)

                if len(content) > max_for_this_file:
                    content = content[:max_for_this_file] + "\n... (truncated)"

                contents[file_path] = content
                total_chars += len(content)

        return contents

    def build_cluster_context(
        self,
        cluster_id: str,
        cluster_files: list[str],
        existing_components: list[dict],
        active_hotspots: list[dict],
        architecture_summary: str,
        file_structure: str,
        max_total_chars: int = 50000,
    ) -> dict:
        """
        Build complete context for exploring a cluster.

        Args:
            cluster_id: ID of the cluster
            cluster_files: Files in the cluster
            existing_components: Components discovered so far
            active_hotspots: Active hotspots that might be resolved
            architecture_summary: Current architecture understanding
            file_structure: File tree string

        Returns:
            Context dict for the exploration prompt
        """
        # Read file contents
        file_contents = self.read_files(
            cluster_files,
            max_chars_per_file=5000,
            max_total_chars=max_total_chars,
        )

        return {
            "cluster_id": cluster_id,
            "file_contents": file_contents,
            "existing_components": existing_components,
            "active_hotspots": active_hotspots,
            "architecture_so_far": architecture_summary,
            "file_structure": file_structure,
        }
