import os
import time
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict, deque
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from dotenv import load_dotenv
from neo4j import GraphDatabase
from pinecone import Pinecone
from codegraph.codegraph.config import get_language_type
import dotenv
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

dotenv.load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class FileRelevanceScorer:
    """Scores file relevance based on Neo4j graph properties."""
    
    def __init__(self, driver):
        """
        Initialize the file relevance scorer.

        Args:
            driver: Neo4j driver instance
        """
        self.driver = driver
        self._graph_type = None  # 'python' or 'javascript'

    def _detect_graph_type(self, session=None):
        """
        Detect whether we're dealing with a Python or JavaScript/TypeScript knowledge graph.
        Uses the 'language' property in the REPOSITORY node with relationship check as fallback.
        
        Args:
            session: Neo4j session (optional, used for backward compatibility)
            
        Returns:
            str: 'python' or 'javascript'
        """
        if self._graph_type is None:
            # Use the centralized language detection function
            self._graph_type = get_language_type()
            logger.info(f"Using detected language type: {self._graph_type}")
            
        return self._graph_type

    def compute_file_scores(self) -> Dict[str, float]:
        """
        Compute relevance scores for all files in the codebase using the formula:
        
        FileSignificance(module) = 
            3 * InDegree(module) + 
            1 * OutDegree(module) + 
            2 * ContentRichness(module)
            
        Each component is normalized against all other files in the codebase.
            
        Returns a dictionary mapping file paths to their overall relevance scores (0-1).
        """
        with self.driver.session() as session:
            try:
                scores = self._calculate_significance_scores(session)
                logger.info(f"Computed significance scores for {len(scores)} files")
                return scores
            except Exception as e:
                logger.error(f"Error computing significance scores: {str(e)}")
                import traceback
                logger.error(traceback.format_exc())
        
        # Absolute fallback - just assign 1.0 to all files we can find
        logger.warning("Scoring failed, assigning default scores")
        default_scores = {}
        try:
            with self.driver.session() as session:
                query = "MATCH (m:MODULE) RETURN m.file_path AS file_path"
                records = session.run(query)
                for r in records:
                    file_path = r["file_path"]
                    if file_path:
                        default_scores[file_path] = 1.0
                
                if default_scores:
                    logger.info(f"Created default scores for {len(default_scores)} files")
                    return default_scores
        except Exception as e:
            logger.error(f"Error creating default scores: {str(e)}")
            
        # Nothing worked, return empty dict
        logger.error("Could not create any scores")
        return {}
        
    def _calculate_significance_scores(self, session) -> Dict[str, float]:
        """
        Calculate file significance using the formula:
        
        FileSignificance(module) = 
            3 * InDegree(module) + 
            1 * OutDegree(module) + 
            2 * ContentRichness(module) +
            1 * LineCount(module)
        
        Where:
        - InDegree: Number of modules that depend on this module (incoming dependencies)
        - OutDegree: Number of modules this module depends on (outgoing dependencies)
        - ContentRichness: Sum of classes and functions contained in the module
        - LineCount: Number of lines of code in the module (normalized)
        
        Each component is normalized against all other files in the codebase.
        
        Args:
            session: Neo4j session
            
        Returns:
            Dictionary mapping file paths to normalized scores
        """
        logger.info("Computing file significance using weighted formula with normalization...")
        
        # Detect whether we're dealing with a Python or JavaScript/TypeScript knowledge graph
        graph_type = self._detect_graph_type(session)
        
        # Use the appropriate relationship types based on the graph type
        if graph_type == 'javascript':
            # JavaScript/TypeScript relationship types
            in_rel = "IMPORTS_FROM"
            out_rel = "IMPORTS_FROM"
        else:
            # Python relationship types
            in_rel = "DEPENDS_ON"
            out_rel = "DEPENDS_ON"
        
        # Comprehensive query to get all metrics needed for the formula
        query = f"""
        MATCH (m:MODULE)
        WHERE m.file_path IS NOT NULL
        
        // InDegree - modules depending on this one
        OPTIONAL MATCH (other:MODULE)-[:{in_rel}]->(m)
        WITH m, count(DISTINCT other) AS inDegree
        
        // OutDegree - modules this one depends on
        OPTIONAL MATCH (m)-[:{out_rel}]->(dep:MODULE)
        WITH m, inDegree, count(DISTINCT dep) AS outDegree
        
        // Classes in the module
        OPTIONAL MATCH (m)-[:CONTAINS]->(c:CLASS)
        WITH m, inDegree, outDegree, count(DISTINCT c) AS classCount
        
        // Functions in the module
        OPTIONAL MATCH (m)-[:CONTAINS]->(f:FUNCTION)
        WITH m, inDegree, outDegree, classCount, count(DISTINCT f) AS functionCount
        
        // Calculate ContentRichness as sum of classes and functions
        WITH m, inDegree, outDegree, (classCount + functionCount) AS contentRichness
        
        // Get line count if available
        RETURN m.file_path AS file_path, inDegree, outDegree, contentRichness, 
               CASE WHEN m.line_count IS NOT NULL THEN m.line_count ELSE 0 END AS lineCount
        """
        
        records = list(session.run(query))
        
        if not records:
            logger.warning("No modules found in query")
            return {}
            
        # Extract raw metrics for all files
        file_metrics = {}
        all_in_degrees = []
        all_out_degrees = []
        all_content_richness = []
        all_line_counts = []

        for r in records:
            file_path = r["file_path"]
            if not file_path:
                continue
                
            in_degree = r["inDegree"]
            out_degree = r["outDegree"]
            content_richness = r["contentRichness"]
            line_count = r["lineCount"]
            
            file_metrics[file_path] = (in_degree, out_degree, content_richness, line_count)
            all_in_degrees.append(in_degree)
            all_out_degrees.append(out_degree)
            all_content_richness.append(content_richness)
            all_line_counts.append(line_count)
        
        # Handle empty results
        if not file_metrics:
            logger.warning("No valid modules found")
            return {}
        
        # Calculate max values for normalization
        max_in_degree = max(all_in_degrees) if all_in_degrees else 1
        max_out_degree = max(all_out_degrees) if all_out_degrees else 1
        max_content_richness = max(all_content_richness) if all_content_richness else 1
        max_line_count = max(all_line_counts) if all_line_counts else 1
        
        # Avoid division by zero
        max_in_degree = max(max_in_degree, 1)
        max_out_degree = max(max_out_degree, 1)
        max_content_richness = max(max_content_richness, 1)
        max_line_count = max(max_line_count, 1)
        
        # Log normalization factors
        logger.info(f"Normalization factors - Max InDegree: {max_in_degree}, Max OutDegree: {max_out_degree}, " 
                   f"Max ContentRichness: {max_content_richness}, Max LineCount: {max_line_count}")
        
        # Calculate normalized scores
        significance_scores = {}
        
        for file_path, (in_degree, out_degree, content_richness, line_count) in file_metrics.items():
            # Normalize each component
            norm_in_degree = in_degree / max_in_degree
            norm_out_degree = out_degree / max_out_degree
            norm_content_richness = content_richness / max_content_richness
            norm_line_count = line_count / max_line_count
            
            # Apply formula with weights to normalized components
            score = (3 * norm_in_degree) + (1 * norm_out_degree) + (2 * norm_content_richness) + (1 * norm_line_count)
            
            # Store the final score
            significance_scores[file_path] = score
        
        # Normalize final scores to 0-1 range for consistency
        max_score = max(significance_scores.values()) if significance_scores else 1
        if max_score > 0:
            for file_path in significance_scores:
                significance_scores[file_path] /= max_score
        
        # Log statistics
        if significance_scores:
            score_values = list(significance_scores.values())
            min_score = min(score_values)
            max_score = max(score_values)
            avg_score = sum(score_values) / len(score_values)
            logger.info(f"Score stats: Min={min_score:.4f}, Max={max_score:.4f}, Avg={avg_score:.4f}")
            
            # Log top files
            top_files = sorted(significance_scores.items(), key=lambda x: x[1], reverse=True)[:5]
            if top_files:
                formatted_files = []
                for fp, score in top_files:
                    filename = fp.split('/')[-1]
                    formatted_files.append(f"{filename}({score:.4f})")
                logger.info(f"Top files: {', '.join(formatted_files)}")
            
            # Log formula components for top files
            logger.info("Top files with normalized components (InDegree, OutDegree, ContentRichness, LineCount):")
            for file_path, score in top_files:
                raw_in_degree, raw_out_degree, raw_content_richness, raw_line_count = file_metrics[file_path]
                norm_in_degree = raw_in_degree / max_in_degree
                norm_out_degree = raw_out_degree / max_out_degree
                norm_content_richness = raw_content_richness / max_content_richness
                norm_line_count = raw_line_count / max_line_count
                
                filename = file_path.split('/')[-1]
                logger.info(f"  {filename}: InDegree={norm_in_degree:.4f} ({raw_in_degree}), "
                           f"OutDegree={norm_out_degree:.4f} ({raw_out_degree}), "
                           f"ContentRichness={norm_content_richness:.4f} ({raw_content_richness}), "
                           f"LineCount={norm_line_count:.4f} ({raw_line_count})")
        
        return significance_scores


class CodeEmbeddingClusterer:
    """Clusters code files based on their embeddings and identifies key files."""
    
    def __init__(self, neo4j_driver, pinecone_index_name="codegraph-code", 
                 eps=0.3, min_samples=2, reduced_dimensions=50, 
                 metric='euclidean', random_state=42,
                 auto_tune_parameters=True):
        """
        Initialize the code embedding clusterer.
        
        Args:
            neo4j_driver: Neo4j driver instance
            pinecone_index_name: Name of the Pinecone index containing code embeddings
            eps: DBSCAN epsilon parameter (maximum distance between samples)
            min_samples: DBSCAN min_samples parameter (min points to form dense region)
            reduced_dimensions: Number of dimensions to reduce embeddings to before clustering
            metric: Distance metric for DBSCAN ('euclidean' or 'cosine')
            random_state: Random seed for PCA/t-SNE reproducibility
            auto_tune_parameters: Whether to automatically adjust clustering parameters based on codebase size
        """
        self.driver = neo4j_driver
        self.pinecone_index_name = pinecone_index_name
        self.base_eps = eps
        self.base_min_samples = min_samples
        self.reduced_dimensions = reduced_dimensions
        self.metric = metric
        self.random_state = random_state
        self.file_scorer = FileRelevanceScorer(neo4j_driver)
        self.auto_tune_parameters = auto_tune_parameters
        self._graph_type = None  # 'python' or 'javascript'
        
        # Store PCA model for potential reuse
        self.pca = None
        # Store original and reduced embeddings for visualization
        self.original_embeddings = {}
        self.reduced_embeddings = {}
        self.file_paths = []
        self.cluster_labels = None
        self.distance_matrix = None
        
        # Parameters for multi-layered clustering
        self.max_cluster_layers = 3  # Maximum depth of hierarchy
        self.max_top_level_clusters = 15  # Maximum number of top-level clusters
        
    def _detect_graph_type(self, session=None):
        """
        Detect whether we're dealing with a Python or JavaScript/TypeScript knowledge graph.
        Reuses the detection logic from FileRelevanceScorer.
        
        Args:
            session: Neo4j session (optional, used for backward compatibility)
            
        Returns:
            str: 'python' or 'javascript'
        """
        # Reuse the result from FileRelevanceScorer if available
        if hasattr(self.file_scorer, '_graph_type') and self.file_scorer._graph_type is not None:
            self._graph_type = self.file_scorer._graph_type
            return self._graph_type
        
        # Otherwise detect it ourselves
        if self._graph_type is None:
            self._graph_type = get_language_type()
            logger.info(f"Using detected language type: {self._graph_type}")
        
        return self._graph_type
    
    def _compute_adaptive_parameters(self, num_files):
        """
        Compute adaptive clustering parameters based on codebase size.
        
        Args:
            num_files: Number of files to cluster
            
        Returns:
            tuple: (eps, min_samples, target_clusters, max_subcluster_depth)
        """
        # Scale epsilon inversely with dataset size - larger datasets need smaller eps
        if num_files < 50:
            # Small codebase: more lenient clustering
            eps = self.base_eps * 1.2
            min_samples = max(2, int(num_files * 0.04))  # At least 2, up to 4% of files
            target_clusters = max(3, min(8, num_files // 10))
            max_subcluster_depth = 1
        elif num_files < 200:
            # Medium codebase
            eps = self.base_eps
            min_samples = max(2, int(num_files * 0.03))  # 3% of files
            target_clusters = max(5, min(12, num_files // 20))
            max_subcluster_depth = 2
        elif num_files < 500:
            # Large codebase
            eps = self.base_eps * 0.8
            min_samples = max(3, int(num_files * 0.02))  # 2% of files
            target_clusters = max(8, min(15, num_files // 30))
            max_subcluster_depth = 2
        elif num_files < 1000:
            # Very large codebase
            eps = self.base_eps * 0.7
            min_samples = max(3, int(num_files * 0.015))  # 1.5% of files
            target_clusters = max(10, min(20, num_files // 40))
            max_subcluster_depth = 3
        else:
            # Massive codebase
            eps = self.base_eps * 0.6
            min_samples = max(5, int(num_files * 0.01))  # 1% of files
            target_clusters = max(15, min(25, num_files // 50))
            max_subcluster_depth = 3
        
        # Language-specific adjustments
        # We'll apply these adjustments at the caller level
        # to keep this function focused on codebase size only
        
        # Log adaptive parameters
        logger.info(f"Adaptive clustering parameters for {num_files} files:")
        logger.info(f"  eps: {eps:.3f}, min_samples: {min_samples}")
        logger.info(f"  target_clusters: {target_clusters}, max_depth: {max_subcluster_depth}")
        
        return eps, min_samples, target_clusters, max_subcluster_depth

    def _compute_distance_matrix(self, X):
        """
        Compute and cache the pairwise distance matrix for the embeddings.
        
        Args:
            X: Embedding matrix
            
        Returns:
            distance_matrix: Pairwise distance matrix
        """
        from sklearn.metrics.pairwise import pairwise_distances
        
        # Only compute if not already cached
        if self.distance_matrix is None or self.distance_matrix.shape[0] != X.shape[0]:
            logger.info(f"Computing pairwise distances for {X.shape[0]} files...")
            self.distance_matrix = pairwise_distances(X, metric=self.metric)
        
        return self.distance_matrix

    def multi_layered_hierarchical_clustering(self, X, layer=0, parent_id="", 
                                             max_depth=2, indices=None):
        """
        Performs multi-layered hierarchical clustering with adaptive parameters.
        
        Args:
            X: Embedding matrix
            layer: Current layer/depth in the hierarchy (0 = top level)
            parent_id: ID of the parent cluster
            max_depth: Maximum depth of the hierarchy
            indices: Indices of points in this cluster (None for top level = all points)
            
        Returns:
            Dictionary mapping hierarchical cluster IDs to file lists
        """
        from sklearn.cluster import AgglomerativeClustering
        
        # Base case: we've reached maximum depth or have too few points to cluster further
        if indices is None:
            indices = np.arange(X.shape[0])
            subset_X = X
            num_points = X.shape[0]
            prefix = ""
        else:
            subset_X = X[indices]
            num_points = len(indices)
            prefix = f"{parent_id}."
        
        # Don't subdivide if too few points or we're at max depth
        if num_points < max(5, self.base_min_samples * 2) or layer >= max_depth:
            return {parent_id or "0": [self.file_paths[i] for i in indices]}
            
        # Determine number of clusters at this level
        if layer == 0:  # Top level
            _, _, n_clusters, _ = self._compute_adaptive_parameters(num_points)
        else:
            # For lower levels, use fewer clusters
            n_clusters = max(2, min(8, num_points // 10))  # Scale with subset size
            
        # Apply agglomerative clustering to this subset
        logger.info(f"Layer {layer}: Clustering {num_points} points into {n_clusters} clusters")
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric=self.metric,
            linkage='ward' if self.metric == 'euclidean' else 'average'
        )
        
        # Fit on the subset
        labels = clustering.fit_predict(subset_X)
        
        # Build hierarchical result
        hierarchical_clusters = {}
        
        # Store files for each cluster at current level
        for i in range(n_clusters):
            cluster_indices = indices[labels == i]
            cluster_id = f"{prefix}{i}"
            
            # Store files in this cluster
            hierarchical_clusters[cluster_id] = [self.file_paths[idx] for idx in cluster_indices]
            
            # For large enough clusters, continue subdividing
            if len(cluster_indices) >= max(5, self.base_min_samples * 2) and layer < max_depth:
                # Recursively cluster this subset
                subcluster_results = self.multi_layered_hierarchical_clustering(
                    X,
                    layer=layer+1,
                    parent_id=cluster_id,
                    max_depth=max_depth,
                    indices=cluster_indices
                )
                
                # Add subclusters to result
                hierarchical_clusters.update(subcluster_results)
        
        return hierarchical_clusters

    def compute_optimal_eps(self, X, n_samples=1000):
        """
        Compute an optimal epsilon parameter for DBSCAN using k-distance analysis.
        
        Args:
            X: Embedding matrix
            n_samples: Maximum number of samples to use for k-distance calculation
            
        Returns:
            float: Estimated optimal epsilon value
        """
        from sklearn.neighbors import NearestNeighbors
        import numpy as np
        
        # For large datasets, use a subset for efficiency
        if X.shape[0] > n_samples:
            logger.info(f"Using {n_samples} random samples to estimate optimal eps")
            np.random.seed(self.random_state)
            indices = np.random.choice(X.shape[0], n_samples, replace=False)
            X_subset = X[indices]
        else:
            X_subset = X
        
        # Calculate distances to the k nearest neighbors
        k = min(self.base_min_samples, X_subset.shape[0] // 10)
        k = max(3, k)  # Use at least 3 neighbors
        
        logger.info(f"Computing {k}-distance for {X_subset.shape[0]} points to find optimal eps")
        nbrs = NearestNeighbors(n_neighbors=k, metric=self.metric).fit(X_subset)
        distances, _ = nbrs.kneighbors(X_subset)
        
        # Sort the k-distances (use the k-th distance)
        k_distances = distances[:, k-1]
        k_distances.sort()
        
        # Find the "elbow" in the k-distance plot (point of maximum curvature)
        # We'll use a simple approximation: find where the 2nd derivative is maximum
        if len(k_distances) > 10:
            # Calculate 1st differences
            diffs = np.diff(k_distances)
            # Calculate 2nd differences
            diffs2 = np.diff(diffs)
            
            # Find the point with maximum 2nd difference
            # (we use 3: to avoid boundary effects)
            elbow_idx = np.argmax(diffs2[3:]) + 3
            
            # Use the corresponding k-distance as epsilon
            optimal_eps = k_distances[elbow_idx]
            
            # Sanity check: make sure the optimal_eps is between reasonable bounds
            min_eps = np.percentile(k_distances, 10)  # 10th percentile
            max_eps = np.percentile(k_distances, 60)  # 60th percentile
            
            optimal_eps = max(min_eps, min(max_eps, optimal_eps))
            
            logger.info(f"Estimated optimal eps: {optimal_eps:.4f} (elbow at {elbow_idx}/{len(k_distances)})")
        else:
            # For very small datasets, use a default value based on the average distance
            optimal_eps = np.mean(k_distances) * 0.8
            logger.info(f"Small dataset, using average k-distance: {optimal_eps:.4f}")
        
        return optimal_eps

    def smart_hierarchical_clustering(self, base_clusters=5) -> Dict[str, List[str]]:
        """
        Performs smart multi-layered hierarchical clustering with adaptive parameters 
        based on codebase size.
        
        JavaScript codebases use different clustering parameters than Python codebases
        to account for their typically different file structure patterns.
        
        Args:
            base_clusters: Base number of top-level clusters (for backward compatibility)
            
        Returns:
            Dictionary with hierarchical cluster IDs mapping to file lists
        """
        if not self.reduced_embeddings:
            self.get_embeddings_from_pinecone()
            
        if not self.reduced_embeddings:
            logger.warning("No embeddings found. Cannot perform clustering.")
            return {}
            
        # Convert embeddings dictionary to array
        self.file_paths = list(self.reduced_embeddings.keys())
        X = np.array(list(self.reduced_embeddings.values()))
        
        # Get number of files
        num_files = len(self.file_paths)
        logger.info(f"Starting smart hierarchical clustering for {num_files} files")
        
        # Apply language-specific adjustments to clustering parameters
        language_type = self._detect_graph_type()
        
        # Determine adaptive parameters based on codebase size and language
        if self.auto_tune_parameters:
            eps, min_samples, target_clusters, max_depth = self._compute_adaptive_parameters(num_files)
            
            # Apply language-specific adjustments
            if language_type == 'javascript':
                # JavaScript codebases typically have more smaller files
                # Use more clusters with smaller minimum samples
                target_clusters = int(target_clusters * 1.3)  # 30% more clusters
                min_samples = max(2, int(min_samples * 0.8))  # 20% fewer samples per cluster
                eps = eps * 0.9  # 10% smaller distance threshold for tighter clusters
                logger.info(f"Adjusted clustering parameters for JavaScript: "
                           f"eps={eps:.3f}, min_samples={min_samples}, target_clusters={target_clusters}")
            else:
                # Keep parameters as calculated for Python
                logger.info(f"Using standard clustering parameters for Python: "
                           f"eps={eps:.3f}, min_samples={min_samples}, target_clusters={target_clusters}")
            
            # Override target_clusters with base_clusters if provided (for backward compatibility)
            if base_clusters is not None:
                logger.info(f"Using provided base_clusters={base_clusters} instead of auto-calculated {target_clusters}")
                target_clusters = base_clusters
            
            # For large codebases, also try to compute optimal epsilon
            if num_files > 100:
                computed_eps = self.compute_optimal_eps(X)
                # Use a weighted average: 60% computed, 40% adaptive
                eps = 0.6 * computed_eps + 0.4 * eps
                logger.info(f"Final eps after optimal calculation: {eps:.4f}")
        else:
            eps = self.base_eps
            min_samples = self.base_min_samples
            target_clusters = base_clusters  # Use provided base_clusters
            max_depth = self.max_cluster_layers
        
        # For VERY large codebases (1000+ files), use multi-layered hierarchical clustering
        if num_files > 1000:
            logger.info(f"Using multi-layered hierarchical clustering for large codebase ({num_files} files)")
            return self.multi_layered_hierarchical_clustering(
                X, 
                max_depth=max_depth
            )
        
        # For medium and large codebases, use standard hierarchical clustering
        if num_files > 200:
            logger.info(f"Using standard hierarchical clustering with {target_clusters} base clusters")
            from sklearn.cluster import AgglomerativeClustering
            
            # Use agglomerative clustering for the initial top-level clustering
            clustering = AgglomerativeClustering(
                n_clusters=target_clusters,
                metric=self.metric,
                linkage='ward' if self.metric == 'euclidean' else 'average'
            )
            
            labels = clustering.fit_predict(X)
            
            # Convert to dictionary mapping cluster IDs to files
            clusters = {}
            for i, label in enumerate(labels):
                cluster_id = str(label)
                if cluster_id not in clusters:
                    clusters[cluster_id] = []
                clusters[cluster_id].append(self.file_paths[i])
            
            # Calculate subcluster depth based on cluster sizes
            max_cluster_size = max(len(files) for files in clusters.values())
            subcluster_depth = 1
            if max_cluster_size > 40:
                subcluster_depth = 2
            if max_cluster_size > 100:
                subcluster_depth = 3
                
            logger.info(f"Largest cluster has {max_cluster_size} files, using subcluster depth {subcluster_depth}")
            
            # Create subclusters for large clusters
            result = {}
            for cluster_id, files in clusters.items():
                result[cluster_id] = files
                
                # Check if this cluster should be subdivided
                if len(files) > max(20, num_files // 20) and subcluster_depth > 0:
                    # Get indices of files in this cluster
                    indices = [i for i, fp in enumerate(self.file_paths) if fp in files]
                    
                    # Recursively cluster this subset
                    subclusters = self.multi_layered_hierarchical_clustering(
                        X,
                        layer=1,
                        parent_id=cluster_id,
                        max_depth=subcluster_depth,
                        indices=np.array(indices)
                    )
                    
                    # Add subclusters, excluding the parent since we already added it
                    for sub_id, sub_files in subclusters.items():
                        if sub_id != cluster_id:
                            result[sub_id] = sub_files
            
            return result
        
        # For smaller codebases (≤200 files), use the original hierarchical clustering method
        logger.info(f"Using original hierarchical clustering with {target_clusters} base clusters")
        return self.hierarchical_clustering(
            X, 
            n_clusters=target_clusters, 
            create_subclusters=True
        )
    
    def get_embeddings_from_pinecone(self) -> Dict[str, np.ndarray]:
        """
        Retrieve code embeddings from Pinecone and reduce their dimensionality.
        Returns a dictionary mapping file paths to their reduced embeddings.
        """
        logger.info(f"Retrieving code embeddings from Pinecone index '{self.pinecone_index_name}'...")
        
        try:
            # Initialize Pinecone client
            api_key = os.environ.get("PINECONE_API_KEY")
            if not api_key:
                logger.error("PINECONE_API_KEY environment variable not found")
                raise ValueError("PINECONE_API_KEY environment variable not found")
            
            pc = Pinecone(api_key=api_key)
            
            # Check if index exists
            try:
                indexes = pc.list_indexes()
                index_names = [idx.name for idx in indexes]
                logger.info(f"Available Pinecone indexes: {index_names}")
                
                if self.pinecone_index_name not in index_names:
                    logger.error(f"Pinecone index '{self.pinecone_index_name}' not found in available indexes: {index_names}")
                    return {}
            except Exception as e:
                logger.error(f"Failed to list Pinecone indexes: {str(e)}")
                raise
            
            # Connect to the index
            index = pc.Index(self.pinecone_index_name)
            
            # Get index stats to check if it has any vectors
            try:
                stats = index.describe_index_stats()
                total_vectors = stats.total_vector_count
                logger.info(f"Pinecone index '{self.pinecone_index_name}' contains {total_vectors} total vectors")
                
                if total_vectors == 0:
                    logger.warning("Pinecone index is empty - no vectors to retrieve")
                    return {}
            except Exception as e:
                logger.error(f"Failed to get index stats: {str(e)}")
                # Continue anyway since some older Pinecone indexes might not support this API
            
            # Query all vectors - NO filter to ensure we get everything
            logger.info("Querying Pinecone for code embeddings without filters...")
            
            try:
                query_response = index.query(
                    vector=[0] * 1536,  # Dummy vector to fetch all
                    top_k=10000,        # Adjust based on your codebase size
                    include_metadata=True,
                    include_values=True
                )
                
                match_count = len(query_response.matches)
                logger.info(f"Query returned {match_count} total matches")
                
                if match_count == 0:
                    logger.warning("No matches found in Pinecone index")
                    return {}
                
                # Process embeddings, keeping only code embeddings (not documentation)
                self.original_embeddings = {}
                
                for match in query_response.matches:
                    # Handle different ID formats
                    file_path = match.id
                    entry_type = None
                    
                    # Parse ID to extract file path and entry type
                    if "::" in file_path:
                        parts = file_path.split("::")
                        file_path = parts[0]
                        entry_type = parts[1] if len(parts) > 1 else None
                    
                    # Skip documentation entries
                    if entry_type == "docs":
                        continue
                        
                    # Also check metadata if available
                    metadata = match.metadata if hasattr(match, 'metadata') else {}
                    if metadata and metadata.get("type") == "documentation":
                        continue
                    
                    # Only include entries with values
                    if hasattr(match, 'values') and match.values:
                        self.original_embeddings[file_path] = np.array(match.values)
                
                logger.info(f"Extracted {len(self.original_embeddings)} code embeddings from {match_count} total matches")
                
                # If we have at least some embeddings, perform dimensionality reduction
                if self.original_embeddings:
                    # Extract embeddings as a matrix
                    self.file_paths = list(self.original_embeddings.keys())
                    embedding_matrix = np.array([self.original_embeddings[fp] for fp in self.file_paths])
                    
                    # Check for NaN values
                    if np.isnan(embedding_matrix).any():
                        logger.warning("NaN values detected in embeddings. Replacing with zeros.")
                        embedding_matrix = np.nan_to_num(embedding_matrix)
                    
                    # Apply PCA for dimensionality reduction
                    try:
                        self.pca = PCA(n_components=self.reduced_dimensions, random_state=self.random_state)
                        reduced_embeddings_matrix = self.pca.fit_transform(embedding_matrix)
                        
                        # Convert back to dictionary
                        self.reduced_embeddings = {}
                        for i, file_path in enumerate(self.file_paths):
                            self.reduced_embeddings[file_path] = reduced_embeddings_matrix[i]
                            
                        # Report explained variance
                        explained_variance = sum(self.pca.explained_variance_ratio_) * 100
                        logger.info(f"Dimensionality reduction complete. Explained variance: {explained_variance:.2f}%")
                        
                        return self.reduced_embeddings
                    except Exception as e:
                        logger.error(f"Failed during PCA dimensionality reduction: {str(e)}")
                        # If PCA fails, return original embeddings
                        logger.info("Falling back to original embeddings without dimensionality reduction")
                        return self.original_embeddings
                else:
                    logger.warning("No code embeddings found in Pinecone (found only documentation)")
                    return {}
                    
            except Exception as e:
                logger.error(f"Failed to query Pinecone: {str(e)}")
                raise
                
        except Exception as e:
            logger.error(f"Error retrieving embeddings from Pinecone: {str(e)}")
            logger.debug(f"Stack trace:", exc_info=True)
            # Return empty dict to allow fallbacks defined in the caller
            return {}
    
    def _generate_synthetic_embeddings(self) -> Dict[str, np.ndarray]:
        """
        Create synthetic embeddings based on file contents in Neo4j when Pinecone has no embeddings.
        This is a fallback method when Pinecone indexing has failed or not completed.
        
        Returns:
            Dictionary mapping file paths to synthetic embeddings
        """
        logger.info("Generating synthetic embeddings from Neo4j data...")
        synthetic_embeddings = {}
        
        try:
            # Connect to Neo4j to get file data
            with self.driver.session() as session:
                # Query to get all MODULE nodes with code
                query = """
                MATCH (m:MODULE) 
                WHERE m.file_path IS NOT NULL AND m.code IS NOT NULL
                RETURN m.file_path AS file_path, m.code AS code
                LIMIT 500  // Safety limit
                """
                result = session.run(query)
                modules = list(result)
                logger.info(f"Found {len(modules)} modules with code in Neo4j")
                
                if not modules:
                    logger.error("No modules found in Neo4j for synthetic embeddings")
                    return {}
                
                # Create a random number generator with fixed seed for reproducibility
                rng = np.random.RandomState(42)
                
                # First, create random base embeddings for each file extension type
                extensions = {}
                for record in modules:
                    file_path = record["file_path"]
                    ext = os.path.splitext(file_path)[1].lower() or ".unknown"
                    
                    if ext not in extensions:
                        # Create a random base embedding for this extension
                        extensions[ext] = rng.normal(0, 1, self.reduced_dimensions)
                        # Normalize to unit length
                        extensions[ext] = extensions[ext] / np.linalg.norm(extensions[ext])
                
                # Now create synthetic embeddings for each file
                for record in modules:
                    file_path = record["file_path"]
                    code = record["code"]
                    ext = os.path.splitext(file_path)[1].lower() or ".unknown"
                    
                    # Start with the base embedding for this file type
                    base = extensions[ext].copy()
                    
                    # Add some randomness based on file path and code length
                    path_seed = sum(ord(c) for c in file_path) % 10000
                    code_length = len(code) if code else 0
                    
                    # Create a file-specific random component
                    file_rng = np.random.RandomState(path_seed)
                    random_component = file_rng.normal(0, 0.5, self.reduced_dimensions)
                    
                    # Mix base and random component
                    embedding = base + random_component
                    
                    # Add a length factor (longer files are slightly different)
                    length_factor = np.log1p(code_length) / 10
                    length_component = file_rng.normal(0, length_factor, self.reduced_dimensions)
                    embedding += length_component
                    
                    # Normalize to unit length
                    embedding = embedding / np.linalg.norm(embedding)
                    
                    # Store the synthetic embedding
                    synthetic_embeddings[file_path] = embedding
                
                logger.info(f"Generated {len(synthetic_embeddings)} synthetic embeddings")
                return synthetic_embeddings
                
        except Exception as e:
            logger.error(f"Error generating synthetic embeddings: {str(e)}")
            return {}
    
    def _assign_noise_to_nearest_clusters(self, clusters: Dict[int, List[str]], X: np.ndarray) -> Dict[int, List[str]]:
        """
        Assigns noise points to their nearest cluster by distance.
        
        Args:
            clusters: Dictionary mapping cluster IDs to file paths
            X: Matrix of embeddings corresponding to self.file_paths
            
        Returns:
            Dictionary mapping cluster IDs to file paths with all noise points assigned
        """
        if -1 not in clusters:
            return clusters  # No noise points to assign
            
        # Create mapping from file path to embedding index
        file_to_index = {file_path: i for i, file_path in enumerate(self.file_paths)}
        
        # Get cluster centers
        cluster_centers = {}
        for cluster_id in clusters:
            if cluster_id == -1:
                continue  # Skip noise cluster
                
            # Get indices of files in this cluster
            indices = [file_to_index[file_path] for file_path in clusters[cluster_id]]
            
            # Calculate cluster center (centroid)
            cluster_centers[cluster_id] = np.mean(X[indices], axis=0)
        
        # No valid clusters found (all points were noise)
        if not cluster_centers:
            logger.warning("All points were classified as noise. Using hierarchical clustering instead.")
            return self.hierarchical_clustering(X, n_clusters=max(2, len(self.file_paths) // 20))
        
        # For each noise point, find the nearest cluster
        enhanced_clusters = {k: v.copy() for k, v in clusters.items() if k != -1}
        for noise_file in clusters[-1]:
            noise_idx = file_to_index[noise_file]
            noise_embedding = X[noise_idx]
            
            # Find nearest cluster center
            min_distance = float('inf')
            nearest_cluster = next(iter(cluster_centers.keys()))  # Default to first cluster
            
            for cluster_id, center in cluster_centers.items():
                distance = np.linalg.norm(noise_embedding - center)
                if distance < min_distance:
                    min_distance = distance
                    nearest_cluster = cluster_id
            
            # Assign to nearest cluster
            enhanced_clusters[nearest_cluster].append(noise_file)
        
        return enhanced_clusters
    
    def hierarchical_clustering(self, X, n_clusters=5, create_subclusters=True) -> Dict[str, List[str]]:
        """
        Perform hierarchical clustering to identify both top-level clusters and subclusters.
        Uses dynamic determination of subcluster count based on cluster structure.
        
        Args:
            X: Embedding matrix
            n_clusters: Number of top-level clusters to create
            create_subclusters: Whether to create subclusters within large clusters
            
        Returns:
            Dictionary mapping hierarchical cluster IDs to lists of file paths
        """
        from sklearn.cluster import AgglomerativeClustering
        import scipy.cluster.hierarchy as sch
        from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
        
        logger.info(f"Performing hierarchical clustering with {n_clusters} top-level clusters")
        
        # Use agglomerative clustering for top level with complete linkage
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters, 
            metric=self.metric,
            linkage='ward' if self.metric == 'euclidean' else 'average',
            compute_distances=True
        )
        
        labels = clustering.fit_predict(X)
        
        # Group files by initial cluster
        clusters = defaultdict(list)
        for file_path, label in zip(self.file_paths, labels):
            clusters[str(label)].append(file_path)  # Use string keys for hierarchy
        
        # If subclustering is not needed, return the top-level clusters
        if not create_subclusters:
            logger.info(f"Created {len(clusters)} top-level clusters")
            self.cluster_labels = labels
            return dict(clusters)
        
        # Identify clusters that should be subdivided using dynamic criteria
        hierarchical_clusters = {}
        
        for cluster_id, file_paths in clusters.items():
            cluster_size = len(file_paths)
            
            # Calculate the appropriate minimum subcluster size based on cluster size
            # Larger clusters can have larger subclusters
            min_subcluster_size = max(2, int(np.sqrt(cluster_size) / 2))
            
            # Determine if the cluster should be subdivided based on size 
            # and internal cohesion
            should_subdivide = cluster_size >= max(6, 3 * min_subcluster_size)
            
            if should_subdivide:
                # Get embedding indices for this cluster
                file_indices = [i for i, fp in enumerate(self.file_paths) if fp in file_paths]
                subcluster_X = X[file_indices]
                subcluster_files = [self.file_paths[i] for i in file_indices]
                
                # Dynamically determine optimal number of subclusters
                n_subclusters = self._find_optimal_subcluster_count(
                    subcluster_X, 
                    min_clusters=2,
                    max_clusters=min(int(cluster_size / min_subcluster_size), int(np.sqrt(cluster_size) * 1.5))
                )
                
                # Only subcluster if we found a good number of subclusters
                if n_subclusters > 1:
                    logger.info(f"Subdividing cluster {cluster_id} with {cluster_size} files into {n_subclusters} subclusters")
                    
                    # Create subclusters with ward linkage for compact, equal-sized clusters
                    subcluster_model = AgglomerativeClustering(
                        n_clusters=n_subclusters, 
                        metric=self.metric,
                        linkage='ward' if self.metric == 'euclidean' else 'average'
                    )
                    sublabels = subcluster_model.fit_predict(subcluster_X)
                    
                    # Group files by subcluster
                    for file_path, sublabel in zip(subcluster_files, sublabels):
                        hierarchical_id = f"{cluster_id}.{sublabel}"
                        hierarchical_clusters.setdefault(hierarchical_id, []).append(file_path)
                    
                    # Check if subclustering was beneficial
                    subcluster_sizes = [len(hierarchical_clusters[f"{cluster_id}.{i}"]) for i in range(n_subclusters)]
                    balanced = self._check_subcluster_balance(subcluster_sizes)
                    
                    if balanced:
                        # Add a reference to the original cluster for convenience
                        hierarchical_clusters[cluster_id] = file_paths.copy()
                    else:
                        # If subclustering wasn't balanced, undo it
                        logger.info(f"Subclustering for cluster {cluster_id} was imbalanced, reverting to single cluster")
                        for i in range(n_subclusters):
                            hierarchical_clusters.pop(f"{cluster_id}.{i}", None)
                        hierarchical_clusters[cluster_id] = file_paths.copy()
                else:
                    # Keep as a single cluster if no good subclustering found
                    hierarchical_clusters[cluster_id] = file_paths.copy()
            else:
                # Keep small clusters as-is
                hierarchical_clusters[cluster_id] = file_paths.copy()
        
        # Count top-level clusters and subclusters
        top_clusters = len([cid for cid in hierarchical_clusters if "." not in cid])
        subclusters = len([cid for cid in hierarchical_clusters if "." in cid])
        logger.info(f"Created {top_clusters} top-level clusters and {subclusters} subclusters")
        
        return hierarchical_clusters
    
    def _check_subcluster_balance(self, cluster_sizes):
        """Check if subclusters have a reasonably balanced size distribution."""
        if not cluster_sizes:
            return False
            
        # Calculate size statistics
        total = sum(cluster_sizes)
        mean_size = total / len(cluster_sizes)
        
        # Check if any cluster is too small or too large
        for size in cluster_sizes:
            # Reject if any cluster has less than 15% of average size
            if size < 0.15 * mean_size:
                return False
            # Reject if any cluster has more than 70% of all points
            if size > 0.7 * total:
                return False
                
        return True
    
    def _find_optimal_subcluster_count(self, X, min_clusters=2, max_clusters=10):
        """
        Find the optimal number of subclusters using multiple validity indices.
        
        This uses a combination of silhouette score, Calinski-Harabasz index,
        and Davies-Bouldin index to determine the best number of clusters.
        """
        from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
        from sklearn.cluster import AgglomerativeClustering
        
        # Edge case - not enough data points
        if X.shape[0] < min_clusters * 2:
            return 1  # Not enough points to make meaningful subclusters
        
        # Cap max_clusters at reasonable value relative to data size
        max_clusters = min(max_clusters, X.shape[0] // 2)
        
        if max_clusters <= min_clusters:
            return min_clusters
        
        # Scores for each clustering quality metric
        scores = {
            'silhouette': [],
            'calinski': [],
            'davies': []
        }
        
        # Try different numbers of clusters
        for n in range(min_clusters, max_clusters + 1):
            try:
                model = AgglomerativeClustering(
                    n_clusters=n, 
                    metric=self.metric,
                    linkage='ward' if self.metric == 'euclidean' else 'average'
                )
                labels = model.fit_predict(X)
                
                # Only calculate scores if we have at least 2 valid clusters
                unique_labels = np.unique(labels)
                if len(unique_labels) < 2:
                    continue
                
                # Calculate various cluster validity indices
                sil_score = silhouette_score(X, labels, metric=self.metric)
                cal_score = calinski_harabasz_score(X, labels)
                dav_score = davies_bouldin_score(X, labels)
                
                scores['silhouette'].append((n, sil_score))
                scores['calinski'].append((n, cal_score))
                scores['davies'].append((n, dav_score))  # Lower is better for Davies-Bouldin
                
            except Exception as e:
                logger.warning(f"Error calculating scores for {n} subclusters: {str(e)}")
                continue
        
        # If we couldn't calculate scores, default to minimum
        if not scores['silhouette']:
            return min_clusters
        
        # Normalize scores to [0, 1] for each metric
        def normalize(score_list):
            if not score_list:
                return []
            values = [s for _, s in score_list]
            min_val, max_val = min(values), max(values)
            range_val = max_val - min_val if max_val > min_val else 1
            return [(n, (s - min_val) / range_val) for n, s in score_list]
        
        # For Davies-Bouldin, lower is better, so invert the scores
        davies_inverted = [(n, 1 - s) for n, s in scores['davies']]
        
        # Normalize all scores
        sil_norm = normalize(scores['silhouette'])
        cal_norm = normalize(scores['calinski'])
        dav_norm = normalize(davies_inverted)
        
        # Combine scores with equal weights
        combined_scores = {}
        
        for n, s in sil_norm:
            combined_scores[n] = s / 3
        
        for n, s in cal_norm:
            combined_scores[n] = combined_scores.get(n, 0) + s / 3
            
        for n, s in dav_norm:
            combined_scores[n] = combined_scores.get(n, 0) + s / 3
        
        # Find the best number of clusters
        best_n = max(combined_scores.items(), key=lambda x: x[1])[0]
        
        return best_n
    
    def get_key_files_per_cluster(self, n_base=3, scaling_factor=0.2, min_total_files=None, 
                                relevance_threshold=0.8, low_score_threshold=0.05) -> Dict[int, List[Tuple[str, float]]]:
        """
        Identify key files in each cluster based on relevance scores.
        Prioritizes clusters with high total relevance, selects all files from very high-scoring clusters.
        Selects very few files from clusters with low total scores.
        Handles edge cases where clusters may have all zero relevance scores.

        JavaScript codebases will select more files than Python codebases by using different scaling
        factors and minimums, as JavaScript projects typically have more smaller files.
        
        Args:
            n_base: Minimum number of files to select from each cluster
            scaling_factor: Scaling factor for relevance-based selection
            min_total_files: Minimum total files to select across all clusters (if None, will be determined automatically)
            relevance_threshold: Threshold to determine high-relevance clusters (top percentile)
            low_score_threshold: Threshold below which clusters are considered low relevance
            
        Returns:
            Dictionary mapping cluster IDs to lists of (file_path, score) tuples
        """
        # Get hierarchical clusters instead of flat clusters to properly handle subclusters
        clusters = self.smart_hierarchical_clustering()
        file_scores = self.file_scorer.compute_file_scores()
        
        # Skip noise cluster if present
        clusters = {cid: files for cid, files in clusters.items() if cid != -1}
        
        if not clusters:
            logger.warning("No valid clusters found for key file selection")
            return {}
            
        # Check total number of files in the codebase
        total_files_in_clusters = sum(len(files) for files in clusters.values())
        
        # Calculate appropriate file limits based on language and codebase size
        language_type = self._detect_graph_type()
        
        # Calculate min_total_files dynamically if not provided
        if min_total_files is None:
            min_total_files = self._calculate_dynamic_file_limit(total_files_in_clusters, language_type)
            logger.info(f"Calculated dynamic file limit: {min_total_files} files based on codebase size and language")
        
        # If the codebase has fewer files than min_total_files, select all files
        if total_files_in_clusters <= min_total_files:
            logger.info(f"Small codebase detected ({total_files_in_clusters} files < {min_total_files}). "
                        f"Selecting all files instead of applying selection algorithm.")
            
            # Create a selection with all files from all clusters
            all_files_selection = {}
            for cluster_id, files in clusters.items():
                all_files_selection[cluster_id] = [(fp, file_scores.get(fp, 0)) for fp in files]
            
            return all_files_selection
            
        # Apply language-specific scaling parameters
        language_type = self._detect_graph_type()
        
        # JavaScript codebases get more files selected
        if language_type == 'javascript':
            # Higher base values for JavaScript codebases
            n_base = max(5, n_base)  # At least 5 files per cluster (vs 3 for Python)
            scaling_factor = scaling_factor * 1.5  # 50% higher scaling factor
            # Lower threshold means more clusters considered high-relevance
            relevance_threshold = relevance_threshold * 0.9  # 10% lower threshold
            logger.info(f"Using JavaScript-specific parameters: n_base={n_base}, scaling_factor={scaling_factor}, "
                       f"min_total_files={min_total_files}, relevance_threshold={relevance_threshold}")
        else:
            # Keep original parameters for Python
            logger.info(f"Using Python-specific parameters: n_base={n_base}, scaling_factor={scaling_factor}, "
                       f"min_total_files={min_total_files}, relevance_threshold={relevance_threshold}")
            
        # First pass: calculate metrics for each cluster
        cluster_metrics = {}
        total_relevance_all_clusters = 0
        max_avg_score = 0
        max_total_score = 0
        total_files = 0
        non_zero_clusters = 0  # Count clusters with non-zero scores for fallback
        
        # First process top-level clusters and identify subclusters
        top_clusters = {}
        subclusters = {}
        for cid, file_paths in clusters.items():
            if "." in cid:  # This is a subcluster (e.g., "0.1")
                subclusters[cid] = file_paths
            else:  # This is a top-level cluster
                top_clusters[cid] = file_paths
        
        # Calculate metrics for each subcluster first, then for top-level clusters
        # This ensures subclusters are evaluated independently for high-relevance status
        for cluster_id, file_paths in {**subclusters, **top_clusters}.items():
            # Get scores for files in this cluster
            cluster_scores = [(fp, file_scores.get(fp, 0)) for fp in file_paths]
            
            # Calculate total and average relevance score for the cluster
            cluster_size = len(cluster_scores)
            total_score = sum(score for _, score in cluster_scores)
            avg_score = total_score / cluster_size if cluster_size > 0 else 0
            
            # Track overall metrics
            total_relevance_all_clusters += total_score
            max_avg_score = max(max_avg_score, avg_score)
            max_total_score = max(max_total_score, total_score)
            total_files += cluster_size
            
            # Count clusters with non-zero scores for fallback logic
            if avg_score > 0:
                non_zero_clusters += 1
            
            # Store metrics for this cluster
            cluster_metrics[cluster_id] = {
                "size": cluster_size,
                "total_score": total_score,
                "avg_score": avg_score,
                "scores": sorted(cluster_scores, key=lambda x: x[1], reverse=True),  # Sort by score descending
                "high_relevance": False,  # Will set this in the next pass
                "low_relevance": False,   # Will set this in the next pass
                "is_subcluster": "." in cluster_id,  # Track if it's a subcluster
                "has_non_zero_scores": avg_score > 0  # Track if cluster has any non-zero scores
            }
        
        # Calculate relevance ratio (compared to highest scoring cluster) for each cluster
        if max_total_score > 0:
            for cid, metrics in cluster_metrics.items():
                metrics["relevance_ratio"] = metrics["total_score"] / max_total_score
                
                # Identify low-relevance clusters (those with total score below threshold)
                # These will have minimal selection
                if metrics["relevance_ratio"] < low_score_threshold:
                    metrics["low_relevance"] = True
                    logger.info(f"Marking as low-relevance: Cluster {cid}, total score ratio: {metrics['relevance_ratio']:.4f}")
        else:
            # When all scores are zero, use size as the relevance metric
            logger.warning("All clusters have zero total score. Using size for relevance ratio.")
            max_size = max(metrics["size"] for metrics in cluster_metrics.values())
            for cid, metrics in cluster_metrics.items():
                metrics["relevance_ratio"] = metrics["size"] / max_size if max_size > 0 else 0
                
                # For zero-score case, mark small clusters as low relevance
                if metrics["relevance_ratio"] < 0.2:  # Less than 20% of largest cluster
                    metrics["low_relevance"] = True
                    logger.info(f"Marking as low-relevance based on size: Cluster {cid}, size ratio: {metrics['relevance_ratio']:.4f}")
        
        # Identify high-relevance clusters (clusters with avg score in top percentile)
        if cluster_metrics:
            # Log max average score for debugging
            logger.info(f"Maximum average score across all clusters: {max_avg_score:.4f}")
            
            # Special handling for the case where all clusters have zero scores
            if max_avg_score == 0:
                logger.warning("All clusters have average score of 0. Using alternative selection strategy.")
                # In this case, we'll mark clusters with the most files as high-relevance
                # This ensures we still select some files even when all scores are 0
                largest_cluster_size = max(metrics["size"] for metrics in cluster_metrics.values())
                for cid, metrics in cluster_metrics.items():
                    # Mark clusters that are at least 70% the size of the largest cluster
                    if metrics["size"] >= 0.7 * largest_cluster_size:
                        metrics["high_relevance"] = True
                        logger.info(f"Marking as high-relevance based on size: Cluster {cid}, size: {metrics['size']}")
            else:
                # Normal case - calculate threshold value based on max_avg_score
                threshold_value = max_avg_score * relevance_threshold
                logger.info(f"High-relevance threshold: {threshold_value:.4f}")
                
                # Prioritize subclusters when setting high-relevance status
                # Sort all clusters by average score
                sorted_by_avg = sorted(
                    [(cid, metrics["avg_score"]) for cid, metrics in cluster_metrics.items()],
                    key=lambda x: x[1], 
                    reverse=True
                )
                
                # Mark high-relevance clusters
                for cid, avg_score in sorted_by_avg:
                    if avg_score >= threshold_value:
                        cluster_metrics[cid]["high_relevance"] = True
                        logger.info(f"Marking as high-relevance: Cluster {cid}, avg score: {avg_score:.4f}, (threshold: {threshold_value:.4f})")
        
        # Calculate relevance weights, handling the case where total_relevance_all_clusters is 0
        if total_relevance_all_clusters > 0:
            for cid in cluster_metrics:
                metrics = cluster_metrics[cid]
                metrics["relevance_weight"] = metrics["total_score"] / total_relevance_all_clusters
        else:
            logger.warning("Total relevance across all clusters is 0. Using equal weights.")
            equal_weight = 1.0 / len(cluster_metrics) if cluster_metrics else 0
            for cid in cluster_metrics:
                cluster_metrics[cid]["relevance_weight"] = equal_weight
        
        # Second pass: determine how many files to select from each cluster
        selected_counts = {}
        total_selected = 0
        
        # Process subclusters first, then top-level clusters
        # This ensures subclusters are prioritized
        for cluster_id, metrics in sorted(
            cluster_metrics.items(), 
            key=lambda x: (not x[1]["is_subcluster"], -x[1]["relevance_ratio"])  # Sort: subclusters first, then by relevance ratio
        ):
            cluster_size = metrics["size"]
            is_subcluster = metrics["is_subcluster"]
            cluster_type = "subcluster" if is_subcluster else "cluster"
            
            # Size-based adjustment: smaller clusters need higher percentage selection
            size_adjustment = max(0.5, 1.0 - (cluster_size / 20))  # E.g., size=5 -> 0.75, size=10 -> 0.5
            
            if metrics["high_relevance"]:
                # For high-relevance clusters, select all files
                n_to_select = cluster_size
                logger.info(f"Selecting all {n_to_select} files from high-relevance {cluster_type} {cluster_id} "
                           f"(avg score: {metrics['avg_score']:.4f})")
            elif metrics["low_relevance"]:
                # For low-relevance clusters, select minimal number of files
                # Either 1 file or 10% of files, whichever is greater (but no more than n_base)
                minimal_selection = max(1, int(cluster_size * 0.1))
                n_to_select = min(minimal_selection, n_base, cluster_size)
                
                # For very small low-relevance clusters, we might select nothing or just the top file
                if cluster_size <= 3 and not is_subcluster:
                    n_to_select = min(1, cluster_size)  # Select at most 1 file
                    
                logger.info(f"Minimal selection of {n_to_select} files from low-relevance {cluster_type} {cluster_id} "
                           f"(relevance ratio: {metrics['relevance_ratio']:.4f})")
            else:
                # For regular clusters, select based on relevance ratio and size
                # Use relevance ratio as the primary factor in determining selection size
                relevance_adjustment = metrics["relevance_ratio"] * 2.0  # Double the effect of relevance
                relevance_factor = relevance_adjustment * scaling_factor * total_files
                
                # Score-based adjustment: higher avg scores get more files
                # Avoid division by zero when max_avg_score is 0
                if max_avg_score > 0:
                    score_adjustment = metrics["avg_score"] / max_avg_score
                else:
                    # When all scores are 0, use 1.0 as adjustment
                    score_adjustment = 1.0
                
                # Adjust the relevance selection based on size and score
                adjusted_relevance = relevance_factor * size_adjustment * score_adjustment
                relevance_selection = int(adjusted_relevance)
                
                # Determine base selection based on relevance ratio
                # More important clusters get a higher base selection
                scaled_base = max(1, int(n_base * metrics["relevance_ratio"] * 3))
                base_selection = min(scaled_base, cluster_size)
                
                # Combine and cap at cluster size
                n_to_select = min(base_selection + relevance_selection, cluster_size)
                
                # Ensure we select at least one file (or none for very low relevance)
                if metrics["relevance_ratio"] < low_score_threshold / 2:  # Extremely low relevance
                    n_to_select = min(1, n_to_select)  # At most 1 file
                else:
                    n_to_select = max(1, n_to_select)  # At least 1 file
                
                # For small high-scoring subclusters, select all files if they're close to threshold
                if is_subcluster and cluster_size <= 5 and (
                    (max_avg_score > 0 and metrics["avg_score"] >= threshold_value * 0.85) or
                    # Special case for all-zero scores: select all files from small subclusters
                    (max_avg_score == 0 and cluster_size <= 5)
                ):
                    n_to_select = cluster_size
                    logger.info(f"Small high-scoring subcluster {cluster_id}: selecting all {n_to_select} files " 
                               f"(avg score: {metrics['avg_score']:.4f}, near threshold)")
                else:
                    logger.info(f"Selecting {n_to_select} files from {cluster_type} {cluster_id} "
                           f"(size: {cluster_size}, relevance ratio: {metrics['relevance_ratio']:.4f})")
            
            selected_counts[cluster_id] = n_to_select
            total_selected += n_to_select
        
        # Third pass: ensure we meet the minimum total selection
        if total_selected < min_total_files:
            additional_needed = min_total_files - total_selected
            
            # Sort clusters by:
            # 1. Not low relevance (important clusters first)
            # 2. Relevance ratio (highest first)
            # 3. Subclusters before top-level clusters
            # Only consider clusters that aren't already fully selected
            remaining_clusters = [
                cid for cid, metrics in cluster_metrics.items() 
                if selected_counts[cid] < metrics["size"]
            ]
            
            # Custom sort order: prioritize non-zero clusters and higher relevance
            sort_key = lambda cid: (
                cluster_metrics[cid]["low_relevance"],         # Non-low-relevance first
                -cluster_metrics[cid]["relevance_ratio"],      # Highest relevance ratio first
                not cluster_metrics[cid]["is_subcluster"],     # Subclusters first
                cluster_metrics[cid]["size"]                   # Smaller clusters first
            )
                
            sorted_remaining = sorted(remaining_clusters, key=sort_key)
            
            # Distribute additional files across clusters
            remaining = additional_needed
            for cluster_id in sorted_remaining:
                if remaining <= 0:
                    break
                    
                metrics = cluster_metrics[cluster_id]
                cluster_size = metrics["size"]
                current_selection = selected_counts[cluster_id]
                
                # Skip or limit additions to low-relevance clusters
                if metrics["low_relevance"]:
                    # For low-relevance clusters, add at most 1 more file (if already selecting some)
                    if current_selection > 0 and current_selection < cluster_size:
                        to_take = 1
                        selected_counts[cluster_id] += to_take
                        remaining -= to_take
                        logger.info(f"Added 1 additional file from low-relevance {cluster_type} {cluster_id}")
                    continue
                
                # Calculate how many more files we can take from this cluster
                can_take = cluster_size - current_selection
                
                # Calculate how many we should take based on relevance ratio
                # More important clusters get more additional files
                relevance_bonus = max(1, int(remaining * metrics["relevance_ratio"] * 2))
                to_take = min(can_take, relevance_bonus, remaining)
                
                if to_take > 0:
                    selected_counts[cluster_id] += to_take
                    remaining -= to_take
                    
                    logger.info(f"Added {to_take} additional files from {'subcluster' if metrics['is_subcluster'] else 'cluster'} {cluster_id} "
                               f"to meet minimum selection requirement")
            
            # If we still haven't met the minimum, add from low-relevance clusters as a last resort
            if remaining > 0:
                low_relevance_clusters = [cid for cid in sorted_remaining 
                                         if cluster_metrics[cid]["low_relevance"] 
                                         and selected_counts[cid] < cluster_metrics[cid]["size"]]
                
                for cluster_id in low_relevance_clusters:
                    if remaining <= 0:
                        break
                        
                    metrics = cluster_metrics[cluster_id]
                    cluster_size = metrics["size"]
                    current_selection = selected_counts[cluster_id]
                    
                    # Take just enough to meet our minimum
                    can_take = cluster_size - current_selection
                    to_take = min(can_take, remaining)
                    
                    if to_take > 0:
                        selected_counts[cluster_id] += to_take
                        remaining -= to_take
                        
                        logger.info(f"Added {to_take} additional files from low-relevance cluster {cluster_id} "
                                  f"as last resort to meet minimum selection")
            
            if remaining > 0:
                logger.warning(f"Could not meet minimum selection of {min_total_files} files. "
                              f"Selected {min_total_files - remaining} files instead.")
        
        # Final pass: select the files
        key_files = {}
        final_total = 0
        
        for cluster_id, n_to_select in selected_counts.items():
            # Skip clusters where we decided to select 0 files
            if n_to_select <= 0:
                continue
                
            # When all scores are 0, use a special selection strategy
            if all(score == 0 for _, score in cluster_metrics[cluster_id]["scores"]):
                logger.info(f"All files in cluster {cluster_id} have score 0. Using file size-based selection.")
                
                # Use file path length as a proxy for importance (shorter paths are often more important)
                # This is just a fallback when no better signal is available
                sorted_by_path = sorted(
                    [(fp, len(fp.split('/')), s) for fp, s in cluster_metrics[cluster_id]["scores"]], 
                    key=lambda x: x[1]  # Sort by path length (shorter first)
                )
                alternative_selection = [(fp, s) for fp, _, s in sorted_by_path[:n_to_select]]
                key_files[cluster_id] = alternative_selection
            else:
                # Normal case - get the top n files by relevance score
                key_files[cluster_id] = cluster_metrics[cluster_id]["scores"][:n_to_select]
                
            final_total += len(key_files[cluster_id])
        
        # Generate cluster selection summary stats
        cluster_selection_stats = {}
        for cluster_type in ["high_relevance", "low_relevance", "normal"]:
            count = sum(1 for cid, metrics in cluster_metrics.items() 
                       if (cluster_type == "high_relevance" and metrics["high_relevance"]) or
                          (cluster_type == "low_relevance" and metrics["low_relevance"]) or
                          (cluster_type == "normal" and not metrics["high_relevance"] and not metrics["low_relevance"]))
            
            files_selected = sum(len(key_files.get(cid, [])) for cid, metrics in cluster_metrics.items() 
                               if (cluster_type == "high_relevance" and metrics["high_relevance"]) or
                                  (cluster_type == "low_relevance" and metrics["low_relevance"]) or
                                  (cluster_type == "normal" and not metrics["high_relevance"] and not metrics["low_relevance"]))
            
            cluster_selection_stats[cluster_type] = {
                "count": count,
                "files_selected": files_selected
            }
        
        logger.info(f"Selected a total of {final_total} key files across {len(key_files)} clusters")
        logger.info(f"High-relevance clusters: {cluster_selection_stats['high_relevance']['count']} clusters, "
                   f"{cluster_selection_stats['high_relevance']['files_selected']} files selected")
        logger.info(f"Normal clusters: {cluster_selection_stats['normal']['count']} clusters, "
                   f"{cluster_selection_stats['normal']['files_selected']} files selected")
        logger.info(f"Low-relevance clusters: {cluster_selection_stats['low_relevance']['count']} clusters, "
                   f"{cluster_selection_stats['low_relevance']['files_selected']} files selected")
            
        return key_files
    
    def _calculate_dynamic_file_limit(self, total_files, language_type=None):
        """
        Calculate a dynamic file limit based on codebase size and language type.
        
        Args:
            total_files: Total number of files in the codebase
            language_type: 'python', 'javascript', or None (will be detected if None)
            
        Returns:
            int: Calculated file limit
        """
        # If language_type is not provided, detect it
        if not language_type:
            language_type = self._detect_graph_type()
        
        # Set language-specific limits
        if language_type == 'javascript':
            # JavaScript/TypeScript limits
            min_limit = 15
            max_limit = 40
            logger.info(f"Using JavaScript/TypeScript limits: min={min_limit}, max={max_limit}")
        else:
            # Python limits
            min_limit = 10
            max_limit = 35
            logger.info(f"Using Python limits: min={min_limit}, max={max_limit}")
        
        # Calculate scaled limit based on codebase size
        # Small codebases (< 100 files): use closer to min_limit
        # Large codebases (> 500 files): use closer to max_limit
        if total_files < 100:
            # Small codebase - scale linearly from min_limit to min_limit + (max_limit-min_limit)/3
            scale_factor = total_files / 100
            file_limit = min_limit + scale_factor * (max_limit - min_limit) / 3
            logger.info(f"Small codebase ({total_files} files): scaling towards minimum")
        elif total_files < 500:
            # Medium codebase - scale linearly from min_limit + (max_limit-min_limit)/3 to max_limit - (max_limit-min_limit)/4
            scale_factor = (total_files - 100) / 400
            file_limit = min_limit + (max_limit - min_limit) / 3 + scale_factor * (max_limit - min_limit) * 0.5
            logger.info(f"Medium codebase ({total_files} files): scaling proportionally")
        else:
            # Large codebase - scale slightly based on size, but stay close to max_limit
            # For very large codebases, use the max_limit
            scale_factor = min(1.0, (total_files - 500) / 1500)
            file_limit = max_limit - (max_limit - min_limit) / 4 + scale_factor * (max_limit - min_limit) / 4
            logger.info(f"Large codebase ({total_files} files): scaling towards maximum")
        
        # Round to nearest integer and enforce limits
        file_limit = int(round(file_limit))
        file_limit = max(min_limit, min(max_limit, file_limit))
        
        logger.info(f"Calculated file limit: {file_limit} files (based on {total_files} total files and {language_type} language)")
        return file_limit

    def cluster_files(self) -> Dict[int, List[str]]:
        """
        Clusters files into groups based on their embeddings.
        
        Returns:
            Dictionary mapping cluster IDs to lists of file paths.
            Noise points (unclustered files) are assigned to cluster -1.
        """
        logger.info("Clustering files based on embeddings...")
        
        # Get embeddings if not already available
        if not self.reduced_embeddings:
            self.get_embeddings_from_pinecone()
            
        if not self.reduced_embeddings:
            logger.warning("No embeddings found. Cannot perform clustering.")
            return {-1: list(self.reduced_embeddings.keys())}  # All files as noise
            
        # Convert hierarchical clustering results to flat clustering format
        # for backward compatibility
        hierarchical_clusters = self.smart_hierarchical_clustering()
        
        # Convert hierarchical IDs to simple integers
        flat_clusters = {}
        noise_files = []
        
        # First pass: collect all files with hierarchical IDs
        all_files = set()
        for cluster_id, files in hierarchical_clusters.items():
            all_files.update(files)
        
        # Find noise files (those with embeddings but not in any cluster)
        for file_path in self.reduced_embeddings:
            if file_path not in all_files:
                noise_files.append(file_path)
        
        # Second pass: convert hierarchical IDs to flat IDs
        # Top-level clusters get their original IDs
        # Subclusters get new IDs starting from the highest top-level ID + 1
        next_id = 0
        for cluster_id, files in hierarchical_clusters.items():
            if "." not in cluster_id:  # Top-level cluster
                try:
                    flat_id = int(cluster_id)
                    next_id = max(next_id, flat_id + 1)
                    flat_clusters[flat_id] = files
                except ValueError:
                    # If cluster_id can't be converted to int, assign a new ID
                    flat_clusters[next_id] = files
                    next_id += 1
        
        # Handle subclusters by assigning new IDs
        for cluster_id, files in hierarchical_clusters.items():
            if "." in cluster_id:  # Subcluster
                flat_clusters[next_id] = files
                next_id += 1
        
        # Add noise files if any
        if noise_files:
            flat_clusters[-1] = noise_files
            logger.info(f"Added {len(noise_files)} files to noise cluster")
            
        # Log results
        total_clusters = len(flat_clusters) - (1 if -1 in flat_clusters else 0)
        total_files = sum(len(files) for cluster_id, files in flat_clusters.items() if cluster_id != -1)
        noise_count = len(flat_clusters.get(-1, []))
        
        logger.info(f"Clustered {total_files} files into {total_clusters} clusters")
        logger.info(f"Noise files: {noise_count}")
        
        return flat_clusters


def filter_by_relevance(file_scores, min_top_files=50, language_type=None):
    """
    Filters files based on relevance score, removing irrelevant files regardless of codebase size.
    Always ensures we keep files with meaningful relevance scores while filtering out truly irrelevant ones.
    
    JavaScript codebases retain more files than Python codebases due to their typically
    different file structure patterns (more smaller files).
    
    Args:
        file_scores: Dictionary mapping file paths to relevance scores
        min_top_files: Minimum number of top files to include
        language_type: 'python', 'javascript', or None (will be detected if None)
        
    Returns:
        Dictionary of filtered files with their scores
    """
    # Detect language type if not provided
    if language_type is None:
        language_type = get_language_type()
    
    # JavaScript codebases keep more files
    if language_type == 'javascript':
        # For JavaScript, increase the minimum files by 50%
        min_top_files = int(min_top_files * 1.5)
        logger.info(f"JavaScript codebase: Using higher minimum file count of {min_top_files}")
    
    # Sort files by score (highest to lowest)
    sorted_scores = sorted(file_scores.items(), key=lambda x: x[1], reverse=True)
    total_files = len(sorted_scores)
    
    # Always keep the top min_top_files regardless of codebase size
    top_files = dict(sorted_scores[:min_top_files])
    
    # Calculate statistics needed for filtering
    scores = np.array([score for _, score in sorted_scores])
    mean_score = np.mean(scores)
    std_score = np.std(scores)
    median_score = np.median(scores)
    
    # Calculate a relevance threshold
    # The key insight: we want to be more aggressive about removing truly irrelevant files
    # Use a dynamic threshold that depends on score distribution:
    # - For distributions with high variance, filter more aggressively
    # - For distributions with low variance, be more conservative
    coefficient = 0.75  # This is a tuning parameter - higher means keep more files
    
    # JavaScript codebases use a higher coefficient to keep more files
    if language_type == 'javascript':
        coefficient = 0.9  # Higher coefficient means keep more files
    
    # Use the median as base and adjust by coefficient * standard deviation
    threshold = max(0.01, median_score - coefficient * std_score)
    
    # Files must meet EITHER of these criteria to be included:
    # 1. Be in the top files (ensure high-relevance files are always included)
    # 2. Have a score above our calculated threshold
    filtered_files = {file_path: score for file_path, score in file_scores.items() 
                     if score >= threshold or file_path in top_files}
    
    # If filtering was too aggressive (kept fewer than min_top_files),
    # fall back to just keeping the top min_top_files
    if len(filtered_files) < min_top_files:
        filtered_files = top_files
    
    # Log filtering statistics for transparency
    logger.info(f"Filtering stats: Mean={mean_score:.4f}, Median={median_score:.4f}, StdDev={std_score:.4f}")
    logger.info(f"Using threshold of {threshold:.4f} (kept {len(filtered_files)}/{total_files} files)")
    
    return filtered_files


def sort_cluster_id(cluster_id):
    """
    Helper function to sort cluster IDs that may be integers, floats, or strings.
    Handles both simple IDs ('0', '1', etc.) and hierarchical IDs ('0.1', '0.2', etc.)
    """
    try:
        # Try to parse as a simple integer first
        return int(float(cluster_id))
    except ValueError:
        # For hierarchical IDs or other formats, return as is for string comparison
        return cluster_id


def analyze_clusters(clusterer):
    """
    Analyzes clusters and key files for comprehensive understanding.
    
    Args:
        clusterer: Initialized CodeEmbeddingClusterer instance
        
    Returns:
        Dictionary with cluster analysis information
    """
    # Get graph type to use appropriate relationship names
    with clusterer.driver.session() as session:
        graph_type = clusterer._detect_graph_type(session)
        
        # Get repository language
        repo_language_query = """
        MATCH (repo:REPOSITORY)
        RETURN repo.language as language
        LIMIT 1
        """
        repo_lang_result = session.run(repo_language_query)
        record = repo_lang_result.single() if repo_lang_result.peek() else None
        repo_language = record["language"] if record and record["language"] else "unknown"
    
    # Get cluster analysis using enhanced method
    clusters = clusterer.smart_hierarchical_clustering()
    
    # Get key files using dynamic selection
    key_files = clusterer.get_key_files_per_cluster()
    
    # Convert to result format
    result = {
        "parameters": {
            "dimensions": clusterer.reduced_dimensions,
            "eps": clusterer.base_eps,
            "min_samples": clusterer.base_min_samples,
            "metric": clusterer.metric,
            "graph_type": graph_type,
            "repo_language": repo_language
        },
        "cluster_count": len([cid for cid in clusters if "." not in cid]),
        "subcluster_count": len([cid for cid in clusters if "." in cid]),
        "noise_count": len(clusters.get("-1", [])),
        "clusters": {}
    }
    
    # Add cluster information
    file_scores = clusterer.file_scorer.compute_file_scores()
    
    for cluster_id, file_paths in clusters.items():
        if cluster_id == "-1":  # Skip noise cluster
            continue
            
        # Calculate statistics
        scores = [file_scores.get(fp, 0) for fp in file_paths]
        avg_score = sum(scores) / len(scores) if scores else 0
        
        # Get key files for this cluster
        cluster_key_files = []
        if cluster_id in key_files:
            for file_path, score in key_files[cluster_id]:
                cluster_key_files.append({
                    "file_path": file_path,
                    "score": score
                })
        
        # Store in result
        result["clusters"][cluster_id] = {
            "size": len(file_paths),
            "avg_score": avg_score,
            "key_files": cluster_key_files
        }
    
    return result


def get_key_files_by_cluster(neo4j_uri, neo4j_user, neo4j_password, 
                            pinecone_index_name="codegraph-code",
                            eps=0.5, min_samples=3, 
                            reduced_dimensions=50, metric='euclidean',
                            n_base=3, scaling_factor=0.1) -> Dict[str, Any]:
    """
    Get key files grouped by clusters using Neo4j and Pinecone with dimensionality reduction.
    Works with both Python and JavaScript/TypeScript knowledge graphs.
    
    Args:
        neo4j_uri: Neo4j database URI
        neo4j_user: Neo4j username
        neo4j_password: Neo4j password
        pinecone_index_name: Name of the Pinecone index with code embeddings
        eps: DBSCAN epsilon parameter
        min_samples: DBSCAN min_samples parameter
        reduced_dimensions: Number of dimensions to reduce embeddings to
        metric: Distance metric for DBSCAN ('euclidean' or 'cosine')
        n_base: Base number of files to select from each cluster
        scaling_factor: Additional files to select based on cluster size
        
    Returns:
        Dictionary with cluster analysis information
    """
    load_dotenv()
    
    # Validate inputs
    if reduced_dimensions <= 0 or reduced_dimensions > 1536:
        raise ValueError("reduced_dimensions must be between 1 and 1536")
    
    if eps <= 0:
        raise ValueError("eps must be positive")
    
    if min_samples < 2:
        raise ValueError("min_samples must be at least 2")
    
    if n_base < 1:
        raise ValueError("n_base must be at least 1")
    
    if scaling_factor < 0:
        raise ValueError("scaling_factor must be non-negative")
    
    # Connect to Neo4j via shared helper
    logger.info(f"Connecting to Neo4j at {neo4j_uri} …")
    driver = get_neo4j_driver(neo4j_uri, neo4j_user, neo4j_password)
    if driver is None:
        raise RuntimeError("Unable to establish Neo4j connection in __main__ block")
    
    try:
        # Initialize clusterer and analyze
        start_time = time.time()
        logger.info("Starting code clustering and key file identification...")
        
        clusterer = CodeEmbeddingClusterer(
            driver, 
            pinecone_index_name=pinecone_index_name,
            eps=eps, 
            min_samples=min_samples,
            reduced_dimensions=reduced_dimensions,
            metric=metric
        )
        
        # Detect graph type for logging
        with driver.session() as session:
            file_scorer = FileRelevanceScorer(driver)
            graph_type = file_scorer._detect_graph_type(session)
            
            # Get repository language if available
            repo_language_query = """
            MATCH (repo:REPOSITORY)
            RETURN repo.language as language
            LIMIT 1
            """
            repo_lang_result = session.run(repo_language_query)
            record = repo_lang_result.single() if repo_lang_result.peek() else None
            repo_language = record["language"] if record and record["language"] else "unknown"
            
        print("\n" + "="*80)
        print(f"TOPOLOGICAL ANALYSIS OF {graph_type.upper()} KNOWLEDGE GRAPH")
        print("="*80)
        print(f"\nAnalyzing codebase using {graph_type.capitalize()} knowledge graph schema")
        print(f"Repository primary language: {repo_language}")
        print(f"Using relationship type: {'IMPORTS_FROM' if graph_type == 'javascript' else 'DEPENDS_ON'}")
        
        # Get cluster analysis
        result = analyze_clusters(clusterer)
        
        elapsed_time = time.time() - start_time
        logger.info(f"Analysis complete in {elapsed_time:.2f} seconds.")
        
        return result
    except Exception as e:
        logger.error(f"Error during clustering analysis: {str(e)}")
        raise
    finally:
        driver.close()
        logger.info("Neo4j connection closed.")


def print_cluster_analysis(analysis: Dict[str, Any]) -> None:
    """
    Print a human-readable summary of cluster analysis results.
    """
    print("\n" + "="*80)
    print(f"CODE CLUSTERING ANALYSIS")
    print("="*80)
    
    # Print parameters
    params = analysis.get("parameters", {})
    print(f"\nParameters:")
    print(f"  Reduced dimensions: {params.get('dimensions', 'N/A')}")
    print(f"  DBSCAN epsilon: {params.get('eps', 'N/A')}")
    print(f"  DBSCAN min_samples: {params.get('min_samples', 'N/A')}")
    print(f"  Distance metric: {params.get('metric', 'N/A')}")
    
    # Print summary statistics
    print(f"\nResults:")
    cluster_count = analysis["cluster_count"]
    noise_count = analysis["noise_count"]
    total_files = noise_count
    for cid, info in analysis.get("clusters", {}).items():
        total_files += info["size"]
    
    print(f"  Total files analyzed: {total_files}")
    print(f"  Clusters identified: {cluster_count}")
    print(f"  Noise files: {noise_count} ({noise_count/total_files*100:.1f}% of total)")
    
    # Print cluster details
    print("\nClusters:")
    for cluster_id, info in sorted(analysis.get("clusters", {}).items()):
        size = info["size"]
        avg_score = info["avg_score"]
        print(f"\nCluster {cluster_id}: {size} files, avg score: {avg_score:.4f}")
        print(f"  Key files:")
        for idx, file in enumerate(info["key_files"], 1):
            path = file["file_path"]
            score = file["score"]
            # Format the file path for readability
            if len(path) > 60:
                # Simplify long paths by keeping start and end
                short_path = path[:30] + "..." + path[-27:]
            else:
                short_path = path
            print(f"    {idx}. {short_path} (score: {score:.4f})")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    
    try:
        # Load environment variables
        load_dotenv()
        
        # Get configuration from environment or use defaults
        neo4j_uri = os.environ.get("NEO4J_URI")
        neo4j_user = os.environ.get("NEO4J_USER")
        neo4j_password = os.environ.get("NEO4J_PASSWORD")
        pinecone_index = os.environ.get("PINECONE_INDEX", "codegraph-code")
        
        # Connect to Neo4j via shared helper
        driver = get_neo4j_driver(neo4j_uri, neo4j_user, neo4j_password)
        if driver is None:
            raise RuntimeError("Unable to establish Neo4j connection in __main__ block")
        
        # Detect graph type for appropriate handling
        with driver.session() as session:
            file_scorer = FileRelevanceScorer(driver)
            graph_type = file_scorer._detect_graph_type(session)
            
            # Get repository language if available
            repo_language_query = """
            MATCH (repo:REPOSITORY)
            RETURN repo.language as language
            LIMIT 1
            """
            repo_lang_result = session.run(repo_language_query)
            record = repo_lang_result.single() if repo_lang_result.peek() else None
            repo_language = record["language"] if record and record["language"] else "unknown"
            
        print("\n" + "="*80)
        print(f"TOPOLOGICAL ANALYSIS OF {graph_type.upper()} KNOWLEDGE GRAPH")
        print("="*80)
        print(f"\nAnalyzing codebase using {graph_type.capitalize()} knowledge graph schema")
        print(f"Repository primary language: {repo_language}")
        print(f"Using relationship type: {'IMPORTS_FROM' if graph_type == 'javascript' else 'DEPENDS_ON'}")
        
        # Step 1: Calculate file relevance scores
        print("\n" + "="*80)
        print("STEP 1: CALCULATING FILE RELEVANCE SCORES")
        print("="*80)
        
        file_scores = file_scorer.compute_file_scores()
        
        # Sort files by score (highest to lowest)
        sorted_files = sorted(file_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Print top files
        print(f"\nTopological order by relevance score (top 20 files):")
        for i, (file_path, score) in enumerate(sorted_files[:20], 1):
            print(f"{i}. {file_path}: {score:.4f}")
        
        # Print score statistics
        scores = np.array([score for _, score in sorted_files])
        
        # Add safety checks for empty arrays
        if len(scores) > 0:
            mean_score = np.mean(scores)
            median_score = np.median(scores)
            std_score = np.std(scores)
            min_score = np.min(scores)
            max_score = np.max(scores)
            
            print(f"\nRelevance score statistics:")
            print(f"  Mean:   {mean_score:.4f}")
            print(f"  Median: {median_score:.4f}")
            print(f"  StdDev: {std_score:.4f}")
            print(f"  Min:    {min_score:.4f}")
            print(f"  Max:    {max_score:.4f}")
        else:
            print(f"\nNo files found with relevance scores. Cannot calculate statistics.")
        
        # IMPORTANT: Instead of filtering files by relevance, use ALL files
        # Skip relevance filtering to ensure all files are included
        filtered_files = file_scores  # Use all files in the codebase
        
        print(f"\nUsing all {len(filtered_files)} files from the codebase")
        print(f"No files removed - including all files in the clustering")
        
        # Step 2: Cluster all files
        print("\n" + "="*80)
        print("STEP 2: ADAPTIVE HIERARCHICAL CLUSTERING OF ALL FILES")
        print("="*80)
        
        # Initialize clusterer with standard parameters
        clusterer = CodeEmbeddingClusterer(
            driver, 
            pinecone_index_name=pinecone_index,
            eps=0.3, 
            min_samples=2,
            reduced_dimensions=50,
            metric='euclidean'
        )
        
        # Get file embeddings
        all_embeddings = clusterer.get_embeddings_from_pinecone()
        
        # Check if all files have embeddings
        missing_embeddings = [fp for fp in filtered_files if fp not in clusterer.reduced_embeddings]
        if missing_embeddings:
            print(f"Warning: {len(missing_embeddings)} files don't have embeddings in Pinecone")
            print("Example missing files (only 5 shown):")
            for fp in missing_embeddings[:5]:
                print(f"  - {fp}")
        
        # Keep all embeddings we have (don't filter by relevance)
        clusterer.reduced_embeddings = all_embeddings
        
        num_files = len(clusterer.reduced_embeddings)
        print(f"\nClustering {num_files} files with adaptive hierarchical approach...")
        
        # Get language type for language-aware clustering
        language_type = clusterer._detect_graph_type()
        print(f"Detected language type: {language_type}")
        
        # Adjust number of base clusters based on file count and language
        desired_base_clusters = min(10, max(3, num_files // 30))
        if language_type == 'javascript':
            # JavaScript codebases typically have more smaller components
            desired_base_clusters = min(15, max(5, int(desired_base_clusters * 1.3)))
            print(f"Using JavaScript-specific cluster count: {desired_base_clusters} base clusters")
        else:
            print(f"Using {desired_base_clusters} base clusters for the initial clustering")
        
        # Use hierarchical clustering with dynamic subclustering
        clusters = clusterer.smart_hierarchical_clustering(base_clusters=desired_base_clusters)
        
        # Verify all files are included in clusters
        files_in_clusters = set()
        for cid, file_paths in clusters.items():
            if "." not in cid:  # Only count top-level clusters to avoid double-counting
                files_in_clusters.update(file_paths)
                
        if len(files_in_clusters) != num_files:
            print(f"\nWarning: Only {len(files_in_clusters)} out of {num_files} files appear in clusters")
            missing_from_clusters = set(clusterer.reduced_embeddings.keys()) - files_in_clusters
            if missing_from_clusters:
                print(f"Example files missing from clusters:")
                for fp in list(missing_from_clusters)[:5]:
                    print(f"  - {fp}")
        
        # Print all hierarchical clusters
        print("\nHIERARCHICAL CLUSTERS OF FILES:")
        
        # First, identify top-level clusters and their subclusters
        top_clusters = {cid for cid in clusters.keys() if "." not in cid}
        subclusters_by_parent = defaultdict(list)
        
        for cid in clusters.keys():
            if "." in cid:
                parent_id = cid.split(".")[0]
                subclusters_by_parent[parent_id].append(cid)
        
        # Print top-level clusters and their subclusters
        for cluster_id in sorted(top_clusters, key=sort_cluster_id):
            file_paths = clusters[cluster_id]
            has_subclusters = cluster_id in subclusters_by_parent
            
            print(f"\nCluster {cluster_id}: {len(file_paths)} files " + 
                  ("(with subclusters)" if has_subclusters else ""))
            
            if not has_subclusters:
                # Sort files by relevance score
                sorted_cluster_files = sorted([(fp, file_scores.get(fp, 0)) for fp in file_paths], 
                                             key=lambda x: x[1], reverse=True)
                
                # Show all files in the cluster
                for idx, (file_path, score) in enumerate(sorted_cluster_files, 1):
                    print(f"    {idx}. {file_path} (score: {score:.4f})")
            else:
                # Show summary of the cluster
                sorted_cluster_files = sorted([(fp, file_scores.get(fp, 0)) for fp in file_paths], 
                                             key=lambda x: x[1], reverse=True)
                top_n = min(5, len(sorted_cluster_files))
                
                print(f"    Top {top_n} files in this cluster:")
                for i, (file_path, score) in enumerate(sorted_cluster_files[:top_n], 1):
                    print(f"    {i}. {file_path} (score: {score:.4f})")
                
                # Print subclusters
                print(f"    Subclusters:")
                subcluster_ids = sorted(subclusters_by_parent[cluster_id], key=sort_cluster_id)
                for subcluster_id in subcluster_ids:
                    subcluster_files = clusters[subcluster_id]
                    sub_id = subcluster_id.split(".")[1]  # Get just the sub-id part
                    print(f"\n    Subcluster {cluster_id}.{sub_id}: {len(subcluster_files)} files")
                    
                    # Sort files by relevance score
                    sorted_subcluster_files = sorted([(fp, file_scores.get(fp, 0)) for fp in subcluster_files], 
                                                    key=lambda x: x[1], reverse=True)
                    
                    # Show all files in the subcluster
                    for idx, (file_path, score) in enumerate(sorted_subcluster_files, 1):
                        print(f"        {idx}. {file_path} (score: {score:.4f})")
        
        # Add catch for unclustered files (should not happen with our algorithm)
        unclustered_files = set(clusterer.reduced_embeddings.keys()) - files_in_clusters
        if unclustered_files:
            print("\nUnclustered Files:")
            sorted_unclustered = sorted([(fp, file_scores.get(fp, 0)) for fp in unclustered_files], 
                                       key=lambda x: x[1], reverse=True)
            for idx, (file_path, score) in enumerate(sorted_unclustered, 1):
                print(f"    {idx}. {file_path} (score: {score:.4f})")
        
        # Print additional statistics
        print("\nCLUSTERING STATISTICS:")
        print("="*80)
        
        total_files = sum(len(files) for cid, files in clusters.items() if "." not in cid)
        num_top_clusters = len(top_clusters)
        num_subclusters = sum(len(subs) for subs in subclusters_by_parent.values())
        
        print(f"Total files with embeddings: {num_files}")
        print(f"Files in clusters: {total_files}")
        print(f"Number of top-level clusters: {num_top_clusters}")
        print(f"Number of subclusters: {num_subclusters}")
        
        # Calculate and print subcluster distribution statistics
        if num_subclusters > 0:
            clusters_with_subclusters = len([c for c in top_clusters if c in subclusters_by_parent])
            avg_subclusters_per_parent = num_subclusters / clusters_with_subclusters if clusters_with_subclusters > 0 else 0
            
            subcluster_sizes = [len(clusters[scid]) for parent in subclusters_by_parent for scid in subclusters_by_parent[parent]]
            avg_subcluster_size = sum(subcluster_sizes) / len(subcluster_sizes) if subcluster_sizes else 0
            
            print(f"Clusters with subclusters: {clusters_with_subclusters} ({clusters_with_subclusters/num_top_clusters*100:.1f}% of top clusters)")
            print(f"Average subclusters per parent: {avg_subclusters_per_parent:.1f}")
            print(f"Average subcluster size: {avg_subcluster_size:.1f} files")
            if subcluster_sizes:
                print(f"Smallest subcluster: {min(subcluster_sizes)} files")
                print(f"Largest subcluster: {max(subcluster_sizes)} files")
        
        if num_top_clusters > 0:
            top_cluster_sizes = [len(clusters[cid]) for cid in top_clusters]
            avg_size = sum(top_cluster_sizes) / len(top_cluster_sizes)
            print(f"Average top cluster size: {avg_size:.1f} files")
            print(f"Smallest top cluster: {min(top_cluster_sizes)} files")
            print(f"Largest top cluster: {max(top_cluster_sizes)} files")
        
        # Print file counts
        print(f"\nFile Count Summary:")
        print(f"Total files in codebase: {len(file_scores)}")
        print(f"Files with embeddings: {num_files}")
        print(f"Files in clusters: {total_files}")
        
        # Step 3: Calculate key files using the enhanced method
        print("\n" + "="*80)
        print("STEP 3: KEY FILES PER CLUSTER")
        print("="*80)
        
        # Set up clusterer with the file scorer for key file selection
        clusterer.file_scorer = file_scorer
        
        # Use the new method to select key files, prioritizing high relevance clusters
        smart_file_selection = clusterer.get_key_files_per_cluster(
            n_base=3,              # At least 3 files per cluster 
            scaling_factor=0.2,    # Scale based on relevance weight
            min_total_files=20,    # Ensure at least 20 files total
            relevance_threshold=0.8, # Select all files from clusters with score >= 80% of top score
            low_score_threshold=0.05
        )
        
        # If the codebase has fewer than 20 files total, select all of them
        total_codebase_files = len(clusterer.file_paths)
        if total_codebase_files < 20:
            logger.info(f"Small codebase detected ({total_codebase_files} files). Selecting all files.")
            
            # Create a selection with all files from all clusters
            all_files_selection = {}
            for cluster_id, files in clusters.items():
                if cluster_id != -1:  # Skip noise cluster
                    all_files_selection[cluster_id] = [(fp, file_scores.get(fp, 0)) for fp in files]
            
            # Replace the original selection with all files
            smart_file_selection = all_files_selection
        
        # Count total files selected
        total_key_files = sum(len(files) for files in smart_file_selection.values())
        all_clusters_count = len(clusters) - (1 if -1 in clusters else 0)  # Exclude noise cluster if present
        
        print(f"Selected {total_key_files} key files across {len(smart_file_selection)} clusters")
        
        # Enhanced safety check to prevent division by zero
        if all_clusters_count > 0 and all_clusters_count is not None:
            try:
                coverage_percentage = len(smart_file_selection)/all_clusters_count*100
                print(f"Cluster coverage: {len(smart_file_selection)}/{all_clusters_count} clusters ({coverage_percentage:.1f}%)")
            except ZeroDivisionError:
                print(f"Warning: Division by zero error encountered. all_clusters_count = {all_clusters_count}")
                print(f"Cluster coverage: {len(smart_file_selection)}/? clusters (0.0%)")
        else:
            print(f"Cluster coverage: {len(smart_file_selection)}/0 clusters (0.0%)")
        
        # Print all files in each cluster, marking which ones were selected
        print("\n" + "="*80)
        print("ALL FILES IN EACH CLUSTER (SELECTED FILES MARKED WITH *)")
        print("="*80)
        
        # Get selected file paths for lookup
        selected_file_paths = {fp for cluster_files in smart_file_selection.values() for fp, _ in cluster_files}
        
        # Print information for each top-level cluster
        for cluster_id in sorted(top_clusters, key=sort_cluster_id):
            if cluster_id == -1:  # Skip noise cluster
                continue
            
            file_paths = clusters[cluster_id]
            has_subclusters = cluster_id in subclusters_by_parent
            
            # Calculate statistics for this cluster
            total_score = sum(file_scores.get(fp, 0) for fp in file_paths)
            avg_score = total_score / len(file_paths) if file_paths else 0
            selected_count = sum(1 for fp in file_paths if fp in selected_file_paths)
            
            print(f"\nCluster {cluster_id}: {len(file_paths)} files, {selected_count} selected, avg score: {avg_score:.4f}")
            
            # Sort files by relevance score
            sorted_files = sorted([(fp, file_scores.get(fp, 0)) for fp in file_paths], 
                                 key=lambda x: x[1], reverse=True)
            
            # Print all files in this cluster
            for idx, (file_path, score) in enumerate(sorted_files, 1):
                # Mark selected files with an asterisk
                is_selected = file_path in selected_file_paths
                marker = "*" if is_selected else " "
                print(f"  {marker} {idx}. {file_path} (score: {score:.4f})")
            
            # For clusters with subclusters, also print the subclusters
            if has_subclusters:
                print(f"\n  Subclusters of Cluster {cluster_id}:")
                subcluster_ids = sorted(subclusters_by_parent[cluster_id], key=sort_cluster_id)
                
                for subcluster_id in subcluster_ids:
                    subcluster_files = clusters[subcluster_id]
                    sub_id = subcluster_id.split(".")[1]  # Get just the sub-id part
                    
                    # Calculate statistics for this subcluster
                    sub_total_score = sum(file_scores.get(fp, 0) for fp in subcluster_files)
                    sub_avg_score = sub_total_score / len(subcluster_files) if subcluster_files else 0
                    sub_selected_count = sum(1 for fp in subcluster_files if fp in selected_file_paths)
                    
                    print(f"\n    Subcluster {cluster_id}.{sub_id}: {len(subcluster_files)} files, "
                         f"{sub_selected_count} selected, avg score: {sub_avg_score:.4f}")
                    
                    # Sort files by relevance score
                    sorted_subfiles = sorted([(fp, file_scores.get(fp, 0)) for fp in subcluster_files], 
                                            key=lambda x: x[1], reverse=True)
                    
                    # Print all files in this subcluster
                    for idx, (file_path, score) in enumerate(sorted_subfiles, 1):
                        # Mark selected files with an asterisk
                        is_selected = file_path in selected_file_paths
                        marker = "*" if is_selected else " "
                        print(f"      {marker} {idx}. {file_path} (score: {score:.4f})")
        
        # Also show the key files chosen by our algorithm, for clarity
        print("\n" + "="*80)
        print("SELECTED KEY FILES BY CLUSTER")
        print("="*80)
        
        # Print key files by cluster
        for cluster_id in sorted(smart_file_selection.keys(), key=sort_cluster_id):
            key_files = smart_file_selection[cluster_id]
            file_count = len(clusters[cluster_id]) if cluster_id in clusters else 0
            selected_ratio = len(key_files) / file_count if file_count > 0 else 0
            
            # Print cluster information
            print(f"\nKey files from Cluster {cluster_id} ({len(key_files)}/{file_count} files, {selected_ratio*100:.1f}%):")
            
            # Print the key files
            for i, (file_path, score) in enumerate(key_files, 1):
                print(f"    {i}. {file_path} (score: {score:.4f})")
        
        # Print high-relevance threshold information
        high_clusters = []
        for cluster_id, files in smart_file_selection.items():
            if cluster_id in clusters and len(files) == len(clusters[cluster_id]):
                high_clusters.append(cluster_id)
        
        if high_clusters:
            print("\nHigh-relevance clusters (all files selected):")
            for cluster_id in sorted(high_clusters, key=sort_cluster_id):
                avg_score = 0
                if cluster_id in clusters:
                    scores = [file_scores.get(fp, 0) for fp in clusters[cluster_id]]
                    avg_score = sum(scores) / len(scores) if scores else 0
                print(f"  Cluster {cluster_id}: {len(clusters[cluster_id])} files, avg score: {avg_score:.4f}")
        
        driver.close()
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        import traceback
        traceback.print_exc()