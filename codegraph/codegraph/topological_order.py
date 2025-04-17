import os
import time
import logging
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict, deque
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE  
from dotenv import load_dotenv
from neo4j import GraphDatabase
from pinecone import Pinecone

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

    def compute_file_scores(self) -> Dict[str, float]:
        """
        Compute relevance scores for all files in the codebase.
        Returns a dictionary mapping file paths to their overall relevance scores (0-1).
        """
        # Use a single session for multiple scoring queries
        with self.driver.session() as session:
            dependency_scores = self._compute_dependency_scores(session)
            line_scores = self._compute_line_scores(session)
            usage_scores = self._compute_usage_scores(session)

        # Combine scores with normalized weights:
        # 37.5% dependency, 50% usage, 12.5% lines
        combined_scores = {}
        all_files = set(dependency_scores) | set(line_scores) | set(usage_scores)

        for file_path in all_files:
            dep_val = dependency_scores.get(file_path, 0)
            line_val = line_scores.get(file_path, 0)
            usage_val = usage_scores.get(file_path, 0)
            combined = (0.375 * dep_val) + (0.5 * usage_val) + (0.125 * line_val)
            combined_scores[file_path] = combined

        # Normalize combined scores to [0..1] for convenience
        max_score = max(combined_scores.values()) if combined_scores else 1
        for file_path in combined_scores:
            combined_scores[file_path] = combined_scores[file_path] / max_score

        return combined_scores

    def _compute_dependency_scores(self, session) -> Dict[str, float]:
        """
        Calculate normalized dependency scores based on:
          - Number of dependents (direct modules that depend on this file)
          - Number of dependencies (inverted, because fewer direct imports can mean a core module)
        """
        query = """
        MATCH (m:MODULE)
        OPTIONAL MATCH (m)-[:DEPENDS_ON]->(dep:MODULE)
        WITH m, collect(DISTINCT dep) AS deps
        OPTIONAL MATCH (other:MODULE)-[:DEPENDS_ON]->(m)
        WITH m, deps, collect(DISTINCT other) AS dependents
        RETURN m.file_path AS file_path,
               size(deps) AS num_dependencies,
               size(dependents) AS num_dependents
        """
        records = session.run(query)

        raw_scores = {}
        max_deps = 0
        max_dependents = 0

        for r in records:
            file_path = r["file_path"]
            num_dependencies = r["num_dependencies"]
            num_dependents = r["num_dependents"]
            raw_scores[file_path] = (num_dependents, num_dependencies)
            max_deps = max(max_deps, num_dependencies)
            max_dependents = max(max_dependents, num_dependents)

        # Avoid division by zero
        max_deps = max(max_deps, 1)
        max_dependents = max(max_dependents, 1)

        normalized_scores = {}
        for file_path, (dep_count, dependencies_count) in raw_scores.items():
            norm_dependents = dep_count / max_dependents
            # Invert the dependency count so fewer direct imports => higher score
            norm_inv_dependencies = (max_deps - dependencies_count) / max_deps
            # Weight them (70% dependents, 30% inverse-dependencies)
            final_val = 0.7 * norm_dependents + 0.3 * norm_inv_dependencies
            normalized_scores[file_path] = final_val

        return normalized_scores

    def _compute_line_scores(self, session) -> Dict[str, float]:
        """
        Calculate normalized scores based on total lines of code.
        """
        query = """
        MATCH (m:MODULE)
        RETURN m.file_path AS file_path, m.code AS code
        """
        records = session.run(query)

        raw_scores = {}
        max_lines = 0

        for r in records:
            file_path = r["file_path"]
            code_str = r["code"] or ""
            num_lines = len(code_str.splitlines())
            raw_scores[file_path] = num_lines
            max_lines = max(max_lines, num_lines)

        max_lines = max(max_lines, 1)
        normalized = {fp: (val / max_lines) for fp, val in raw_scores.items()}
        return normalized

    def _compute_usage_scores(self, session) -> Dict[str, float]:
        """
        Calculate usage scores based on:
          - Number of re-exports
          - Number of symbols
          - Number of modules that actually reference these symbols (USES_SYMBOL).
        """
        query = """
        MATCH (m:MODULE)
        OPTIONAL MATCH (m)-[:REEXPORTS]->(s)
        WITH m, collect(DISTINCT s) AS reexported
        OPTIONAL MATCH (m)-[:CONTAINS]->(sym)
        WITH m, reexported, collect(DISTINCT sym) AS symbols
        OPTIONAL MATCH (sym)<-[:USES_SYMBOL]-(other:MODULE)
        WITH m, reexported, symbols, collect(DISTINCT other) AS referencingModules
        RETURN m.file_path AS file_path,
               size(reexported) AS num_reexports,
               size(symbols) AS num_symbols,
               size(referencingModules) AS reference_count
        """
        records = session.run(query)

        raw_scores = {}
        max_reexports = 0
        max_symbols = 0
        max_ref_count = 0

        for r in records:
            file_path = r["file_path"]
            num_reexports = r["num_reexports"]
            num_symbols = r["num_symbols"]
            ref_count = r["reference_count"]
            raw_scores[file_path] = (num_reexports, num_symbols, ref_count)

            max_reexports = max(max_reexports, num_reexports)
            max_symbols = max(max_symbols, num_symbols)
            max_ref_count = max(max_ref_count, ref_count)

        # Avoid zero denominators
        max_reexports = max(max_reexports, 1)
        max_symbols = max(max_symbols, 1)
        max_ref_count = max(max_ref_count, 1)

        normalized_scores = {}
        for file_path, (rxp, syms, refs) in raw_scores.items():
            norm_rxp = rxp / max_reexports
            norm_syms = syms / max_symbols
            norm_refs = refs / max_ref_count

            # Example weighting:
            #   20% re-exports, 30% symbol count, 50% references
            usage_val = 0.2 * norm_rxp + 0.3 * norm_syms + 0.5 * norm_refs
            normalized_scores[file_path] = usage_val

        return normalized_scores


class CodeEmbeddingClusterer:
    """Clusters code files based on their embeddings and identifies key files."""
    
    def __init__(self, neo4j_driver, pinecone_index_name="codegraph-code", 
                 eps=0.5, min_samples=3, reduced_dimensions=50, 
                 metric='euclidean', random_state=42):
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
        """
        self.driver = neo4j_driver
        self.pinecone_index_name = pinecone_index_name
        self.eps = eps
        self.min_samples = min_samples
        self.reduced_dimensions = reduced_dimensions
        self.metric = metric
        self.random_state = random_state
        self.file_scorer = FileRelevanceScorer(neo4j_driver)
        
        # Store PCA model for potential reuse
        self.pca = None
        # Store original and reduced embeddings for visualization
        self.original_embeddings = {}
        self.reduced_embeddings = {}
        self.file_paths = []
        self.cluster_labels = None
    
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
                raise ValueError("PINECONE_API_KEY environment variable not found")
                
            pc = Pinecone(api_key=api_key)
            index = pc.Index(self.pinecone_index_name)
            
            # Query all vectors (limit to code type only)
            query_response = index.query(
                vector=[0] * 1536,  # Dummy vector to fetch all
                filter={"type": "code"},
                top_k=10000,  # Adjust based on your codebase size
                include_metadata=True,
                include_values=True
            )
            
            # Process original embeddings
            self.original_embeddings = {}
            for match in query_response.matches:
                # Extract file path from ID (removing the "::code" suffix)
                file_path = match.id.replace("::code", "")
                self.original_embeddings[file_path] = np.array(match.values)
                
            logger.info(f"Retrieved {len(self.original_embeddings)} code embeddings from Pinecone.")
            
            # Return early if no embeddings found
            if not self.original_embeddings:
                logger.warning("No embeddings found in Pinecone index.")
                return {}
                
            # Perform dimensionality reduction with PCA
            logger.info(f"Reducing embedding dimensions from 1536 to {self.reduced_dimensions} using PCA...")
            
            # Extract embeddings as a matrix
            self.file_paths = list(self.original_embeddings.keys())
            embedding_matrix = np.array([self.original_embeddings[fp] for fp in self.file_paths])
            
            # Check for NaN values in embeddings
            if np.isnan(embedding_matrix).any():
                logger.warning("NaN values detected in embeddings. Replacing with zeros.")
                embedding_matrix = np.nan_to_num(embedding_matrix)
            
            # Apply PCA for dimensionality reduction
            self.pca = PCA(n_components=self.reduced_dimensions, random_state=self.random_state)
            reduced_embeddings_matrix = self.pca.fit_transform(embedding_matrix)
            
            # Log variance explained to evaluate reduction quality
            explained_variance = sum(self.pca.explained_variance_ratio_)*100
            logger.info(f"Dimensionality reduction complete. Explained variance: {explained_variance:.2f}%")
            
            if explained_variance < 60:
                logger.warning(f"Low explained variance ({explained_variance:.2f}%). "
                              f"Consider using more dimensions than {self.reduced_dimensions}.")
            
            # Convert back to dictionary
            self.reduced_embeddings = {}
            for i, file_path in enumerate(self.file_paths):
                self.reduced_embeddings[file_path] = reduced_embeddings_matrix[i]
            
            return self.reduced_embeddings
            
        except Exception as e:
            logger.error(f"Error retrieving embeddings from Pinecone: {str(e)}")
            raise
    
    def cluster_files(self) -> Dict[int, List[str]]:
        """
        Cluster files using DBSCAN algorithm based on reduced-dimension code embeddings.
        Returns a dictionary mapping cluster IDs to lists of file paths.
        """
        # Get reduced-dimension embeddings if not already loaded
        if not self.reduced_embeddings:
            self.reduced_embeddings = self.get_embeddings_from_pinecone()
        
        if not self.reduced_embeddings:
            logger.warning("No embeddings found. Cannot perform clustering.")
            return {}
        
        # Convert embeddings dictionary to arrays for DBSCAN
        self.file_paths = list(self.reduced_embeddings.keys())
        X = np.array(list(self.reduced_embeddings.values()))
        
        logger.info(f"Performing DBSCAN clustering on {len(self.file_paths)} files "
                   f"with {X.shape[1]}-dimensional embeddings...")
        logger.info(f"DBSCAN parameters: eps={self.eps}, min_samples={self.min_samples}, metric={self.metric}")
        
        # Apply DBSCAN clustering
        dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric=self.metric)
        self.cluster_labels = dbscan.fit_predict(X)
        
        # Group files by cluster
        clusters = defaultdict(list)
        for file_path, label in zip(self.file_paths, self.cluster_labels):
            clusters[int(label)].append(file_path)
        
        # Log clustering results
        num_clusters = len([c for c in clusters.keys() if c != -1])
        noise_count = len(clusters.get(-1, []))
        total_files = len(self.file_paths)
        noise_percentage = (noise_count / total_files) * 100 if total_files > 0 else 0
        
        logger.info(f"DBSCAN identified {num_clusters} clusters and {noise_count} noise points "
                   f"({noise_percentage:.1f}% of files).")
        
        # Log cluster size distribution
        if num_clusters > 0:
            cluster_sizes = [len(files) for cid, files in clusters.items() if cid != -1]
            logger.info(f"Cluster size statistics: min={min(cluster_sizes)}, "
                       f"max={max(cluster_sizes)}, "
                       f"avg={sum(cluster_sizes)/len(cluster_sizes):.1f}")
        
        # Check for potential issues with clustering
        self._check_clustering_quality(clusters, noise_percentage)
        
        return dict(clusters)
    
    def _check_clustering_quality(self, clusters: Dict[int, List[str]], noise_percentage: float) -> None:
        """Check for potential issues with clustering and log warnings."""
        # Check for high noise percentage
        if noise_percentage > 30:
            logger.warning(f"High percentage of noise points ({noise_percentage:.1f}%). "
                          f"Consider decreasing eps={self.eps} or min_samples={self.min_samples}.")
        
        # Check for too many small clusters
        if len(clusters) > 1:  # Excluding noise cluster
            cluster_sizes = [len(files) for cid, files in clusters.items() if cid != -1]
            small_clusters = sum(1 for size in cluster_sizes if size <= self.min_samples + 1)
            small_percentage = (small_clusters / len(cluster_sizes)) * 100
            
            if small_percentage > 50:
                logger.warning(f"{small_percentage:.1f}% of clusters are very small. "
                              f"Consider increasing eps={self.eps} to merge small clusters.")
        
        # Check for giant clusters
        if len(clusters) > 1:  # Excluding noise cluster
            max_size = max(len(files) for cid, files in clusters.items() if cid != -1)
            total_files = sum(len(files) for cid, files in clusters.items())
            
            if max_size > 0.5 * total_files:
                logger.warning(f"One cluster contains {max_size} files ({max_size/total_files*100:.1f}% of total). "
                              f"Consider decreasing eps={self.eps} to split this large cluster.")
    
    def get_key_files_per_cluster(self, n_base=3, scaling_factor=0.1) -> Dict[int, List[Tuple[str, float]]]:
        """
        Identify key files in each cluster based on relevance scores.
        
        Args:
            n_base: Base number of files to select from each cluster
            scaling_factor: Additional files to select based on cluster size
            
        Returns:
            Dictionary mapping cluster IDs to lists of (file_path, score) tuples
        """
        clusters = self.cluster_files()
        file_scores = self.file_scorer.compute_file_scores()
        
        key_files = {}
        
        for cluster_id, file_paths in clusters.items():
            # Skip noise cluster (label -1)
            if cluster_id == -1:
                continue
                
            # Calculate how many files to select based on cluster size
            cluster_size = len(file_paths)
            n_to_select = max(
                n_base, 
                int(n_base + scaling_factor * cluster_size)
            )
            n_to_select = min(n_to_select, cluster_size)  # Can't select more than we have
            
            logger.info(f"Selecting {n_to_select} key files from cluster {cluster_id} ({cluster_size} files)")
            
            # Get scores for files in this cluster
            cluster_scores = [(fp, file_scores.get(fp, 0)) for fp in file_paths]
            
            # Sort by relevance score (descending)
            cluster_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Select top n files
            key_files[cluster_id] = cluster_scores[:n_to_select]
            
        return key_files
    
    def analyze_clusters(self) -> Dict[str, Any]:
        """
        Comprehensive analysis of clusters, returning key files and cluster stats.
        """
        clusters = self.cluster_files()
        key_files = self.get_key_files_per_cluster()
        
        result = {
            "cluster_count": len([c for c in clusters if c != -1]),
            "noise_count": len(clusters.get(-1, [])),
            "clusters": {},
            "parameters": {
                "eps": self.eps,
                "min_samples": self.min_samples,
                "dimensions": self.reduced_dimensions,
                "metric": self.metric
            }
        }
        
        for cluster_id, file_paths in clusters.items():
            if cluster_id == -1:
                continue
                
            # Get key files for this cluster
            cluster_key_files = key_files.get(cluster_id, [])
            
            # Calculate cluster statistics
            avg_score = np.mean([score for _, score in cluster_key_files]) if cluster_key_files else 0
            
            cluster_info = {
                "size": len(file_paths),
                "key_files": [{"file_path": fp, "score": score} for fp, score in cluster_key_files],
                "avg_score": avg_score
            }
            
            result["clusters"][cluster_id] = cluster_info
            
        return result
    
    def visualize_clusters(self, output_file: str = "code_clusters.png") -> str:
        """
        Create a 2D visualization of clusters using t-SNE for dimensionality reduction.
        
        Args:
            output_file: Path to save the visualization
            
        Returns:
            Path to the saved visualization file
        """
        if not self.reduced_embeddings or not self.cluster_labels is not None:
            logger.warning("No clustering results available for visualization.")
            return None
        
        logger.info("Creating t-SNE visualization of clusters...")
        
        # Get the reduced embeddings as a matrix
        X = np.array(list(self.reduced_embeddings.values()))
        
        # Apply t-SNE for visualization
        tsne = TSNE(n_components=2, random_state=self.random_state)
        X_tsne = tsne.fit_transform(X)
        
        # Create the visualization
        plt.figure(figsize=(12, 10))
        
        # Plot noise points first
        noise_mask = self.cluster_labels == -1
        plt.scatter(X_tsne[noise_mask, 0], X_tsne[noise_mask, 1], c='black', marker='x', 
                   alpha=0.5, label='Noise')
        
        # Plot clusters with different colors
        unique_labels = set(label for label in self.cluster_labels if label != -1)
        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
        
        for label, color in zip(unique_labels, colors):
            mask = self.cluster_labels == label
            plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=[color], label=f'Cluster {label}',
                      alpha=0.7)
        
        plt.title(f'Code Clusters Visualization (DBSCAN eps={self.eps}, '
                 f'min_samples={self.min_samples}, dims={self.reduced_dimensions})')
        plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1))
        plt.tight_layout()
        
        try:
            plt.savefig(output_file)
            logger.info(f"Visualization saved to {output_file}")
            return output_file
        except Exception as e:
            logger.error(f"Error saving visualization: {str(e)}")
            return None


def get_key_files_by_cluster(neo4j_uri, neo4j_user, neo4j_password, 
                            pinecone_index_name="codegraph-code",
                            eps=0.5, min_samples=3, 
                            reduced_dimensions=50, metric='euclidean',
                            n_base=3, scaling_factor=0.1,
                            visualize=False, output_file="code_clusters.png") -> Dict[str, Any]:
    """
    Get key files grouped by clusters using Neo4j and Pinecone with dimensionality reduction.
    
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
        visualize: Whether to create a visualization of clusters
        output_file: Path to save the visualization if visualize=True
        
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
    
    # Connect to Neo4j
    logger.info(f"Connecting to Neo4j at {neo4j_uri}...")
    driver = GraphDatabase.driver(
        neo4j_uri,
        auth=(neo4j_user, neo4j_password)
    )
    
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
        
        # Get cluster analysis
        result = clusterer.analyze_clusters()
        
        # Create visualization if requested
        if visualize:
            viz_path = clusterer.visualize_clusters(output_file)
            if viz_path:
                result["visualization"] = viz_path
        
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
    
    # Print visualization path if available
    if "visualization" in analysis:
        print(f"\nVisualization saved to: {analysis['visualization']}")
    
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
        
        # Run the analysis with visualization
        analysis = get_key_files_by_cluster(
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
            pinecone_index_name=pinecone_index,
            eps=0.5,               # Distance threshold for 50-dimensional space
            min_samples=3,         # Minimum points to form a cluster
            reduced_dimensions=50, # PCA dimensions
            metric='euclidean',    # Distance metric
            n_base=3,              # Base number of files per cluster
            scaling_factor=0.1,    # Additional files based on size
            visualize=True         # Create visualization
        )
        
        # Print the results
        print_cluster_analysis(analysis)
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        import traceback
        traceback.print_exc()