import os
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
import json
import sys
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple, Any
from datetime import datetime
sys.path.append("/Users/arjungathwala/DevRox/DevRox")

from codegraph.codegraph.topological_order import FileRelevanceScorer, CodeEmbeddingClusterer
from codegraph.codegraph.utils.logger import logger
from codegraph.codegraph.storm_workflow import STORMWorkflow
from codegraph.codegraph.config import get_language_type
from neo4j import GraphDatabase
from codegraph.chatbot.vector_index import index_module_documentation, index_module_code


# Define file extension sets for different language categories
PYTHON_EXTENSIONS = {'.py', '.pyx', '.pyi', '.ipynb'}
JAVASCRIPT_EXTENSIONS = {'.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs'}


def update_doc_status(status_table, cognito_user_id, update_dict):
    """
    Updates the documentation status in DynamoDB.
    
    Args:
        status_table: DynamoDB table object 
        cognito_user_id: User ID (COGNITO_USER_ID)
        update_dict: Dictionary of attributes to update
    """
    try:
        logger.info(f"Updating DynamoDB with key: COGNITO_USER_ID={cognito_user_id}")
        
        # Build the update expression
        update_expression = "SET updatedAt = :updatedAt"
        expression_values = {
            ":updatedAt": datetime.utcnow().isoformat() + 'Z'
        }
        
        # Define expression attribute names for special characters
        expression_names = {}
        
        # Add each update item to the expression
        for key, value in update_dict.items():
            # Check if the key contains special characters
            if any(c in key for c in ['.', '&', '-', '#']):
                # Create a safe attribute name
                safe_key = f"#{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"
                update_expression += f", {safe_key} = :{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"
                expression_names[safe_key] = key
                expression_values[f":{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"] = value
            else:
                update_expression += f", {key} = :{key}"
                expression_values[f":{key}"] = value
        
        # Update the record
        update_params = {
            "Key": {
                'COGNITO_USER_ID': cognito_user_id
            },
            "UpdateExpression": update_expression,
            "ExpressionAttributeValues": expression_values
        }
        
        # Add expression attribute names if any
        if expression_names:
            update_params["ExpressionAttributeNames"] = expression_names
            
        status_table.update_item(**update_params)
        logger.info(f"Updated documentation status for {cognito_user_id}: {update_dict}")
    except Exception as e:
        logger.error(f"Error updating documentation status: {e}", exc_info=True)


def determine_language_category(file_path):
    """
    Determine the language category of a file based on its extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        str: 'python', 'javascript', or 'unknown'
    """
    _, ext = os.path.splitext(file_path.lower())
    
    if ext in PYTHON_EXTENSIONS:
        return 'python'
    elif ext in JAVASCRIPT_EXTENSIONS:
        return 'javascript'
    else:
        # For other file types, use the detected language type from the codebase
        return get_language_type()


def is_relevant_file(file_path):
    """
    Check if a file is relevant for documentation processing.
    
    Args:
        file_path: Path to the file
        
    Returns:
        bool: True if the file is relevant, False otherwise
    """
    _, ext = os.path.splitext(file_path.lower())
    
    # Skip markdown files (any extension that starts with .md)
    if ext.startswith('.md') or ext in {'.markdown', '.txt', '.json', '.yaml', '.yml', '.csv', '.html', '.css', '.lock'}:
        return False
        
    # Skip files from common directories to avoid including dependencies
    parts = file_path.lower().split(os.sep)
    if any(part in {'node_modules', 'venv', '.git', '.github', '.vscode', 'dist', 'build'} for part in parts):
        return False
    
    # Include all code files
    return True


def get_clustered_modules(driver, eps=0.5, min_samples=3, reduced_dimensions=50, n_base=3, scaling_factor=0.15, max_total_files=40):
    """
    Get modules organized by clusters based on their code embeddings.
    Uses CodeEmbeddingClusterer to identify clusters and FileRelevanceScorer to 
    find the most important files in each cluster.
    
    This implementation replaces the previous topological ordering approach and instead
    focuses on clustering semantically similar files and identifying key modules in each cluster.
    
    JavaScript codebases will select more files than Python codebases due to their typically
    different file structure patterns (more smaller files).
    
    Args:
        driver: Neo4j driver connection
        eps: DBSCAN epsilon parameter (clustering distance threshold)
        min_samples: Minimum samples to form a cluster
        reduced_dimensions: Dimensions to reduce embeddings to
        n_base: Base number of files to select from each cluster
        scaling_factor: Additional files to select based on cluster size
        max_total_files: Maximum total number of files to select across all clusters (default: 40)
        
    Returns:
        List of layers, where each layer represents a cluster of semantically similar files
        and contains a list of (file_path, node_id) tuples
    """
    try:
        logger.info(f"Clustering code files based on semantic similarity (max total files: {max_total_files})...")
        
        # Get language type to adjust parameters
        language_type = get_language_type()
        
        # Apply language-specific adjustments to parameters
        if language_type == 'javascript':
            # JavaScript codebases typically have more smaller files
            # Use more fine-grained clustering with more total files selected
            n_base = max(5, n_base)  # At least 5 files per cluster
            scaling_factor = scaling_factor * 1.5  # 50% higher scaling factor
            eps = eps * 0.9  # Reduce epsilon for tighter clusters
            min_samples = max(2, int(min_samples * 0.8))  # Fewer samples per cluster
            logger.info(f"Using JavaScript-specific parameters: n_base={n_base}, scaling_factor={scaling_factor}, "
                       f"eps={eps}, min_samples={min_samples}")
        else:
            logger.info(f"Using Python-specific parameters: n_base={n_base}, scaling_factor={scaling_factor}, "
                       f"eps={eps}, min_samples={min_samples}")
        
        # Initialize the clusterer
        clusterer = CodeEmbeddingClusterer(
            neo4j_driver=driver,
            eps=eps,
            min_samples=min_samples,
            reduced_dimensions=reduced_dimensions
        )
        
        # Get node IDs for all files
        with driver.session() as session:
            node_id_query = """
            MATCH (m:MODULE)
            WHERE m.file_path IS NOT NULL
            RETURN m.file_path AS file_path, id(m) AS node_id
            """
            node_id_results = list(session.run(node_id_query))
            file_to_node_id = {r["file_path"]: r["node_id"] for r in node_id_results}
            logger.info(f"Found {len(file_to_node_id)} module node IDs")
        
        # Verify we have embeddings first by fetching them
        embeddings = clusterer.get_embeddings_from_pinecone()
        if not embeddings:
            logger.warning("No embeddings available for clustering. Falling back to relevance-based approach.")
            return fallback_relevance_based_modules(driver, max_total_files)
            
        # Get key files per cluster - this gives us initial candidates with their scores
        key_files_dict = clusterer.get_key_files_per_cluster(
            n_base=n_base,
            scaling_factor=scaling_factor
        )
        
        # If key_files_dict is empty, it means clustering either failed or had no results
        if not key_files_dict:
            logger.warning("No clusters or key files found. Falling back to relevance-based approach.")
            return fallback_relevance_based_modules(driver, max_total_files)
        
        # Also get files that weren't assigned to clusters (noise points)
        clusters = clusterer.cluster_files()
        
        # If clusters is empty, it means clustering failed
        if not clusters:
            logger.warning("Clustering returned no results. Falling back to relevance-based approach.")
            return fallback_relevance_based_modules(driver, max_total_files)
            
        noise_files = clusters.get(-1, [])
        
        if noise_files:
            logger.info(f"Found {len(noise_files)} unclustered files (noise points)")
            
            # For noise files, use FileRelevanceScorer to get the most important ones
            file_scorer = FileRelevanceScorer(driver)
            
            relevance_scores = file_scorer.compute_file_scores()
            
            # Score and sort noise files
            scored_noise_files = [(file_path, relevance_scores.get(file_path, 0)) 
                                 for file_path in noise_files]
            scored_noise_files.sort(key=lambda x: x[1], reverse=True)
            
            # Take top percentage of noise files, with language-specific adjustments
            if language_type == 'javascript':
                # JavaScript codebases get more noise files
                percentage = 0.3  # 30% of noise files
                logger.info(f"Using JavaScript-specific noise file percentage: {percentage*100}%")
            else:
                percentage = 0.2  # 20% of noise files
                logger.info(f"Using Python-specific noise file percentage: {percentage*100}%")
                
            top_n_noise = max(3, int(len(scored_noise_files) * percentage))
            top_noise_files = [file_path for file_path, _ in scored_noise_files[:top_n_noise]]
            
            # Add noise files as a special "cluster"
            key_files_dict[-1] = [(file_path, relevance_scores.get(file_path, 0)) 
                                 for file_path in top_noise_files]
            
            logger.info(f"Selected {len(top_noise_files)} noise files out of {len(noise_files)} total")
        
        # Now get file scores for all files to use in the selection process
        # Re-use the FileRelevanceScorer if we already created it for noise files
        if not 'relevance_scores' in locals() or not relevance_scores:
            file_scorer = FileRelevanceScorer(driver)
            relevance_scores = file_scorer.compute_file_scores()
        
        # Calculate total relevance score for each cluster
        cluster_total_relevance = {}
        for cluster_id, files in clusters.items():
            if cluster_id == -1:  # Skip noise cluster
                continue
            
            # Sum up all relevance scores for files in this cluster
            cluster_scores = [relevance_scores.get(file_path, 0) for file_path in files if file_path in relevance_scores]
            
            # Calculate total relevance score
            if cluster_scores:
                cluster_total_relevance[cluster_id] = sum(cluster_scores)
            else:
                cluster_total_relevance[cluster_id] = 0
        
        # Calculate overall total relevance across all clusters for proportion calculation
        total_relevance_sum = sum(cluster_total_relevance.values())
        
        if total_relevance_sum > 0 and cluster_total_relevance:
            logger.info(f"Cluster total relevance scores: {cluster_total_relevance}")
            
            # Calculate how many total files we want to select from all regular clusters
            # Reserve some slots for noise files if they exist
            reserved_for_noise = len(key_files_dict.get(-1, [])) if -1 in key_files_dict else 0
            available_slots = max(0, max_total_files - reserved_for_noise)
            
            # Calculate proportional file allocation for each cluster
            cluster_file_allocation = {}
            available_clusters = [cid for cid in key_files_dict if cid != -1]
            
            # First pass: ensure at least 1 file per cluster
            min_files_per_cluster = 1
            total_min_allocation = min_files_per_cluster * len(available_clusters)
            
            # If we can't even give 1 file per cluster, we need to select the most relevant clusters
            if total_min_allocation > available_slots:
                # Sort clusters by relevance and take only as many as we can afford
                sorted_clusters = sorted(available_clusters, 
                                        key=lambda cid: cluster_total_relevance.get(cid, 0), 
                                        reverse=True)
                available_clusters = sorted_clusters[:available_slots]
                # Update total minimum allocation
                total_min_allocation = len(available_clusters)
            
            # Allocate minimum files to each cluster
            for cluster_id in available_clusters:
                cluster_file_allocation[cluster_id] = min_files_per_cluster
            
            # Remaining slots to distribute proportionally based on relevance
            remaining_slots = available_slots - total_min_allocation
            
            if remaining_slots > 0:
                # For each cluster, calculate proportional allocation
                total_relevance_included = sum(cluster_total_relevance.get(cid, 0) for cid in available_clusters)
                
                if total_relevance_included > 0:
                    for cluster_id in available_clusters:
                        # Calculate proportion of remaining slots based on relevance
                        relevance_proportion = cluster_total_relevance.get(cluster_id, 0) / total_relevance_included
                        additional_files = int(remaining_slots * relevance_proportion)
                        cluster_file_allocation[cluster_id] += additional_files
            
            # Apply the file allocation to each cluster
            for cluster_id, allocation in cluster_file_allocation.items():
                files_with_scores = key_files_dict.get(cluster_id, [])
                
                # Cap at the actual number of files available
                actual_allocation = min(allocation, len(files_with_scores))
                
                # Select the top N files by relevance score
                key_files_dict[cluster_id] = files_with_scores[:actual_allocation]
                
                rel_score = cluster_total_relevance.get(cluster_id, 0)
                rel_proportion = rel_score / total_relevance_sum if total_relevance_sum > 0 else 0
                
                logger.info(f"Cluster {cluster_id} (relevance: {rel_score:.1f}, proportion: {rel_proportion:.3f}): "
                          f"allocated {actual_allocation} files out of {len(files_with_scores)} available")
        
        # Create a list of all potential files with their scores and cluster IDs
        all_potential_files = []
        for cluster_id, files_with_scores in key_files_dict.items():
            layer_description = "unclustered files" if cluster_id == -1 else f"cluster {cluster_id}"
            logger.info(f"Processing {len(files_with_scores)} key files from {layer_description}")
            
            # Convert to (file_path, node_id, score, cluster_id) format, filtering out files without node IDs
            for file_path, score in files_with_scores:
                if file_path in file_to_node_id and is_relevant_file(file_path):
                    # Use score from key_files_dict if available, otherwise use from relevance_scores
                    all_potential_files.append((file_path, file_to_node_id[file_path], score, cluster_id))
                else:
                    logger.warning(f"File {file_path} from cluster {cluster_id} not found in Neo4j or not relevant for documentation")
        
        # Enforce max_total_files limit while preserving cluster representation
        selected_files = []
        cluster_ids = set(item[3] for item in all_potential_files)
        
        # First, ensure we have at least one file from each cluster
        for cluster_id in cluster_ids:
            # Get all files from this cluster
            cluster_files = [f for f in all_potential_files if f[3] == cluster_id]
            # Sort by score descending
            cluster_files.sort(key=lambda x: x[2], reverse=True)
            # Take the highest scored file
            if cluster_files:
                selected_files.append(cluster_files[0])
        
        # If we have space remaining, distribute proportionally across clusters
        remaining_slots = max_total_files - len(selected_files)
        if remaining_slots > 0:
            # Create a list of files not already selected
            remaining_files = [f for f in all_potential_files if f not in selected_files]
            # Sort by score descending
            remaining_files.sort(key=lambda x: x[2], reverse=True)
            # Take up to remaining_slots
            selected_files.extend(remaining_files[:remaining_slots])
        
        logger.info(f"Selected a total of {len(selected_files)} files out of {len(all_potential_files)} potential files")
        
        # Convert to layers format - each cluster becomes a layer
        files_by_cluster = defaultdict(list)
        for file_path, node_id, _, cluster_id in selected_files:
            files_by_cluster[cluster_id].append((file_path, node_id))
        
        layers = []
        for cluster_id, files in files_by_cluster.items():
            layer_description = "unclustered files" if cluster_id == -1 else f"cluster {cluster_id}"
            if files:
                layers.append(files)
                logger.info(f"Added layer from {layer_description} with {len(files)} files")
        
        # If there are no clusters with key files, fall back to a simple relevance-based approach
        if not layers:
            logger.warning("No clusters with key files found. Falling back to relevance-based approach.")
            return fallback_relevance_based_modules(driver, max_total_files)
            
        logger.info(f"Created {len(layers)} layers with a total of {sum(len(layer) for layer in layers)} files (max limit: {max_total_files})")
        return layers
        
    except Exception as e:
        logger.error(f"Error in clustering: {e}", exc_info=True)
        
        logger.warning("Falling back to relevance-based approach...")
        return fallback_relevance_based_modules(driver, max_total_files)


def fallback_relevance_based_modules(driver, max_total_files=40):
    """
    Fallback method that selects important modules based solely on FileRelevanceScorer.
    Used when clustering fails or returns no results.
    
    JavaScript codebases will have more files selected than Python codebases due to their typically
    different file structure patterns (more, smaller files).
    
    Args:
        driver: Neo4j driver connection
        max_total_files: Maximum total number of files to select (default: 40)
        
    Returns:
        List containing a single layer with the most relevant files
    """
    try:
        logger.info(f"Using fallback relevance-based selection with max {max_total_files} files...")
        
        # Get node IDs and files
        with driver.session() as session:
            node_id_query = """
            MATCH (m:MODULE)
            WHERE m.file_path IS NOT NULL
            RETURN m.file_path AS file_path, id(m) AS node_id
            """
            node_id_results = list(session.run(node_id_query))
            file_to_node_id = {r["file_path"]: r["node_id"] for r in node_id_results}
        
        # Get relevance scores
        file_scorer = FileRelevanceScorer(driver)
        
        relevance_scores = file_scorer.compute_file_scores()
        
        # Sort files by relevance score, filtering for relevance
        scored_files = [(file_path, relevance_scores.get(file_path, 0)) 
                       for file_path in file_to_node_id.keys()
                       if is_relevant_file(file_path)]
        scored_files.sort(key=lambda x: x[1], reverse=True)
        
        # Get the language type to adjust selection parameters
        language_type = get_language_type()
        
        # Calculate how many files to select based on language type and max limit
        if language_type == 'javascript':
            percentage = 0.3  # 30% of files
            min_files = 15    # At least 15 files
            logger.info(f"Using JavaScript-specific parameters: selecting top {percentage*100}% of files "
                       f"(minimum {min_files} files, maximum {max_total_files} files)")
        else:
            percentage = 0.2  # 20% of files
            min_files = 10    # At least 10 files
            logger.info(f"Using Python-specific parameters: selecting top {percentage*100}% of files "
                       f"(minimum {min_files} files, maximum {max_total_files} files)")
            
        # Calculate number of files to select, capped by max_total_files
        top_n = min(max_total_files, max(min_files, int(len(scored_files) * percentage)))
        top_files = [file_path for file_path, _ in scored_files[:top_n]]
        
        # Convert to (file_path, node_id) format
        layer = [(file_path, file_to_node_id[file_path]) for file_path in top_files 
                if file_path in file_to_node_id]
        
        logger.info(f"Fallback relevance approach selected {len(layer)} files (max limit: {max_total_files})")
        return [layer]  # Return as a single layer
        
    except Exception as e:
        logger.error(f"Error in fallback relevance-based selection: {e}", exc_info=True)
        
        # Last resort fallback - just return an empty list
        logger.warning("All approaches failed. Returning empty list.")
        return []


def calculate_max_files_limit(driver, language_type=None):
    """
    Calculate the maximum number of files to document based on codebase size and language.
    
    Args:
        driver: Neo4j driver instance
        language_type: 'python', 'javascript', or None (will be detected if None)
    
    Returns:
        int: Maximum number of files to document
    """
    # If language_type is not provided, detect it
    if not language_type:
        language_type = get_language_type()
    
    # Query the total number of modules in the codebase
    total_modules = 0
    try:
        with driver.session() as session:
            query = """
            MATCH (m:MODULE)
            WHERE m.file_path IS NOT NULL
            RETURN count(m) as total
            """
            result = session.run(query)
            record = result.single()
            if record:
                total_modules = record["total"]
                
        logger.info(f"Found {total_modules} total modules in the codebase")
    except Exception as e:
        logger.error(f"Error counting modules: {e}")
        # If we can't get the count, assume a medium-sized codebase
        total_modules = 200
        logger.warning(f"Using default module count of {total_modules}")
    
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
    if total_modules < 100:
        # Small codebase - scale linearly from min_limit to min_limit + (max_limit-min_limit)/3
        scale_factor = total_modules / 100
        file_limit = min_limit + scale_factor * (max_limit - min_limit) / 3
        logger.info(f"Small codebase ({total_modules} files): scaling towards minimum")
    elif total_modules < 500:
        # Medium codebase - scale linearly from min_limit + (max_limit-min_limit)/3 to max_limit - (max_limit-min_limit)/4
        scale_factor = (total_modules - 100) / 400
        file_limit = min_limit + (max_limit - min_limit) / 3 + scale_factor * (max_limit - min_limit) * 0.5
        logger.info(f"Medium codebase ({total_modules} files): scaling proportionally")
    else:
        # Large codebase - scale slightly based on size, but stay close to max_limit
        # For very large codebases, use the max_limit
        scale_factor = min(1.0, (total_modules - 500) / 1500)
        file_limit = max_limit - (max_limit - min_limit) / 4 + scale_factor * (max_limit - min_limit) / 4
        logger.info(f"Large codebase ({total_modules} files): scaling towards maximum")
    
    # Round to nearest integer and enforce limits
    file_limit = int(round(file_limit))
    file_limit = max(min_limit, min(max_limit, file_limit))
    
    logger.info(f"Calculated file limit: {file_limit} files (based on {total_modules} total files and {language_type} language)")
    return file_limit


def main():
    # Initialize env variables
    load_dotenv()

    default_repo_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if len(sys.argv) > 1:
        codebase_path = os.path.abspath(sys.argv[1])
        logger.info(f"Using user-provided codebase path: {codebase_path}")
    else:
        codebase_path = default_repo_path
        logger.info(f"No codebase path argument provided; using default: {codebase_path}")

    # Check if this is a dry run (test mode)
    dry_run = os.getenv("DRY_RUN", "false").lower() in ["true", "1", "yes"]
    if dry_run:
        logger.info("DRY_RUN mode enabled - will only process the first 4 files")

    # Neo4j connection
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_pass = os.getenv("NEO4J_PASSWORD")

    # S3 parameters
    s3_bucket = os.getenv("S3_BUCKET_NAME")
    repo_name = os.getenv("REPO_NAME")
    repo_owner = os.getenv("REPO_OWNER")
    cognito_user_id = os.getenv("COGNITO_USER_ID", "")
    s3_prefix = f"{cognito_user_id}/{repo_owner}/{repo_name}/module"
    
    # Documentation status tracking parameters
    doc_status_timestamp = os.getenv("DOC_STATUS_TIMESTAMP")
    if doc_status_timestamp:
        logger.warning(f"DOC_STATUS_TIMESTAMP is set ({doc_status_timestamp}) but is no longer used")
    
    # Setup DynamoDB for status tracking
    status_table = None
    if cognito_user_id:
        try:
            dynamodb = boto3.resource('dynamodb')
            status_table = dynamodb.Table("docsWorkflowStatus")
            
            # Update status to PROCESSING for filewise stage
            update_doc_status(status_table, cognito_user_id, {
                'filewiseStatus': 'PROCESSING'
            })
        except Exception as e:
            logger.error(f"Error setting up DynamoDB for status tracking: {e}", exc_info=True)
            status_table = None
    
    # Get LLM provider from environment variables
    provider = os.getenv("PROVIDER", "openai")
    # Validate provider (common values are "openai", "anthropic", etc.)
    allowed_providers = {"openai", "anthropic", "azure"}
    if provider.lower() not in allowed_providers:
        logger.warning(f"Unsupported provider '{provider}'. Falling back to 'openai'.")
        provider = "openai"
    logger.info(f"Using LLM provider: {provider}")
    
    # Initialize S3 client
    s3_client = boto3.client('s3')

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass), max_connection_lifetime=200)

    # Generate vector index
    try:
        logger.info("Starting vector index generation for code...")
        
        # Verify that Pinecone is accessible and properly configured
        try:
            # Check Pinecone connection
            pinecone_api_key = os.getenv("PINECONE_API_KEY")
            if not pinecone_api_key:
                logger.error("PINECONE_API_KEY environment variable is not set")
                raise ValueError("PINECONE_API_KEY environment variable is not set")
                
            from pinecone import Pinecone
            pc = Pinecone(api_key=pinecone_api_key)
            
            # Check available indexes
            indexes = pc.list_indexes()
            index_names = [idx.name for idx in indexes]
            logger.info(f"Available Pinecone indexes: {index_names}")
            
            # Check for codegraph-code index
            if "codegraph-code" not in index_names:
                logger.warning("'codegraph-code' index not found in Pinecone. It will be created during indexing.")
                should_clear = False  # Don't need to clear if index doesn't exist
            else:
                logger.info("'codegraph-code' index found in Pinecone. Will add to existing index without clearing.")
                should_clear = False  # Don't clear existing index
        except Exception as e:
            logger.error(f"Error checking Pinecone configuration: {str(e)}")
            logger.warning("Continuing with indexing, but Pinecone operations may fail")
            should_clear = False  # Default to not clearing in case of error
        
        # Proceed with indexing, explicitly setting clear_if_exists=False to preserve existing content
        index_module_code(clear_if_exists=should_clear)
        logger.info("Vector index for code generated successfully")
    except Exception as index_error:
        logger.error(f"Error generating vector index: {str(index_error)}", exc_info=True)
        # Continue anyway since the knowledge graph was created

    logger.info("Beginning parallel documentation generation with file clustering...")

    # Calculate maximum number of files to document based on codebase size and language
    language_type = get_language_type()
    max_total_files = calculate_max_files_limit(driver, language_type)
    logger.info(f"Setting maximum number of files to document to {max_total_files} based on codebase size and language")

    # Get modules organized by clusters - each cluster becomes a layer
    all_layers = get_clustered_modules(driver, max_total_files=max_total_files)
    logger.info(f"Total number of clusters/layers to process: {len(all_layers)}")

    # Count the total number of files to be processed and update status if available
    total_files_to_process = sum(len(layer) for layer in all_layers)
    if status_table and cognito_user_id:
        update_doc_status(status_table, cognito_user_id, {
            'targetFilewiseDocGenFileCount': total_files_to_process
        })
        logger.info(f"Updated target file count in DynamoDB: {total_files_to_process}")

    # If in dry run mode, flatten the layers and take just the first 4 files
    if dry_run:
        # Flatten all layers into a single list of (file_path, node_id) tuples
        all_files = []
        for layer in all_layers:
            all_files.extend(layer)
        
        # Take only the first 4 files
        test_files = all_files[:4]
        
        # Replace all_layers with a single layer containing just the test files
        all_layers = [test_files]
        
        logger.info(f"DRY_RUN: Selected 4 files for processing: {[f[0] for f in test_files]}")

    # Track processed files
    processed_files = set()
    processed_count = 0

    # For each layer of modules
    for layer_idx, layer in enumerate(all_layers):
        # layer is a list of (file_path, node_id)
        if not layer:
            logger.info(f"Skipping empty layer {layer_idx}")
            continue

        logger.info(f"Processing layer {layer_idx + 1}/{len(all_layers)} with {len(layer)} files...")
        logger.info(f"Files in this layer: {[file_path for file_path, _ in layer]}")

        # We process them concurrently with a ThreadPoolExecutor
        futures = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            for file_path, node_id in layer:
                if file_path in processed_files:
                    logger.warning(f"File {file_path} was already processed in a previous layer!")
                    continue

                futures.append(
                    executor.submit(
                        process_file,
                        file_path,
                        node_id,
                        driver,
                        s3_client,
                        s3_bucket,
                        s3_prefix,
                        codebase_path,
                        provider
                    )
                )

            # Wait for all futures to complete
            for future in as_completed(futures):
                try:
                    result = future.result()
                    logger.info(f"Completed file: {result['file_path']}")
                    processed_files.add(result['file_path'])
                    processed_count += 1
                    
                    # Update status in DynamoDB every 5 files
                    if status_table and cognito_user_id and processed_count % 5 == 0:
                        update_doc_status(status_table, cognito_user_id, {
                            'generatedFilewiseFileCount': processed_count
                        })
                        logger.info(f"Updated processed file count in DynamoDB: {processed_count}")
                except Exception as e:
                    logger.error(f"Error in parallel processing: {e}", exc_info=True)

        logger.info(f"Completed processing layer {layer_idx + 1}")
        logger.info(f"Total files processed so far: {len(processed_files)}")
        
        # Update status in DynamoDB after each layer
        if status_table and cognito_user_id:
            update_doc_status(status_table, cognito_user_id, {
                'generatedFilewiseFileCount': processed_count
            })
            logger.info(f"Updated processed file count in DynamoDB after layer {layer_idx+1}: {processed_count}")

    # Final update for processed file count
    if status_table and cognito_user_id:
        update_doc_status(status_table, cognito_user_id, {
            'generatedFilewiseFileCount': processed_count
        })
        logger.info(f"Final update of processed file count in DynamoDB: {processed_count}")

    # Log completion with dry run status if applicable
    if dry_run:
        logger.info(f"DRY_RUN completed. Total files processed: {len(processed_files)}")
    else:
        logger.info(f"Documentation generation complete. Total files processed: {len(processed_files)}")
    
    index_module_documentation()
    logger.info("Indexing Filewise Documentation")
    
    # Update status to COMPLETED for filewise stage
    if status_table and cognito_user_id:
        filewise_status = 'COMPLETED'
        if len(processed_files) < total_files_to_process * 0.7:  # Less than 70% completed
            filewise_status = 'PARTIAL'
            logger.warning(f"Only {len(processed_files)}/{total_files_to_process} files were processed. Marking as PARTIAL.")
            
        update_doc_status(status_table, cognito_user_id, {
            'filewiseStatus': filewise_status
        })
        logger.info(f"Updated filewise status to {filewise_status} in DynamoDB")

    # ----- Trigger Fargate Task (asynchronous) -----
    # Always trigger the Fargate task, even in dry run mode
    try:
        # Check if we should skip Fargate task
        skip_fargate = os.getenv("SKIP_FARGATE_TASK", "false").lower() in ["true", "1", "yes"]
        
        if skip_fargate:
            logger.info("Skipping Fargate task as SKIP_FARGATE_TASK is set")
        else:
            logger.info("Attempting to trigger Fargate task for high-level documentation")
            
            # Create ECS client
            ecs_client = boto3.client('ecs')
            
            # Just directly try to run the task without checking if the cluster exists
            cluster_name = 'overall_workflow_cluster'
            
            # Include the documentation status timestamp in environment variables
            env_vars = [
                {'name': 'REPO_NAME', 'value': repo_name},
                {'name': 'REPO_OWNER', 'value': repo_owner},
                {'name': 'REPO_DESCRIPTION', 'value': os.getenv("REPO_DESCRIPTION")},
                {'name': 'PROVIDER', 'value': provider},
                {'name': 'NEO4J_URI', 'value': os.getenv("NEO4J_URI", "")},
                {'name': 'NEO4J_USER', 'value': os.getenv("NEO4J_USER", "")},
                {'name': 'NEO4J_PASSWORD', 'value': os.getenv("NEO4J_PASSWORD", "")},
                {'name': 'OPENAI_API_KEY', 'value': os.getenv("OPENAI_API_KEY", "")},
                {'name': 'ANTHROPIC_API_KEY', 'value': os.getenv("ANTHROPIC_API_KEY", "")},
                {'name': 'GOOGLE_API_KEY', 'value': os.getenv("GOOGLE_API_KEY", "")},
                {'name': 'PINECONE_API_KEY', 'value': os.getenv("PINECONE_API_KEY", "")},
                {'name': 'PINECONE_ENV', 'value': os.getenv("PINECONE_ENV", "")},
                {'name': 'PINECONE_INDEX', 'value': os.getenv("PINECONE_INDEX", "")},
                {'name': 'S3_BUCKET_NAME', 'value': os.getenv("S3_BUCKET_NAME", "")},
                {'name': 'COGNITO_USER_ID', 'value': cognito_user_id}
            ]
            
            # Add timestamp for status tracking if available
            if cognito_user_id:
                env_vars.append({'name': 'COGNITO_USER_ID', 'value': cognito_user_id})
                
            # Add provider if it's specified
            if provider:
                env_vars.append({'name': 'PROVIDER', 'value': provider})
                
            ecs_client.run_task(
                cluster=cluster_name,
                launchType='FARGATE',
                taskDefinition='overall_workflow:3',
                count=1,
                overrides={
                    'containerOverrides': [
                        {
                            'name': 'overall_workflow',
                            'environment': env_vars
                        }
                    ]
                },
                networkConfiguration={
                    'awsvpcConfiguration': {
                        'subnets': ['subnet-05cd1403c6634fc9b'],
                        'securityGroups': ['sg-0a6053ef4e73fef20'],
                        'assignPublicIp': 'ENABLED'
                    }
                }
            )
            # Update log message to indicate task was triggered in dry run mode if applicable
            if dry_run:
                logger.info("Fargate task triggered successfully for high-level documentation generation (during dry run).")
            else:
                logger.info("Fargate task triggered successfully for high-level documentation generation.")
    except Exception as task_error:
        logger.error("Error triggering Fargate task for high-level documentation: %s", task_error, exc_info=True)
        logger.warning("Continuing without high-level documentation generation")
        
        # Update status to FAILED if the Fargate task didn't trigger
        if status_table and cognito_user_id:
            update_doc_status(status_table, cognito_user_id, {
                'error': f"Error triggering high-level documentation: {str(task_error)}"
            })
    # ----- End Triggering Fargate Task -----

    driver.close()


def process_file(file_path, node_id, driver, s3_client, bucket, s3_prefix, codebase_path, provider):
    """
    Generates docs for a single file (in a worker thread), then saves them
    in Neo4j and uploads to S3.
    
    Args:
        file_path: Path to the file to process
        node_id: Neo4j node ID for the file
        driver: Neo4j driver connection
        s3_client: boto3 S3 client
        bucket: S3 bucket name
        s3_prefix: S3 prefix for storage
        codebase_path: Path to the codebase root
        provider: LLM provider
    """
    logger.info(f"Starting documentation generation for {file_path}")
    
    # Skip specific files or directories (applicable to all languages)
    if any(skip_dir in file_path for skip_dir in ['node_modules', '.git', 'dist', 'build']):
        logger.info(f"Skipping excluded file/directory: {file_path}")
        return {"file_path": file_path, "status": "skipped"}

    # Description of the codebase
    topic = os.getenv("REPO_DESCRIPTION")
    
    # Get repo owner and name from environment variables
    repo_owner = os.getenv("REPO_OWNER")
    repo_name = os.getenv("REPO_NAME")
    
    # Get cognito user ID for S3 paths
    cognito_user_id = os.getenv("COGNITO_USER_ID", "")
    
    # Determine the language category of the file
    language_category = detect_file_language(file_path, driver)
    logger.info(f"Detected language category for {file_path}: {language_category}")

    try:
        # Run STORM workflow with language category information
        workflow = STORMWorkflow(topic, file_path, language_category=language_category, provider=provider)
        reports = workflow.run()
        
        # Extract both types of reports depending on run() output format
        if isinstance(reports, dict):
            # Standard dictionary return format from STORMWorkflow.run()
            comprehensive_report_raw = reports.get("comprehensive_report", "")
            # prefer new key but fall back to old for compatibility
            human_report_raw = reports.get("human_report", reports.get("concise_report", ""))
        elif hasattr(reports, 'values') and isinstance(reports.values, dict):
            # LangGraph checkpoint format - values dictionary contains the actual data
            comprehensive_report_raw = reports.values.get("comprehensive_report", "")
            human_report_raw = reports.values.get("human_report", reports.values.get("concise_report", ""))
        else:
            # Fallback: assume the whole output is a comprehensive report string
            comprehensive_report_raw = reports
            human_report_raw = ""

        # We want the YAML front-matter header to be present only in the `.mdc` file.
        # `comprehensive_report_raw` already contains the header (added in STORMWorkflow),
        # while `human_report_raw` does **not**.  So:
        #   • coding_tool_doc (.mdc)  ← comprehensive_report_raw  (WITH header)
        #   • human_doc (.md)        ← human_report_raw       (NO header)

        coding_tool_doc = str(comprehensive_report_raw) if comprehensive_report_raw is not None else ""
        human_doc = str(human_report_raw) if human_report_raw is not None else ""

        logger.info(f"Storm workflow finished for {file_path}")
        logger.debug(f"Generated human doc length: {len(human_doc) if human_doc else 0}")
        logger.debug(f"Generated coding tool doc length: {len(coding_tool_doc) if coding_tool_doc else 0}")

        # ------------------------------------------------------------
        # Save human-oriented documentation (NO header) -> .human/rules/module/
        # ------------------------------------------------------------
        if human_doc:
            human_doc_key = f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/module/{file_path}.md"
            
            try:
                # Extract content from any kind of object and convert to bytes
                def get_content_bytes(obj):
                    """Extract content from any kind of object and convert to bytes."""
                    if obj is None:
                        return b""
                    if isinstance(obj, bytes):
                        return obj
                    if hasattr(obj, 'content'):
                        return str(obj.content).encode('utf-8')
                    if isinstance(obj, dict) and 'content' in obj:
                        return str(obj['content']).encode('utf-8')
                    return str(obj).encode('utf-8')
                
                # Get bytes for S3 upload
                human_doc_bytes = get_content_bytes(human_doc)
                logger.debug(f"Uploading {len(human_doc_bytes)} bytes of human doc to S3")
                
                # Upload to S3
                s3_client.put_object(
                    Bucket=bucket,
                    Key=human_doc_key,
                    Body=human_doc_bytes,
                    ContentType="text/markdown"
                )
                logger.info(f"Uploaded human documentation to S3: {human_doc_key}")
            except Exception as e:
                logger.error(f"Error uploading human doc to S3: {e}", exc_info=True)
        else:
            logger.warning(f"No human doc generated for {file_path}")
            
        # ------------------------------------------------------------
        # Save Cursor (.mdc) documentation (WITH header) -> .cursor/rules/module/
        # ------------------------------------------------------------
        if coding_tool_doc:
            coding_tool_doc_key = f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/module/{file_path}.mdc"
            
            try:
                coding_tool_doc_bytes = get_content_bytes(coding_tool_doc)
                logger.debug(f"Uploading {len(coding_tool_doc_bytes)} bytes of coding tool doc to S3")
                
                # Upload to S3
                s3_client.put_object(
                    Bucket=bucket,
                    Key=coding_tool_doc_key,
                    Body=coding_tool_doc_bytes,
                    ContentType="text/markdown"
                )
                logger.info(f"Uploaded coding tool documentation to S3: {coding_tool_doc_key}")
            except Exception as e:
                logger.error(f"Error uploading coding tool doc to S3: {e}", exc_info=True)
        else:
            logger.warning(f"No coding tool doc generated for {file_path}")

        # Save human-oriented integration doc (for documentation) to Neo4j
        with driver.session() as session:
            session.run("""
                MATCH (m:MODULE) 
                WHERE id(m) = $node_id
                SET m.documentation = $doc
            """, {
                "node_id": node_id,
                "doc": coding_tool_doc
            })
            logger.info(f"Updated Neo4j documentation with coding tool doc for {file_path}")

        return {
            "file_path": file_path, 
            "human_doc": human_doc, 
            "coding_tool_doc": coding_tool_doc
        }

    except Exception as e:
        logger.error(f"Error processing file {file_path}: {e}", exc_info=True)
        raise  # Re-raise to be caught by the main thread

def detect_file_language(file_path, driver):
    """
    Determine the language category of a file based on its extension and Neo4j metadata.
    
    Args:
        file_path: Path to the file to analyze
        driver: Neo4j driver connection
        
    Returns:
        str: Language category ('python', 'javascript', or 'unknown')
    """
    # First use file extension to determine language
    _, ext = os.path.splitext(file_path.lower())
    
    # Python extensions
    if ext in PYTHON_EXTENSIONS:
        return 'python'
    # JavaScript/TypeScript extensions
    elif ext in JAVASCRIPT_EXTENSIONS:
        return 'javascript'
        
    # If extension doesn't give a clear answer, check Neo4j for module type
    try:
        with driver.session() as session:
            # Query to determine if this is a JavaScript or Python module based on Neo4j node labels
            query = """
            MATCH (m:MODULE {file_path: $file_path})
            RETURN
                CASE WHEN exists((m)-[:EXPORTS]->()) THEN 'javascript'
                     WHEN exists((m)-[:DEPENDS_ON]->()) THEN 'python'
                     ELSE 'unknown'
                END as language
            """
            
            result = session.run(query, {"file_path": file_path})
            record = result.single()
            
            if record and record["language"] != 'unknown':
                logger.info(f"Detected language from Neo4j for {file_path}: {record['language']}")
                return record["language"]
    except Exception as e:
        logger.warning(f"Error detecting language from Neo4j for {file_path}: {e}")
    
    # Fall back to global language type as determined by codebase analysis
    language_type = get_language_type()
    logger.info(f"Using global language type for {file_path}: {language_type}")
    return language_type

if __name__ == "__main__":
    main()
