import os
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
import json
import sys
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple, Any
#sys.path.append("/Users/arjungathwala/DevRox/DevRox")

from codegraph.codegraph.topological_order import FileRelevanceScorer, CodeEmbeddingClusterer
from codegraph.codegraph.utils.logger import logger
from codegraph.codegraph.storm_workflow import STORMWorkflow
from neo4j import GraphDatabase
from codegraph.chatbot.vector_index import index_module_documentation


# Define file extension sets for different language categories
PYTHON_EXTENSIONS = {'.py', '.pyx', '.pyi', '.ipynb'}
JAVASCRIPT_EXTENSIONS = {'.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs'}


def load_language_info():
    """
    Load language information from S3 that was stored by the language detector.
    
    Returns:
        dict: Language information including primary_language and language_category
        
    Raises:
        ValueError: If required environment variables are missing
        Exception: If there's an error loading language info from S3
    """
    # Get S3 bucket from environment variables
    s3_bucket = os.getenv("S3_BUCKET_NAME")
    repo_name = os.getenv("REPO_NAME")
    repo_owner = os.getenv("REPO_OWNER")
    
    if not all([s3_bucket, repo_name, repo_owner]):
        # Try to use direct environment variables
        primary_language = os.getenv("PRIMARY_LANGUAGE")
        language_category = os.getenv("LANGUAGE_CATEGORY")
        
        if not primary_language or not language_category:
            missing_vars = []
            if not primary_language:
                missing_vars.append("PRIMARY_LANGUAGE")
            if not language_category:
                missing_vars.append("LANGUAGE_CATEGORY")
            raise ValueError(f"Missing required environment variables: {', '.join(missing_vars)}")
        
        logger.info(f"Using language information from environment: {primary_language} (category: {language_category})")
        return {
            "primary_language": primary_language,
            "language_category": language_category
        }
    
    try:
        s3_key = f"{repo_name}/{repo_owner}/language_info.json"
        
        s3_client = boto3.client("s3")
        response = s3_client.get_object(Bucket=s3_bucket, Key=s3_key)
        content = response["Body"].read().decode("utf-8")
        language_info = json.loads(content)
        
        # Validate that required fields exist in the loaded data
        if "primary_language" not in language_info or "language_category" not in language_info:
            missing_fields = []
            if "primary_language" not in language_info:
                missing_fields.append("primary_language")
            if "language_category" not in language_info:
                missing_fields.append("language_category")
            raise ValueError(f"Language info from S3 missing required fields: {', '.join(missing_fields)}")
        
        logger.info(f"Loaded language information: {language_info['primary_language']} "
                   f"(category: {language_info['language_category']})")
        
        return language_info
    except Exception as e:
        logger.error(f"Error loading language info from S3: {e}")
        raise


def is_relevant_file(file_path, language_category):
    """
    Check if a file is relevant for the given language category.
    
    Args:
        file_path: Path to the file
        language_category: Language category (python, javascript, etc.)
        
    Returns:
        bool: True if the file is relevant, False otherwise
    """
    _, ext = os.path.splitext(file_path.lower())
    
    # Skip common non-code files
    if ext in {'.md', '.txt', '.json', '.yaml', '.yml', '.csv', '.html', '.css', '.lock'}:
        return False
        
    # Skip files from common directories to avoid including dependencies
    parts = file_path.lower().split(os.sep)
    if any(part in {'node_modules', 'venv', '.git', '.github', '.vscode', 'dist', 'build'} for part in parts):
        return False
    
    # Check language-specific relevance
    if language_category == 'python':
        return ext in PYTHON_EXTENSIONS
    elif language_category == 'javascript':
        return ext in JAVASCRIPT_EXTENSIONS
    
    # For unknown languages, be inclusive
    return True


def get_clustered_modules(driver, eps=0.5, min_samples=3, reduced_dimensions=50, n_base=3, scaling_factor=0.15):
    """
    Get modules organized by clusters based on their code embeddings.
    Uses CodeEmbeddingClusterer to identify clusters and FileRelevanceScorer to 
    find the most important files in each cluster.
    
    This implementation replaces the previous topological ordering approach and instead
    focuses on clustering semantically similar files and identifying key modules in each cluster.
    
    Args:
        driver: Neo4j driver connection
        eps: DBSCAN epsilon parameter (clustering distance threshold)
        min_samples: Minimum samples to form a cluster
        reduced_dimensions: Dimensions to reduce embeddings to
        n_base: Base number of files to select from each cluster
        scaling_factor: Additional files to select based on cluster size
        
    Returns:
        List of layers, where each layer represents a cluster of semantically similar files
        and contains a list of (file_path, node_id) tuples
        
    Raises:
        ValueError: If no language information is available
    """
    try:
        logger.info("Clustering code files based on semantic similarity...")
        
        # Load language information to configure the clusterer appropriately
        language_info = load_language_info()
        language_category = language_info.get("language_category")
        primary_language = language_info.get("primary_language")
        
        if not language_category or not primary_language:
            missing = []
            if not primary_language:
                missing.append("primary_language")
            if not language_category:
                missing.append("language_category")
            raise ValueError(f"Required language information missing for clustering: {', '.join(missing)}")
        
        logger.info(f"Processing codebase with primary language: {primary_language}")
        logger.info(f"Using knowledge graph schema for: {language_category}")
        
        # Configure language-specific parameters
        if language_category == 'javascript':
            logger.info("Using JavaScript-specific clustering parameters")
            # Adjust clustering parameters for JavaScript/TypeScript codebases if needed
            # JavaScript projects often have more files, so we might need different parameters
            if min_samples == 3:
                min_samples = 2  # Adjust for JS project structure which often has many smaller files
        
        # Initialize the clusterer with language information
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
        
        # Get key files per cluster
        key_files_dict = clusterer.get_key_files_per_cluster(
            n_base=n_base,
            scaling_factor=scaling_factor
        )
        
        # Also get files that weren't assigned to clusters (noise points)
        clusters = clusterer.cluster_files()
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
            
            # Take top 20% of noise files
            top_n_noise = max(3, int(len(scored_noise_files) * 0.2))
            top_noise_files = [file_path for file_path, _ in scored_noise_files[:top_n_noise]]
            
            # Add noise files as a special "cluster"
            key_files_dict[-1] = [(file_path, relevance_scores.get(file_path, 0)) 
                                 for file_path in top_noise_files]
        
        # Convert to layers format - each cluster becomes a layer
        layers = []
        
        for cluster_id, files_with_scores in key_files_dict.items():
            layer_description = "unclustered files" if cluster_id == -1 else f"cluster {cluster_id}"
            logger.info(f"Processing {len(files_with_scores)} key files from {layer_description}")
            
            # Convert to (file_path, node_id) format, filtering out files without node IDs
            # Also filter by language relevance
            layer = []
            for file_path, score in files_with_scores:
                if file_path in file_to_node_id and is_relevant_file(file_path, language_category):
                    layer.append((file_path, file_to_node_id[file_path]))
                    logger.debug(f"Adding {file_path} (score: {score:.4f}) to layer")
                else:
                    logger.warning(f"File {file_path} from cluster {cluster_id} not found in Neo4j or not relevant for {language_category}")
            
            if layer:
                layers.append(layer)
                logger.info(f"Added layer from {layer_description} with {len(layer)} files")
        
        # If there are no clusters with key files, fall back to a simple relevance-based approach
        if not layers:
            logger.warning("No clusters with key files found. Falling back to relevance-based approach.")
            return fallback_relevance_based_modules(driver, language_category)
            
        logger.info(f"Created {len(layers)} layers with a total of {sum(len(layer) for layer in layers)} files")
        return layers
        
    except Exception as e:
        logger.error(f"Error in clustering: {e}", exc_info=True)
        
        # Get language category again to ensure we have it for the fallback
        try:
            language_info = load_language_info()
            language_category = language_info.get("language_category")
            if not language_category:
                raise ValueError("Required language_category is missing")
                
            logger.warning("Falling back to relevance-based approach...")
            return fallback_relevance_based_modules(driver, language_category)
        except Exception as nested_e:
            logger.error(f"Fatal error getting language information for fallback: {nested_e}", exc_info=True)
            raise


def fallback_relevance_based_modules(driver, language_category):
    """
    Fallback method that selects important modules based solely on FileRelevanceScorer.
    Used when clustering fails or returns no results.
    
    Args:
        driver: Neo4j driver connection
        language_category: The language category (required)
        
    Returns:
        List containing a single layer with the most relevant files
    """
    try:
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
        
        # Sort files by relevance score, filtering for language relevance
        scored_files = [(file_path, relevance_scores.get(file_path, 0)) 
                       for file_path in file_to_node_id.keys()
                       if is_relevant_file(file_path, language_category)]
        scored_files.sort(key=lambda x: x[1], reverse=True)
        
        # Take the top 20% most relevant files, or at least 10 files
        top_n = max(10, int(len(scored_files) * 0.2))
        top_files = [file_path for file_path, _ in scored_files[:top_n]]
        
        # Convert to (file_path, node_id) format
        layer = [(file_path, file_to_node_id[file_path]) for file_path in top_files 
                if file_path in file_to_node_id]
        
        logger.info(f"Fallback relevance approach selected {len(layer)} files for {language_category}")
        return [layer]  # Return as a single layer
        
    except Exception as e:
        logger.error(f"Error in fallback relevance-based selection: {e}", exc_info=True)
        
        # Last resort fallback - just return an empty list
        logger.warning("All approaches failed. Returning empty list.")
        return []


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

    # Load language information
    language_info = load_language_info()
    primary_language = language_info.get("primary_language")
    language_category = language_info.get("language_category")
    
    # Additional validation to ensure we have required language info
    if not primary_language or not language_category:
        missing = []
        if not primary_language:
            missing.append("primary_language")
        if not language_category:
            missing.append("language_category")
        raise ValueError(f"Required language information missing: {', '.join(missing)}")
    
    logger.info(f"Working with {primary_language} codebase (category: {language_category})")

    # Neo4j connection
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_pass = os.getenv("NEO4J_PASSWORD")

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass), max_connection_lifetime=200)

    # S3 config
    s3_bucket = os.getenv("S3_BUCKET_NAME")
    REPO_NAME = os.getenv(f"REPO_NAME")
    REPO_OWNER = os.getenv(f"REPO_OWNER")
    s3_prefix = f"{REPO_NAME}/{REPO_OWNER}/module"

    s3_client = boto3.client("s3", region_name="us-east-1")

    logger.info("Beginning parallel documentation generation with file clustering...")

    # Get modules organized by clusters - each cluster becomes a layer
    all_layers = get_clustered_modules(driver)
    logger.info(f"Total number of clusters/layers to process: {len(all_layers)}")

    # Track processed files
    processed_files = set()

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
                        language_category
                    )
                )

            # Wait for all futures to complete
            for future in as_completed(futures):
                try:
                    result = future.result()
                    logger.info(f"Completed file: {result['file_path']}")
                    processed_files.add(result['file_path'])
                except Exception as e:
                    logger.error(f"Error in parallel processing: {e}", exc_info=True)

        logger.info(f"Completed processing layer {layer_idx + 1}")
        logger.info(f"Total files processed so far: {len(processed_files)}")

    logger.info(f"Documentation generation complete. Total files processed: {len(processed_files)}")
    
    index_module_documentation()
    logger.info("Indexing Filewise Documentation")

    # ----- Trigger Fargate Task (asynchronous) -----
    ecs_client = boto3.client('ecs')
    try:
        # Trigger the task without needing to capture its output
        ecs_client.run_task(
            cluster='overall_workflow_cluster',
            launchType='FARGATE',
            taskDefinition='overall_workflow:1',
            count=1,
            overrides={
                'containerOverrides': [
                    {
                        'name': 'highlevel_documentation',
                        'environment': [
                            {'name': 'repo_name', 'value': REPO_NAME},
                            {'name': 'repo_owner', 'value': REPO_OWNER},
                            {'name': 'repo_description', 'value': os.getenv("REPO_DESCRIPTION")}
                        ]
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
        logger.info("Fargate task triggered successfully for high-level documentation generation.")
    except Exception as task_error:
        logger.error("Error triggering Fargate task for high-level documentation: %s", task_error, exc_info=True)
    # ----- End Triggering Fargate Task -----

    driver.close()


def process_file(file_path, node_id, driver, s3_client, bucket, s3_prefix, codebase_path, language_category):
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
        language_category: The language category (required)
    """
    logger.info(f"Starting documentation generation for {file_path}")
    
    # Skip specific files or directories (applicable to all languages)
    if any(skip_dir in file_path for skip_dir in ['node_modules', '.git', 'dist', 'build']):
        logger.info(f"Skipping excluded file/directory: {file_path}")
        return {"file_path": file_path, "status": "skipped"}

    # Description of the codebase
    topic = os.getenv("REPO_DESCRIPTION")

    try:
        # Run STORM workflow with language category information
        workflow = STORMWorkflow(topic, file_path, language_category=language_category)
        reports = workflow.run()
        
        # Extract both types of reports
        comprehensive_report = reports.get("comprehensive_report", "")
        concise_report = reports.get("concise_report", "")

        logger.info(f"Storm workflow finished for {file_path}")
        logger.debug(f"Generated comprehensive report length: {len(comprehensive_report) if comprehensive_report else 0}")
        logger.debug(f"Generated concise report length: {len(concise_report) if concise_report else 0}")

        # Save comprehensive report (for AI coding tools) to S3
        if comprehensive_report:
            # Compute the file's relative path with respect to the codebase root.
            # Then change the file extension to .md to preserve the folder structure.
            relative_file_path = os.path.relpath(file_path, codebase_path)
            file_without_ext, _ = os.path.splitext(relative_file_path)
            object_key = os.path.join(s3_prefix, file_without_ext + ".md")

            try:
                s3_client.put_object(
                    Bucket=bucket,
                    Key=object_key,
                    Body=comprehensive_report.encode("utf-8")
                )
                logger.info(f"Uploaded comprehensive documentation to S3: {object_key}")
            except Exception as e:
                logger.error(f"Error uploading to S3: {e}", exc_info=True)
        else:
            logger.warning(f"No comprehensive report generated for {file_path}")

        # Save concise integration report (for documentation) to Neo4j
        with driver.session() as session:
            session.run("""
                MATCH (m:MODULE) 
                WHERE id(m) = $node_id
                SET m.documentation = $doc
            """, {
                "node_id": node_id,
                "doc": concise_report
            })
            logger.info(f"Updated Neo4j documentation with concise report for {file_path}")

        return {"file_path": file_path, "comprehensive_report": comprehensive_report, "concise_report": concise_report}

    except Exception as e:
        logger.error(f"Error processing file {file_path}: {e}", exc_info=True)
        raise  # Re-raise to be caught by the main thread

if __name__ == "__main__":
    main()
