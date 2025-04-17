import os
import json
import logging
import boto3
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Any, Optional

from neo4j import GraphDatabase

# Import your existing modules
from codegraph.codegraph.storm_workflow import STORMWorkflow
from codegraph.chatbot.vector_index import index_module_documentation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """
    Main entry point for the documentation generator.
    
    This script:
    1. Retrieves the list of changed and deleted files from environment variables
    2. Generates documentation for changed files using STORMWorkflow
    3. Updates S3 and Neo4j with the new documentation
    4. Removes documentation for deleted files
    5. Reindexes the documentation
    6. Optionally triggers the high-level documentation Lambda
    """
    logger.info("Starting documentation generation task")
    
    start_time = time.time()
    
    try:
        # Get repository information from environment variables
        repo_owner = os.environ.get('REPO_OWNER')
        repo_name = os.environ.get('REPO_NAME')
        repo_description = os.environ.get('REPO_DESCRIPTION', f"{repo_name} repository")
        
        # Get file lists from environment variables
        changed_files_json = os.environ.get('CHANGED_FILES', '[]')
        deleted_files_json = os.environ.get('DELETED_FILES', '[]')
        
        # Parse file lists
        try:
            changed_files = json.loads(changed_files_json)
            deleted_files = json.loads(deleted_files_json)
            logger.info(f"Processing {len(changed_files)} changed files and {len(deleted_files)} deleted files")
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse file lists: {e}")
            return 1
        
        # Check if there are any files to process
        if not changed_files and not deleted_files:
            logger.info("No files to process")
            return 0
        
        # Initialize Neo4j connection
        neo4j_uri = os.environ.get('NEO4J_URI')
        neo4j_user = os.environ.get('NEO4J_USER')
        neo4j_password = os.environ.get('NEO4J_PASSWORD')
        
        if not all([neo4j_uri, neo4j_user, neo4j_password]):
            logger.error("Neo4j connection parameters not configured")
            return 1
        
        # Initialize S3 client
        s3_bucket = os.environ.get('S3_BUCKET_NAME')
        s3_prefix = f"{repo_name}/{repo_owner}/module"
        
        if not s3_bucket:
            logger.error("S3 bucket not configured")
            return 1
            
        s3_client = boto3.client('s3')
        
        # Get absolute path to codebase
        codebase_path = os.environ.get('CODEBASE_PATH', '/app/codebase')
        
        # Connect to Neo4j
        driver = GraphDatabase.driver(
            neo4j_uri, 
            auth=(neo4j_user, neo4j_password),
            max_connection_lifetime=200
        )
        
        try:
            # 1. Process changed files
            if changed_files:
                process_result = process_changed_files(
                    changed_files,
                    driver,
                    s3_client,
                    s3_bucket,
                    s3_prefix,
                    codebase_path,
                    repo_description
                )
                logger.info(f"Processed {process_result['count']} files, {process_result['success']} successfully")
            
            # 2. Process deleted files
            if deleted_files:
                delete_result = process_deleted_files(
                    deleted_files,
                    driver,
                    s3_client,
                    s3_bucket,
                    s3_prefix,
                    codebase_path
                )
                logger.info(f"Processed {delete_result['count']} deleted files, {delete_result['success']} successfully")
            
            # 3. Reindex documentation
            logger.info("Reindexing documentation")
            index_module_documentation()
            
            # 4. Trigger high-level documentation Lambda (if needed)
            trigger_high_documentation_lambda(repo_owner, repo_name, repo_description)
            
            end_time = time.time()
            logger.info(f"Documentation generation completed in {end_time - start_time:.2f} seconds")
            return 0
            
        finally:
            # Close Neo4j connection
            if driver:
                driver.close()
                
    except Exception as e:
        logger.error(f"Error in documentation generation: {str(e)}", exc_info=True)
        return 1


def process_changed_files(
    file_paths: List[str],
    driver: GraphDatabase.driver,
    s3_client: Any,
    bucket: str,
    s3_prefix: str,
    codebase_path: str,
    repo_description: str
) -> Dict[str, int]:
    """
    Process changed files to generate and update documentation.
    
    Args:
        file_paths: List of file paths to process
        driver: Neo4j driver
        s3_client: Boto3 S3 client
        bucket: S3 bucket name
        s3_prefix: S3 prefix for documentation files
        codebase_path: Path to the codebase
        repo_description: Repository description
        
    Returns:
        Dictionary with processing statistics
    """
    logger.info(f"Processing {len(file_paths)} changed files")
    
    # Get file nodes from Neo4j
    file_nodes = get_file_nodes_from_paths(driver, file_paths)
    
    if not file_nodes:
        logger.warning("No files found in the knowledge graph")
        return {"count": len(file_paths), "success": 0, "error": len(file_paths)}
    
    logger.info(f"Found {len(file_nodes)} files in the knowledge graph")
    
    # Process files in parallel
    results = {"count": len(file_nodes), "success": 0, "error": 0}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {}
        
        for file_path, node_id in file_nodes:
            future = executor.submit(
                process_single_file,
                file_path,
                node_id,
                driver,
                s3_client,
                bucket,
                s3_prefix,
                codebase_path,
                repo_description
            )
            futures[future] = file_path
        
        # Process results
        for future in as_completed(futures):
            file_path = futures[future]
            try:
                result = future.result()
                if result.get("success", False):
                    results["success"] += 1
                    logger.info(f"Successfully processed file: {file_path}")
                else:
                    results["error"] += 1
                    logger.error(f"Failed to process file: {file_path}, error: {result.get('error', 'Unknown error')}")
            except Exception as e:
                results["error"] += 1
                logger.error(f"Exception processing file {file_path}: {str(e)}")
    
    return results


def get_file_nodes_from_paths(driver: GraphDatabase.driver, file_paths: List[str]) -> List[Tuple[str, int]]:
    """
    Get Neo4j node IDs for the given file paths.
    
    Args:
        driver: Neo4j driver
        file_paths: List of file paths
        
    Returns:
        List of tuples (file_path, node_id)
    """
    file_nodes = []
    
    with driver.session() as session:
        for file_path in file_paths:
            # Query Neo4j to find the file
            result = session.run("""
                MATCH (m:MODULE)
                WHERE m.file_path = $file_path
                RETURN id(m) as node_id, m.file_path as filepath
            """, {"file_path": file_path})
            
            records = list(result)
            if records:
                for record in records:
                    file_nodes.append((record["filepath"], record["node_id"]))
    
    return file_nodes


def process_single_file(
    file_path: str,
    node_id: int,
    driver: GraphDatabase.driver,
    s3_client: Any,
    bucket: str,
    s3_prefix: str,
    codebase_path: str,
    repo_description: str
) -> Dict[str, Any]:
    """
    Process a single file to generate documentation and update storage.
    
    Args:
        file_path: Path to the file
        node_id: Neo4j node ID
        driver: Neo4j driver
        s3_client: Boto3 S3 client
        bucket: S3 bucket name
        s3_prefix: S3 prefix for documentation files
        codebase_path: Path to the codebase
        repo_description: Repository description
        
    Returns:
        Dictionary with processing result
    """
    logger.info(f"Processing file: {file_path}")
    
    try:
        # Generate documentation using STORMWorkflow
        workflow = STORMWorkflow(repo_description, file_path)
        outline = workflow.run()
        
        if not outline:
            logger.warning(f"No documentation generated for {file_path}")
            return {"success": False, "error": "No documentation generated"}
        
        # Save to S3
        s3_result = save_documentation_to_s3(
            outline,
            file_path,
            s3_client,
            bucket,
            s3_prefix,
            codebase_path
        )
        
        if not s3_result["success"]:
            return {"success": False, "error": s3_result["error"]}
        
        # Update Neo4j
        neo4j_result = update_documentation_in_neo4j(
            outline,
            node_id,
            driver,
            s3_result["object_key"]
        )
        
        if not neo4j_result["success"]:
            return {"success": False, "error": neo4j_result["error"]}
        
        return {
            "success": True,
            "file_path": file_path,
            "s3_key": s3_result["object_key"]
        }
    
    except Exception as e:
        logger.error(f"Error processing file {file_path}: {str(e)}", exc_info=True)
        return {"success": False, "error": str(e)}


def save_documentation_to_s3(
    documentation: str,
    file_path: str,
    s3_client: Any,
    bucket: str,
    s3_prefix: str,
    codebase_path: str
) -> Dict[str, Any]:
    """
    Save documentation to S3.
    
    Args:
        documentation: Documentation content
        file_path: Path to the file
        s3_client: Boto3 S3 client
        bucket: S3 bucket name
        s3_prefix: S3 prefix for documentation files
        codebase_path: Path to the codebase
        
    Returns:
        Dictionary with result information
    """
    try:
        # Compute the file's relative path and S3 key
        relative_file_path = os.path.relpath(file_path, codebase_path)
        file_without_ext, _ = os.path.splitext(relative_file_path)
        object_key = os.path.join(s3_prefix, file_without_ext + ".md")
        
        # Upload to S3
        s3_client.put_object(
            Bucket=bucket,
            Key=object_key,
            Body=documentation.encode("utf-8"),
            ContentType="text/markdown"
        )
        
        logger.info(f"Uploaded documentation to S3: {object_key}")
        
        return {
            "success": True,
            "object_key": object_key
        }
    
    except Exception as e:
        logger.error(f"Error saving documentation to S3: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }


def update_documentation_in_neo4j(
    documentation: str,
    node_id: int,
    driver: GraphDatabase.driver,
    s3_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Update documentation in Neo4j.
    
    Args:
        documentation: Documentation content
        node_id: Neo4j node ID
        driver: Neo4j driver
        s3_key: S3 object key (optional)
        
    Returns:
        Dictionary with result information
    """
    try:
        with driver.session() as session:
            properties = {
                "node_id": node_id,
                "doc": documentation
            }
            
            query = """
                MATCH (m:MODULE) 
                WHERE id(m) = $node_id
                SET m.documentation = $doc
            """
            
            # Add S3 link if available
            if s3_key:
                query = """
                    MATCH (m:MODULE) 
                    WHERE id(m) = $node_id
                    SET m.documentation = $doc,
                        m.documentation_s3_key = $s3_key
                """
                properties["s3_key"] = s3_key
                
            session.run(query, properties)
            
            logger.info(f"Updated Neo4j documentation for node {node_id}")
            
            return {
                "success": True
            }
    
    except Exception as e:
        logger.error(f"Error updating documentation in Neo4j: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }


def process_deleted_files(
    file_paths: List[str],
    driver: GraphDatabase.driver,
    s3_client: Any,
    bucket: str,
    s3_prefix: str,
    codebase_path: str
) -> Dict[str, int]:
    """
    Process deleted files to remove documentation.
    
    Args:
        file_paths: List of deleted file paths
        driver: Neo4j driver
        s3_client: Boto3 S3 client
        bucket: S3 bucket name
        s3_prefix: S3 prefix for documentation files
        codebase_path: Path to the codebase
        
    Returns:
        Dictionary with processing statistics
    """
    logger.info(f"Processing {len(file_paths)} deleted files")
    
    results = {"count": len(file_paths), "success": 0, "error": 0}
    
    for file_path in file_paths:
        try:
            # Remove from S3
            s3_result = remove_documentation_from_s3(
                file_path,
                s3_client,
                bucket,
                s3_prefix,
                codebase_path
            )
            
            # Even if S3 delete fails, continue with Neo4j update
            # (file might not have had documentation yet)
            
            # Update Neo4j if needed - this is optional since files are already
            # removed from the knowledge graph by the Lambda function
            try:
                with driver.session() as session:
                    # Check if the file still exists in Neo4j (unlikely but possible)
                    result = session.run("""
                        MATCH (m:MODULE {file_path: $file_path})
                        RETURN id(m) as node_id
                    """, {"file_path": file_path})
                    
                    record = result.single()
                    if record:
                        # Remove documentation if the node still exists
                        session.run("""
                            MATCH (m:MODULE {file_path: $file_path})
                            REMOVE m.documentation, m.documentation_s3_key
                        """, {"file_path": file_path})
                        logger.info(f"Removed documentation references from Neo4j for {file_path}")
            except Exception as e:
                logger.warning(f"Error updating Neo4j for deleted file {file_path}: {str(e)}")
            
            # Count as success if either S3 or Neo4j operation succeeded
            results["success"] += 1
            
        except Exception as e:
            results["error"] += 1
            logger.error(f"Error processing deleted file {file_path}: {str(e)}")
    
    return results


def remove_documentation_from_s3(
    file_path: str,
    s3_client: Any,
    bucket: str,
    s3_prefix: str,
    codebase_path: str
) -> Dict[str, Any]:
    """
    Remove documentation from S3.
    
    Args:
        file_path: Path to the file
        s3_client: Boto3 S3 client
        bucket: S3 bucket name
        s3_prefix: S3 prefix for documentation files
        codebase_path: Path to the codebase
        
    Returns:
        Dictionary with result information
    """
    try:
        # Compute the file's relative path and S3 key
        relative_file_path = os.path.relpath(file_path, codebase_path)
        file_without_ext, _ = os.path.splitext(relative_file_path)
        object_key = os.path.join(s3_prefix, file_without_ext + ".md")
        
        # Delete from S3
        s3_client.delete_object(
            Bucket=bucket,
            Key=object_key
        )
        
        logger.info(f"Deleted documentation from S3: {object_key}")
        
        return {
            "success": True,
            "object_key": object_key
        }
    
    except Exception as e:
        logger.error(f"Error deleting documentation from S3: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }


def trigger_high_documentation_lambda(
    repo_owner: str,
    repo_name: str,
    repo_description: str
) -> Dict[str, Any]:
    """
    Trigger Lambda function for high-level documentation.
    
    Args:
        repo_owner: Repository owner
        repo_name: Repository name
        repo_description: Repository description
        
    Returns:
        Dictionary with result information
    """
    # Trigger Lambda function after processing is complete
    try:
        lambda_client = boto3.client('lambda', region_name='us-east-1')
        response = lambda_client.invoke(
            FunctionName='arn:aws:lambda:us-east-1:211125574503:function:HighDocumentationWorkflow',
            InvocationType='Event',  # Asynchronous invocation
            Payload=json.dumps({
                'repo_name': REPO_NAME,
                'repo_owner': REPO_OWNER,
                'repo_description': os.getenv("REPO_DESCRIPTION")
            })
        )
        logger.info(f"Lambda function triggered successfully: {response}")
    except Exception as e:
        logger.error(f"Error triggering Lambda function: {e}", exc_info=True)


if __name__ == "__main__":
    # Execute the main function
    exit_code = main()
    exit(exit_code)