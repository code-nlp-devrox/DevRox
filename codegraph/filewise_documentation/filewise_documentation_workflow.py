import os
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
import json
import sys
from typing import List, Dict, Tuple, Any
from datetime import datetime
sys.path.append("/Users/arjungathwala/DevRox/DevRox")

from codegraph.codegraph.topological_order import FileRelevanceScorer
from codegraph.codegraph.utils.logger import logger
from codegraph.codegraph.storm_workflow import STORMWorkflow
from codegraph.codegraph.config import get_language_type
from neo4j import GraphDatabase
from codegraph.chatbot.vector_index import index_module_documentation, index_module_code
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

# Define file extension sets for different language categories
PYTHON_EXTENSIONS = {'.py', '.pyx', '.pyi', '.ipynb'}
JAVASCRIPT_EXTENSIONS = {'.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs'}

# Language-specific file limits
PYTHON_MIN_FILES = 5
PYTHON_MAX_FILES = 12  
JS_MIN_FILES = 7
JS_MAX_FILES = 15


def update_doc_status(status_table, cognito_user_id, update_dict):
    """
    Updates the documentation status in DynamoDB.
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


def is_relevant_file(file_path):
    """
    Check if a file is relevant for documentation processing.
    """
    _, ext = os.path.splitext(file_path.lower())
    
    # Skip markdown files and other non-code files
    if ext.startswith('.md') or ext in {'.markdown', '.txt', '.json', '.yaml', '.yml', '.csv', '.html', '.css', '.lock'}:
        return False
        
    # Skip files from common directories to avoid including dependencies
    parts = file_path.lower().split(os.sep)
    if any(part in {'node_modules', 'venv', '.git', '.github', '.vscode', 'dist', 'build'} for part in parts):
        return False
    
    # Include all code files
    return True


def get_relevant_files(driver, max_total_files=40):
    """
    Select files to document based on their relevance scores.
    
    Args:
        driver: Neo4j driver connection
        max_total_files: Maximum number of files to select
        
    Returns:
        List of (file_path, node_id) tuples for the most relevant files
    """
    try:
        logger.info(f"Selecting most relevant files for documentation, limit: {max_total_files}")
        
        # Get node IDs and files
        with driver.session() as session:
            node_id_query = """
            MATCH (m:MODULE)
            WHERE m.file_path IS NOT NULL
            RETURN m.file_path AS file_path, id(m) AS node_id
            """
            node_id_results = list(session.run(node_id_query))
            file_to_node_id = {r["file_path"]: r["node_id"] for r in node_id_results}
        
        # Get relevance scores using FileRelevanceScorer from topological_order.py
            file_scorer = FileRelevanceScorer(driver)
            relevance_scores = file_scorer.compute_file_scores()
            
        # Get the language type to adjust selection parameters
        language_type = get_language_type()
        
        # Get appropriate file extensions based on language type
        if language_type == 'javascript':
            valid_extensions = JAVASCRIPT_EXTENSIONS
            min_files = JS_MIN_FILES
            max_files = JS_MAX_FILES  # Add explicit max files for JavaScript
            logger.info(f"Using JavaScript extensions: {valid_extensions}, min={min_files}, max={max_files}")
        else:
            valid_extensions = PYTHON_EXTENSIONS
            min_files = PYTHON_MIN_FILES
            max_files = PYTHON_MAX_FILES  # Add explicit max files for Python
            logger.info(f"Using Python extensions: {valid_extensions}, min={min_files}, max={max_files}")
        
        # IMPORTANT: Enforce language-specific max limit regardless of passed parameter
        max_total_files = min(max_total_files, max_files)
        logger.info(f"Enforcing language-specific max limit: {max_total_files}")
        
        # Filter files by relevance and language extension
        scored_files = []
        for file_path in file_to_node_id.keys():
            if is_relevant_file(file_path):
                _, ext = os.path.splitext(file_path.lower())
                # Only include files with extensions matching the primary language
                if ext in valid_extensions:
                    scored_files.append((file_path, relevance_scores.get(file_path, 0)))
        
        # Sort by score (highest to lowest)
        scored_files.sort(key=lambda x: x[1], reverse=True)
        
        logger.info(f"Found {len(scored_files)} files with valid extensions for {language_type}")
        
        # Calculate how many files to select based on language type and max limit
        # Use smaller percentage for larger codebases to avoid exceeding limits
        if len(scored_files) > 150:
            percentage = 0.05  # 5% for larger codebases
        else:
            percentage = 0.1   # 10% for smaller codebases
        
        logger.info(f"Using {language_type}-specific parameters: selecting top {percentage*100}% of files "
                       f"(minimum {min_files} files, maximum {max_total_files} files)")
        
        # Calculate number of files to select with hard cap at max_total_files
        calculated_selection = max(min_files, int(len(scored_files) * percentage))
        top_n = min(max_total_files, calculated_selection)
        
        # Log the calculation steps for transparency
        logger.info(f"File selection calculation: min({max_total_files}, max({min_files}, {len(scored_files)}*{percentage}={calculated_selection})) = {top_n}")
        
        # Double-check we're not exceeding the language-specific limit
        if top_n > max_files:
            logger.warning(f"Calculated selection {top_n} exceeds {language_type} limit of {max_files}, capping at {max_files}")
            top_n = max_files
        
        top_files = [file_path for file_path, _ in scored_files[:top_n]]
        
        # Convert to (file_path, node_id) format
        selected_files = [(file_path, file_to_node_id[file_path]) for file_path in top_files 
                if file_path in file_to_node_id]
        
        logger.info(f"Selected {len(selected_files)} most relevant files for documentation (max limit: {max_total_files})")
        return selected_files
        
    except Exception as e:
        logger.error(f"Error selecting relevant files: {e}", exc_info=True)
        return []


def calculate_max_files_limit(driver, language_type=None):
    """
    Calculate the maximum number of files to document based on codebase size and language.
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
        min_limit = JS_MIN_FILES
        max_limit = JS_MAX_FILES
        logger.info(f"Using JavaScript/TypeScript limits: min={min_limit}, max={max_limit}")
    else:
        # Python limits
        min_limit = PYTHON_MIN_FILES
        max_limit = PYTHON_MAX_FILES
        logger.info(f"Using Python limits: min={min_limit}, max={max_limit}")
    
    # Calculate scaled limit based on codebase size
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
        scale_factor = min(1.0, (total_modules - 500) / 1500)
        file_limit = max_limit - (max_limit - min_limit) / 4 + scale_factor * (max_limit - min_limit) / 4
        logger.info(f"Large codebase ({total_modules} files): scaling towards maximum")
    
    # Round to nearest integer and enforce limits
    file_limit = int(round(file_limit))
    
    # IMPORTANT: Strictly enforce the language-specific max limit
    file_limit = max(min_limit, min(max_limit, file_limit))
    
    logger.info(f"Calculated file limit: {file_limit} files (based on {total_modules} total files and {language_type} language)")
    return file_limit


def detect_file_language(file_path, driver):
    """
    Determine the language category of a file based on its extension and Neo4j metadata.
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
    
    # Fall back to global language type
    language_type = get_language_type()
    logger.info(f"Using global language type for {file_path}: {language_type}")
    return language_type


def process_file(file_path, node_id, driver, s3_client, bucket, s3_prefix, codebase_path, provider):
    """
    Generates docs for a single file using STORM workflow, then saves them in Neo4j and uploads to S3.
    """
    logger.info(f"Starting documentation generation for {file_path}")
    
    # Skip specific files or directories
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
        
        # Extract both types of reports
        if isinstance(reports, dict):
            comprehensive_report_raw = reports.get("comprehensive_report", "")
            human_report_raw = reports.get("human_report", reports.get("concise_report", ""))
        elif hasattr(reports, 'values') and isinstance(reports.values, dict):
            comprehensive_report_raw = reports.values.get("comprehensive_report", "")
            human_report_raw = reports.values.get("human_report", reports.values.get("concise_report", ""))
        else:
            comprehensive_report_raw = reports
            human_report_raw = ""

        # Extract content and convert to bytes for S3 upload
        def get_content_bytes(obj):
            if obj is None:
                return b""
            if isinstance(obj, bytes):
                return obj
            if hasattr(obj, 'content'):
                return str(obj.content).encode('utf-8')
            if isinstance(obj, dict) and 'content' in obj:
                return str(obj['content']).encode('utf-8')
            return str(obj).encode('utf-8')

        coding_tool_doc = str(comprehensive_report_raw) if comprehensive_report_raw is not None else ""
        human_doc = str(human_report_raw) if human_report_raw is not None else ""

        logger.info(f"Storm workflow finished for {file_path}")
        logger.debug(f"Generated human doc length: {len(human_doc) if human_doc else 0}")
        logger.debug(f"Generated coding tool doc length: {len(coding_tool_doc) if coding_tool_doc else 0}")

        # Save human-oriented documentation (NO header) -> .human/rules/module/
        if human_doc:
            human_doc_key = f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/module/{file_path}.md"
            
            try:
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
            
        # Save Cursor (.mdc) documentation (WITH header) -> .cursor/rules/module/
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

        # Save documentation to Neo4j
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
        raise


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
    
    # Setup DynamoDB for status tracking
    status_table = None
    if cognito_user_id:
        try:
            dynamodb = boto3.resource('dynamodb')
            status_table = dynamodb.Table("docsWorkflowStatus")
            
            # Update status to PROCESSING for filewise stage
            update_doc_status(status_table, cognito_user_id, {
                'docGenJobStatus': 'PROCESSING',
                'filewiseStatus': 'PROCESSING',
                'overallDocsStatus': 'PENDING',
                'topicAndSubtopicStatus': 'PENDING',
                'zipSaved': 'PENDING'
            })
            logger.info("Updated all documentation workflow statuses - filewise documentation starting")
        except Exception as e:
            logger.error(f"Error setting up DynamoDB for status tracking: {e}", exc_info=True)
            status_table = None
    
    # Get LLM provider from environment variables
    provider = os.getenv("PROVIDER", "openai")
    # Validate provider
    allowed_providers = {"openai", "anthropic", "azure"}
    if provider.lower() not in allowed_providers:
        logger.warning(f"Unsupported provider '{provider}'. Falling back to 'openai'.")
        provider = "openai"
    logger.info(f"Using LLM provider: {provider}")
    
    # Initialize S3 client
    s3_client = boto3.client('s3')
    driver = get_neo4j_driver(neo4j_uri, neo4j_user, neo4j_pass)
    if driver is None:
        logger.error("Unable to establish Neo4j connection – aborting filewise documentation workflow")
        return

    # Generate vector index for code
    try:
        logger.info("Starting vector index generation for code...")
        index_module_code(clear_if_exists=True)
        logger.info("Vector index for code generated successfully")
    except Exception as index_error:
        logger.error(f"Error generating vector index: {str(index_error)}", exc_info=True)
        # Continue anyway since the knowledge graph was created

    logger.info("Beginning documentation generation in order of file relevance...")

    # Calculate maximum number of files to document
    language_type = get_language_type()
    max_total_files = calculate_max_files_limit(driver, language_type)
    logger.info(f"Setting maximum number of files to document to {max_total_files}")

    # Get files based on relevance score with language-specific limit enforcement
    files_to_process = get_relevant_files(driver, max_total_files=max_total_files)
    logger.info(f"Selected {len(files_to_process)} most relevant files for documentation")
    
    # Final verification to ensure we don't exceed language-specific limits
    if language_type == 'javascript' and len(files_to_process) > JS_MAX_FILES:
        logger.warning(f"Final verification: trimming selection from {len(files_to_process)} to JS_MAX_FILES={JS_MAX_FILES}")
        files_to_process = files_to_process[:JS_MAX_FILES]
    elif language_type == 'python' and len(files_to_process) > PYTHON_MAX_FILES:
        logger.warning(f"Final verification: trimming selection from {len(files_to_process)} to PYTHON_MAX_FILES={PYTHON_MAX_FILES}")
        files_to_process = files_to_process[:PYTHON_MAX_FILES]

    # Count the total number of files to be processed and update status if available
    total_files_to_process = len(files_to_process)
    if status_table and cognito_user_id:
        update_doc_status(status_table, cognito_user_id, {
            'docGenJobStatus': 'PROCESSING',
            'filewiseStatus': 'PROCESSING',
            'overallDocsStatus': 'PENDING',
            'topicAndSubtopicStatus': 'PENDING',
            'zipSaved': 'PENDING',
            'targetFilewiseDocGenFileCount': total_files_to_process
        })
        logger.info(f"Updated all documentation workflow statuses with target file count: {total_files_to_process}")

    # If in dry run mode, take just the first 4 files
    if dry_run:
        files_to_process = files_to_process[:4]
        logger.info(f"DRY_RUN: Selected {len(files_to_process)} files for processing")

    # Track processed files
    processed_files = set()
    processed_count = 0

    # Process files concurrently
    logger.info(f"Processing {len(files_to_process)} files...")
    futures = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        for file_path, node_id in files_to_process:
            if file_path in processed_files:
                logger.warning(f"File {file_path} was already processed!")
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
                            'docGenJobStatus': 'PROCESSING',
                            'filewiseStatus': 'PROCESSING',
                            'overallDocsStatus': 'PENDING',
                            'topicAndSubtopicStatus': 'PENDING',
                            'zipSaved': 'PENDING',
                            'generatedFilewiseFileCount': processed_count
                        })
                        logger.info(f"Updated all documentation workflow statuses with processed file count: {processed_count}")
                except Exception as e:
                    logger.error(f"Error in parallel processing: {e}", exc_info=True)

    # Final update for processed file count
    if status_table and cognito_user_id:
        update_doc_status(status_table, cognito_user_id, {
            'docGenJobStatus': 'PROCESSING',
            'filewiseStatus': 'PROCESSING',
            'overallDocsStatus': 'PENDING',
            'topicAndSubtopicStatus': 'PENDING',
            'zipSaved': 'PENDING',
            'generatedFilewiseFileCount': processed_count
        })
        logger.info(f"Final update of all documentation workflow statuses with processed file count: {processed_count}")

    # Log completion with dry run status if applicable
    if dry_run:
        logger.info(f"DRY_RUN completed. Total files processed: {len(processed_files)}")
    else:
        logger.info(f"Documentation generation complete. Total files processed: {len(processed_files)}")
    
    # Index the documentation
    try:
        index_module_documentation()
        logger.info("Indexing Filewise Documentation completed")
    except Exception as e:
        logger.error(f"Error indexing module documentation: {e}", exc_info=True)
    
    # Trigger Fargate Task for high-level documentation
    try:
        # Check if we should skip Fargate task
        skip_fargate = os.getenv("SKIP_FARGATE_TASK", "false").lower() in ["true", "1", "yes"]
        
        if skip_fargate:
            logger.info("Skipping Fargate task as SKIP_FARGATE_TASK is set")
        else:
            # Check if filewise documentation completed successfully
            filewise_successful = False
            
            # Determine success status based on completion percentage
            if len(processed_files) >= total_files_to_process * 0.7:  # At least 70% completed
                logger.info(f"Filewise documentation completed at {len(processed_files)}/{total_files_to_process} files (70+% completion)")
                filewise_successful = True
            else:
                logger.warning(f"Filewise documentation failed to process at least 70% of files: {len(processed_files)}/{total_files_to_process}")
                filewise_successful = False
                
                # Update status to PARTIAL or FAILED based on completion percentage
                if status_table and cognito_user_id:
                    filewise_status = 'PARTIAL' if len(processed_files) > 0 else 'FAILED'
                    update_doc_status(status_table, cognito_user_id, {
                        'docGenJobStatus': 'PROCESSING',
                        'filewiseStatus': filewise_status,
                        'overallDocsStatus': 'PENDING',
                        'topicAndSubtopicStatus': 'PENDING',
                        'zipSaved': 'PENDING',
                        'error': f"Filewise documentation only processed {len(processed_files)}/{total_files_to_process} files"
                    })
                    logger.info(f"Updated status to {filewise_status} for COGNITO_USER_ID={cognito_user_id}")
            
            # Only trigger the next task if filewise documentation was successful
            if filewise_successful:
                logger.info("Attempting to trigger Fargate task for high-level documentation")
                
                # Create ECS client
                ecs_client = boto3.client('ecs')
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
                    taskDefinition='overall_workflow:7',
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
                logger.info("Fargate task triggered successfully for high-level documentation generation")
            else:
                logger.warning("Not triggering high-level documentation due to insufficient filewise documentation")
    except Exception as task_error:
        logger.error("Error triggering Fargate task for high-level documentation: %s", task_error, exc_info=True)
        logger.warning("Continuing without high-level documentation generation")
        
        # Update status to FAILED if the Fargate task didn't trigger
        if status_table and cognito_user_id:
            update_doc_status(status_table, cognito_user_id, {
                'docGenJobStatus': 'FAILED',
                'filewiseStatus': filewise_status if 'filewise_status' in locals() else 'COMPLETED',
                'overallDocsStatus': 'FAILED',
                'topicAndSubtopicStatus': 'FAILED',
                'zipSaved': 'FAILED',
                'error': f"Error triggering high-level documentation: {str(task_error)}"
            })
            logger.info("Updated all documentation workflow statuses - high-level documentation triggering failed")

    driver.close()


if __name__ == "__main__":
    main()
