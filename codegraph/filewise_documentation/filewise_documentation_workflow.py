import os
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
import json
import sys
#sys.path.append("/Users/arjungathwala/DevRox/DevRox")

from codegraph.codegraph.topological_order import get_filtered_topological_order
from codegraph.codegraph.utils.logger import logger
from codegraph.codegraph.storm_workflow import STORMWorkflow
from neo4j import GraphDatabase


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

    # Neo4j connection
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_pass = os.getenv("NEO4J_PASSWORD")

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass), max_connection_lifetime=200)

    # S3 config
    COGNITO_USER_ID = os.getenv("COGNITO_USER_ID")
    s3_bucket = os.getenv("S3_BUCKET_NAME")
    REPO_NAME = os.getenv(f"REPO_NAME")
    REPO_OWNER = os.getenv(f"REPO_OWNER")
    s3_prefix = f"{COGNITO_USER_ID}/{REPO_NAME}/{REPO_OWNER}/"

    s3_client = boto3.client("s3", region_name="us-east-1")

    logger.info("Beginning parallel documentation generation with topological ordering...")

    # Get all layers first to verify the structure
    all_layers = list(get_filtered_topological_order(driver))
    logger.info(f"Total number of layers to process: {len(all_layers)}")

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
                        codebase_path  # Pass the codebase root so we can compute relative paths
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

    # Trigger Lambda function after processing is complete
    try:
        lambda_client = boto3.client('lambda', region_name='us-east-1')
        response = lambda_client.invoke(
            FunctionName='arn:aws:lambda:us-east-1:211125574503:function:HighDocumentationWorkflow',
            InvocationType='Event',  # Asynchronous invocation
            Payload=json.dumps({
                'cognito_user_id': COGNITO_USER_ID,
                'repo_name': REPO_NAME,
                'repo_owner': REPO_OWNER
            })
        )
        logger.info(f"Lambda function triggered successfully: {response}")
    except Exception as e:
        logger.error(f"Error triggering Lambda function: {e}", exc_info=True)

    driver.close()


def process_file(file_path, node_id, driver, s3_client, bucket, s3_prefix, codebase_path):
    """
    Generates docs for a single file (in a worker thread), then saves them
    in Neo4j and uploads to S3.
    """
    logger.info(f"Starting documentation generation for {file_path}")

    # Create an LLM prompt or topic context
    topic = (
        "This is a codebase that generates a knowledge graph and uses info in this Knowledge Graph "
        "to generate documentation for the files in the codebase using Multi-Agent System. It also has a chatbot connected to the Knowledge Graph to answer custom questions about the codebase. We are now "
        "documenting the file of file path: " + file_path
    )

    try:
        # Run STORM workflow
        workflow = STORMWorkflow(topic, file_path)
        outline = workflow.run()

        logger.info(f"Storm workflow finished for {file_path}")
        logger.debug(f"Generated outline length: {len(outline) if outline else 0}")

        # Save doc to S3
        if outline:
            # Compute the file's relative path with respect to the codebase root.
            # Then change the file extension to .md to preserve the folder structure.
            relative_file_path = os.path.relpath(file_path, codebase_path)
            file_without_ext, _ = os.path.splitext(relative_file_path)
            object_key = os.path.join(s3_prefix, file_without_ext + ".md")

            try:
                s3_client.put_object(
                    Bucket=bucket,
                    Key=object_key,
                    Body=outline.encode("utf-8")
                )
                logger.info(f"Uploaded documentation to S3: {object_key}")
            except Exception as e:
                logger.error(f"Error uploading to S3: {e}", exc_info=True)
        else:
            logger.warning(f"No outline generated for {file_path}")

        # Save doc back to Neo4j
        with driver.session() as session:
            session.run("""
                MATCH (m:MODULE) 
                WHERE id(m) = $node_id
                SET m.documentation = $doc
            """, {
                "node_id": node_id,
                "doc": outline
            })
            logger.info(f"Updated Neo4j documentation for {file_path}")

        return {"file_path": file_path, "outline": outline}

    except Exception as e:
        logger.error(f"Error processing file {file_path}: {e}", exc_info=True)
        raise  # Re-raise to be caught by the main thread

if __name__ == "__main__":
    main()
