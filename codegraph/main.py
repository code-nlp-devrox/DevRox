import os
import sys
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
from codegraph.topological_order import layered_topological_order
from codegraph.utils.logger import logger
from codegraph.storm_workflow import STORMWorkflow
from neo4j import GraphDatabase
from IPython.display import Markdown

def main():

    # Initialize env variables
    load_dotenv()

    default_repo_path = os.path.dirname(os.path.abspath(__file__))

    if len(sys.argv) > 1:
        codebase_path = sys.argv[1]
        logger.info(f"Using user-provided codebase path: {codebase_path}")
    else:
        codebase_path = default_repo_path
        logger.info(f"No codebase path argument provided; using default: {codebase_path}")

    # Neo4j connection
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_pass = os.getenv("NEO4J_PASSWORD", "password")

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass), max_connection_lifetime=200)

    # S3 config
    s3_bucket = os.getenv("S3_BUCKET_NAME", "devrox.ai")
    s3_prefix = os.getenv("S3_PREFIX", "root/")

    s3_client = boto3.client("s3", region_name="us-east-1")

    logger.info("Beginning parallel documentation generation with topological ordering...")

    # For each layer of modules
    for layer in layered_topological_order(driver):
        # layer is a list of (file_path, node_id)
        if not layer:
            continue

        logger.info(f"Processing a layer {layer} in parallel...")

        # We process them concurrently with a ThreadPoolExecutor
        futures = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            for file_path, node_id in layer:
                futures.append(
                    executor.submit(
                        process_file,
                        file_path,
                        node_id,
                        driver,
                        s3_client,
                        s3_bucket,
                        s3_prefix
                    )
                )

            print(futures)

            # Wait for all futures to complete
            for future in as_completed(futures):
                try:
                    result = future.result()
                    logger.info(f"Completed file: {result['file_path']}")
                except Exception as e:
                    logger.error(f"Error in parallel processing: {e}")

    driver.close()
    logger.info("Documentation generation complete.")

def process_file(file_path, node_id, driver, s3_client, bucket, s3_prefix):
    """
    Generates docs for a single file (in a worker thread), then saves them
    in Neo4j and uploads to S3.
    """
    content = read_file_content(file_path)
    if not content:
        return {"file_path": file_path, "outline": None}

    # Create an LLM prompt or topic context
    topic = (
        "This is a codebase that generates a knowledge graph and uses info in this Knowledge Graph to generate documentation for the files in the codebase using Multi-Agent System. We are now documenting the file of file path: "
        + file_path
    )

    # Run STORM workflow
    workflow = STORMWorkflow(topic, file_path, content)
    outline = workflow.run()

    print(f"Storm workflow finished for {file_path} with outline: {outline}")

    # Save doc to S3
    if outline:
        object_key = os.path.join(s3_prefix, os.path.basename(file_path) + ".md")
        try:
            s3_client.put_object(
                Bucket=bucket,
                Key=object_key,
                Body=outline.encode("utf-8")  # outline is a normal Python string
            )
            print("File uploaded successfully.")
        except Exception as e:
            print(f"Error uploading file: {e}")
    else:
        print("Unable to save to S3: No Outline Generated")

    # Save doc back to Neo4j as a property or separate node
    with driver.session() as session:
        session.run("""
            MATCH (m:MODULE) 
            WHERE node_id(m) = node_id
            SET m.documentation = $doc
        """, {
            "node_id": node_id,
            "doc": outline
        })

    return {"file_path": file_path, "outline": outline}

def read_file_content(file_path):
    """Reads the content of a file."""
    try:
        with open(file_path, 'r', encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        return None
    except Exception as e:
        logger.error(f"Error reading file {file_path}: {e}")
        return None

if __name__ == "__main__":
    main()
