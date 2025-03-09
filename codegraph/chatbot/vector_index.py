import os
import time
import logging
from typing import List, Dict
from pinecone import Pinecone, ServerlessSpec
from neo4j import GraphDatabase
import json
from dotenv import load_dotenv

# Load environment variables early on
load_dotenv()

# Import OpenAI's new client interface and initialize it
from openai import OpenAI
client = OpenAI()

# Set up logging with timestamp and log level
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def get_embeddings_openai(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """
    Get embeddings for a list of texts using OpenAI's embeddings API.
    Uses the new OpenAI client interface.
    """
    response = client.embeddings.create(input=texts, model=model)
    embeddings = [item.embedding for item in response.data]
    return embeddings


def create_pinecone_index():
    """Initialize and create Pinecone index if it doesn't exist."""
    logger.info("Initializing Pinecone connection...")

    # Load environment variables
    api_key = os.environ.get("PINECONE_API_KEY")
    cloud = os.environ.get("PINECONE_CLOUD", "aws")
    region = os.environ.get("PINECONE_REGION", "us-east-1")

    # Create Pinecone instance using the new API
    pc = Pinecone(api_key=api_key)

    INDEX_NAME = os.environ.get("PINECONE_INDEX", "codegraph")
    DIMENSION = 1536  # Dimension for text-embedding-3-small

    if INDEX_NAME not in pc.list_indexes().names():
        logger.info(f"Creating new Pinecone index: {INDEX_NAME}")
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region)
        )
        logger.info("Waiting for index to be ready...")
        time.sleep(10)  # Wait for index initialization
    else:
        logger.info(f"Using existing Pinecone index: {INDEX_NAME}")

    return pc.Index(INDEX_NAME)


def fetch_modules_from_neo4j() -> List[Dict]:
    """Fetch all modules from Neo4j."""
    logger.info("Connecting to Neo4j database...")
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    )

    modules = []
    try:
        with driver.session() as session:
            logger.info("Fetching modules from Neo4j...")
            query = """
            MATCH (m:MODULE)
            RETURN m.file_path AS file_path,
                   m.code AS code,
                   m.documentation AS documentation
            """
            results = session.run(query)
            for record in results:
                modules.append({
                    "file_path": record["file_path"],
                    "code": record["code"] or "",
                    "documentation": record["documentation"] or ""
                })
            logger.info(f"Successfully fetched {len(modules)} modules")
    except Exception as e:
        logger.error(f"Error fetching from Neo4j: {e}")
        raise
    finally:
        driver.close()
        logger.info("Closed Neo4j connection")
    
    return modules


def main():
    start_time = time.time()
    logger.info("Starting vector index generation...")
    try:
        logger.info("Loaded environment variables")

        # Get Pinecone index and fetch modules
        index = create_pinecone_index()
        modules = fetch_modules_from_neo4j()

        BATCH_SIZE = 100
        total_batches = (len(modules) + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_num, i in enumerate(range(0, len(modules), BATCH_SIZE), 1):
            batch = modules[i:i + BATCH_SIZE]
            logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} modules)")

            logger.info("Preparing texts for embedding...")
            texts = [
                f"File: {m['file_path']}\n\nCode:\n{m['code']}\n\nDocumentation:\n{m['documentation']}"
                for m in batch
            ]

            logger.info("Generating embeddings using OpenAI sentence encoder...")
            embeddings = get_embeddings_openai(texts)

            vectors = [
                (
                    m["file_path"],
                    embedding,
                    {
                        "file_path": m["file_path"],
                        "document": f"Code:\n{m['code']}\n\nDocumentation:\n{m['documentation']}",
                        "has_code": bool(m["code"]),
                        "has_documentation": bool(m["documentation"]),
                    }
                )
                for m, embedding in zip(batch, embeddings)
            ]

            logger.info(f"Upserting batch {batch_num} to Pinecone...")
            index.upsert(vectors=vectors)
            logger.info(f"Completed batch {batch_num}/{total_batches}")

        elapsed_time = time.time() - start_time
        logger.info(f"Vector indexing complete! Total time: {elapsed_time:.2f} seconds")
        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Vector indexing complete",
                "elapsed_time": elapsed_time
            })
        }
    except Exception as e:
        logger.error(f"Error during vector index generation: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }

if __name__ == "__main__":
    main()
