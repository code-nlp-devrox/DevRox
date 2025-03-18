import os
import time
import logging
from typing import List, Dict
import json

from dotenv import load_dotenv
from neo4j import GraphDatabase
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI

# Load environment variables early on
load_dotenv()

# Initialize OpenAI client (new interface)
client = OpenAI()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def get_embeddings_openai(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """
    Get embeddings for a list of texts using OpenAI's new embeddings API.
    """
    response = client.embeddings.create(input=texts, model=model)
    embeddings = [item.embedding for item in response.data]
    return embeddings


def create_or_get_pinecone_index(index_name: str, dimension: int = 1536,
                                 clear_if_exists: bool = False) -> "pinecone.Index":
    """
    Initialize a Pinecone index with the given name and dimension.
    If clear_if_exists=True and the index already exists, delete it first.
    Otherwise, just use/create the index as is.
    """
    logger.info(f"Initializing Pinecone connection for index '{index_name}'...")

    api_key = os.environ.get("PINECONE_API_KEY")
    cloud = os.environ.get("PINECONE_CLOUD", "aws")
    region = os.environ.get("PINECONE_REGION", "us-east-1")

    pc = Pinecone(api_key=api_key)
    existing_indexes = pc.list_indexes().names()

    # If the index exists and we want to clear it:
    if index_name in existing_indexes and clear_if_exists:
        logger.info(f"Deleting existing Pinecone index '{index_name}' to start fresh for code indexing.")
        pc.delete_index(index_name)
        time.sleep(5)  # small pause to allow deletion to complete

    # Now ensure the index is created
    if index_name not in pc.list_indexes().names():
        logger.info(f"Creating new Pinecone index: {index_name}")
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region)
        )
        logger.info("Waiting for index to be ready...")
        time.sleep(10)  # Wait for index initialization
    else:
        logger.info(f"Using existing Pinecone index: {index_name}")

    return pc.Index(index_name)


def fetch_modules_from_neo4j() -> List[Dict]:
    """
    Fetch all modules from Neo4j and return as a list of dicts:
    {
      "file_path": str,
      "code": str,
      "documentation": str
    }
    """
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
            logger.info(f"Successfully fetched {len(modules)} modules.")
    except Exception as e:
        logger.error(f"Error fetching modules from Neo4j: {e}")
        raise
    finally:
        driver.close()
        logger.info("Closed Neo4j connection.")

    return modules


def index_module_code(index_name: str = "codegraph-code") -> None:
    """
    Create vector embeddings for code in each MODULE node and
    upsert them into Pinecone. Skips modules with empty code.

    This function also clears (deletes) the entire index before indexing.
    """
    start_time = time.time()
    logger.info("Starting code-only vector index generation...")

    try:
        # Clear the index before code indexing (clear_if_exists=True)
        index = create_or_get_pinecone_index(index_name=index_name, clear_if_exists=True)

        # Fetch modules from Neo4j
        modules = fetch_modules_from_neo4j()

        # Filter out modules that have no code
        modules_with_code = [m for m in modules if m["code"].strip()]
        logger.info(f"Found {len(modules_with_code)} modules that have code.")

        BATCH_SIZE = 100
        total_batches = (len(modules_with_code) + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_num, i in enumerate(range(0, len(modules_with_code), BATCH_SIZE), start=1):
            batch = modules_with_code[i: i + BATCH_SIZE]
            logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} items) for code embeddings...")

            # Prepare code texts
            texts = [
                f"File: {m['file_path']}\n\nCode:\n{m['code']}"
                for m in batch
            ]

            embeddings = get_embeddings_openai(texts)

            # Create vectors for upsert
            vectors = []
            for m, embedding in zip(batch, embeddings):
                vectors.append((
                    f"{m['file_path']}::code",  # Unique ID for code
                    embedding,
                    {
                        "type": "code",
                        "file_path": m["file_path"],
                        # Store actual code in 'document' so chatbot can retrieve
                        "document": m["code"],
                        "has_code": True,
                        "has_documentation": bool(m["documentation"].strip())
                    }
                ))

            logger.info(f"Upserting batch {batch_num}/{total_batches} to Pinecone (code index)...")
            index.upsert(vectors=vectors)
            logger.info(f"Completed batch {batch_num}/{total_batches} for code.")

        elapsed_time = time.time() - start_time
        logger.info(f"Code vector indexing complete! Total time: {elapsed_time:.2f} seconds")

    except Exception as e:
        logger.error(f"Error during code vector indexing: {e}")
        raise


def index_module_documentation(index_name: str = "codegraph-code") -> None:
    """
    Create vector embeddings for documentation in each MODULE node and
    upsert them into Pinecone. Skips modules with empty documentation.

    This function does NOT clear the index so that code vectors remain.
    """
    start_time = time.time()
    logger.info("Starting documentation-only vector index generation...")

    try:
        # Use the same index but do NOT clear it before indexing docs
        index = create_or_get_pinecone_index(index_name=index_name, clear_if_exists=False)

        # Fetch modules from Neo4j
        modules = fetch_modules_from_neo4j()

        # Filter out modules that have no documentation
        modules_with_docs = [m for m in modules if m["documentation"].strip()]
        logger.info(f"Found {len(modules_with_docs)} modules that have documentation.")

        BATCH_SIZE = 100
        total_batches = (len(modules_with_docs) + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_num, i in enumerate(range(0, len(modules_with_docs), BATCH_SIZE), start=1):
            batch = modules_with_docs[i: i + BATCH_SIZE]
            logger.info(
                f"Processing batch {batch_num}/{total_batches} ({len(batch)} items) for documentation embeddings..."
            )

            # Prepare documentation texts
            texts = [
                f"File: {m['file_path']}\n\nDocumentation:\n{m['documentation']}"
                for m in batch
            ]

            embeddings = get_embeddings_openai(texts)

            # Create vectors for upsert
            vectors = []
            for m, embedding in zip(batch, embeddings):
                vectors.append((
                    f"{m['file_path']}::docs",  # Unique ID for docs
                    embedding,
                    {
                        "type": "documentation",
                        "file_path": m["file_path"],
                        # Store actual docs in 'document' so chatbot can retrieve
                        "document": m["documentation"],
                        "has_code": bool(m["code"].strip()),
                        "has_documentation": True
                    }
                ))

            logger.info(f"Upserting batch {batch_num}/{total_batches} to Pinecone (docs index)...")
            index.upsert(vectors=vectors)
            logger.info(f"Completed batch {batch_num}/{total_batches} for documentation.")

        elapsed_time = time.time() - start_time
        logger.info(f"Documentation vector indexing complete! Total time: {elapsed_time:.2f} seconds")

    except Exception as e:
        logger.error(f"Error during documentation vector indexing: {e}")
        raise


if __name__ == "__main__":
    # First, index code (this clears the index and indexes all code)
    index_module_code(index_name="codegraph-code")

    # Then, index documentation (reuses the same index without clearing)
    index_module_documentation(index_name="codegraph-code")
