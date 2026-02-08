# Required dependencies:
# pip install openai numpy pinecone-client tiktoken neo4j

import os
import time
import logging
from typing import List, Dict
import json
import sys
from dotenv import load_dotenv
from neo4j import GraphDatabase
from pinecone import Pinecone, ServerlessSpec
import numpy as np
import tiktoken
from openai import OpenAI
sys.path.append("/Users/arjungathwala/DevRox/DevRox")
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

# Load environment variables early on
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
OPENAI_CLIENT = None

def get_openai_client():
    """
    Lazy-load the OpenAI client to avoid unnecessary initialization
    """
    global OPENAI_CLIENT
    if OPENAI_CLIENT is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
        OPENAI_CLIENT = OpenAI(api_key=api_key)
    return OPENAI_CLIENT


def get_embeddings(texts: List[str], is_query: bool = False) -> List[List[float]]:
    """
    Get embeddings for a list of texts using OpenAI's text-embedding-3-small model.
    Automatically handles chunking for texts that exceed the token limit.
    
    Args:
        texts: List of text strings to embed
        is_query: Whether the texts are queries (not used with OpenAI embeddings,
                 but kept for API compatibility)
        
    Returns:
        List of embedding vectors (each as a list of floats, with 1536 dimensions for text-embedding-3-small)
    """
    # Initialize the tokenizer for counting tokens
    try:
        encoding = tiktoken.encoding_for_model("text-embedding-3-small")
    except Exception:
        logger.warning("Could not load text-embedding-3-small tokenizer, falling back to cl100k_base")
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            logger.warning("Could not load cl100k_base tokenizer, falling back to character count estimation")
            encoding = None
    
    # OpenAI embedding models have a token limit of 8191 tokens
    MAX_TOKENS = 8000  # Leaving some buffer
    
    client = get_openai_client()
    model_name = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    
    # Process each text
    all_embeddings = []
    processed_chunks = []
    
    for text in texts:
        # Replace newlines with spaces as per OpenAI's recommendation
        text = text.replace("\n", " ")
        
        # Count tokens
        if encoding:
            token_count = len(encoding.encode(text))
        else:
            # Fallback to character-based estimation (rough approximation: 4 chars ≈ 1 token)
            token_count = len(text) // 4
        
        if token_count <= MAX_TOKENS:
            # Text is within token limit, process normally
            processed_chunks.append(text)
        else:
            # Text exceeds token limit, need to chunk
            logger.info(f"Text exceeds token limit ({token_count} tokens). Chunking and averaging embeddings.")
            
            # Strategy: Split into roughly equal chunks that fit within the token limit
            num_chunks = (token_count // MAX_TOKENS) + 1
            
            if encoding:
                # Token-based chunking (more accurate)
                tokens = encoding.encode(text)
                chunks = []
                
                for i in range(num_chunks):
                    # Calculate chunk boundaries with slight overlap
                    start_token = max(0, i * MAX_TOKENS - 100)
                    end_token = min(len(tokens), (i + 1) * MAX_TOKENS + 100)
                    
                    # Convert token indices back to text
                    chunk = encoding.decode(tokens[start_token:end_token])
                    # Replace newlines with spaces as per OpenAI's recommendation
                    chunk = chunk.replace("\n", " ")
                    chunks.append(chunk)
            else:
                # Character-based chunking (fallback)
                chunk_size = len(text) // num_chunks
                chunks = []
                
                for i in range(num_chunks):
                    start = max(0, i * chunk_size - 100)  # 100 char overlap
                    end = min(len(text), (i + 1) * chunk_size + 100)
                    # Replace newlines with spaces as per OpenAI's recommendation
                    chunk = text[start:end].replace("\n", " ")
                    chunks.append(chunk)
            
            # Get embeddings for each chunk in batches to reduce API calls
            chunk_embeddings = []
            for i in range(0, len(chunks), 20):  # Process 20 chunks at a time
                batch = chunks[i:i+20]
                try:
                    response = client.embeddings.create(
                        input=batch,
                        model=model_name
                    )
                    batch_embeddings = [item.embedding for item in response.data]
                    chunk_embeddings.extend(batch_embeddings)
                except Exception as e:
                    logger.error(f"Error getting embeddings from OpenAI: {e}")
                    raise
            
            # Average the embeddings
            if len(chunk_embeddings) > 0:
                avg_embedding = np.mean(chunk_embeddings, axis=0).tolist()
                all_embeddings.append(avg_embedding)
            else:
                raise ValueError("Failed to generate embeddings for chunked text")
    
    # Process all regular texts in batches to reduce API calls
    if processed_chunks:
        for i in range(0, len(processed_chunks), 20):  # Process 20 texts at a time
            batch = processed_chunks[i:i+20]
            try:
                response = client.embeddings.create(
                    input=batch,
                    model=model_name
                )
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
            except Exception as e:
                logger.error(f"Error getting embeddings from OpenAI: {e}")
                raise
    
    return all_embeddings


def create_or_get_pinecone_index(index_name: str, dimension: int = 1536,
                                 clear_if_exists: bool = False) -> "pinecone.Index":
    """
    Initialize a Pinecone index with the given name and dimension.
    If clear_if_exists=True and the index already exists, delete it first.
    Otherwise, just use/create the index as is.
    
    Uses a dimension of 1536 by default, which matches the OpenAI text-embedding-3-small model.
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


def truncate_text_for_embedding(text: str, max_tokens: int = 7500) -> str:
    """
    Truncates a long text to fit within the embedding model's token limit.
    Preserves the beginning and end of the text which typically contain important information.
    
    Args:
        text: The text to truncate
        max_tokens: Maximum number of tokens to allow
        
    Returns:
        Truncated text that fits within token limits
    """
    # Initialize the tokenizer
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception as e:
        logger.warning(f"Error loading tokenizer: {e}. Falling back to character-based estimation.")
        # If tiktoken fails, use a simpler approximation (assuming ~4 chars per token)
        if len(text) <= max_tokens * 4:
            return text
        
        # Keep first 60% and last 40% of the allowed text
        chars_to_keep = max_tokens * 4
        first_part = int(chars_to_keep * 0.6)
        last_part = chars_to_keep - first_part
        
        truncated = text[:first_part] + "\n...[content truncated due to length]...\n" + text[-last_part:]
        return truncated
    
    # Use the tokenizer to get precise token counts
    tokens = encoding.encode(text)
    
    # If already within limits, return unchanged
    if len(tokens) <= max_tokens:
        return text
    
    # Calculate how many tokens to keep from beginning and end
    # We keep more from the beginning than the end (60/40 split)
    beginning_tokens = int(max_tokens * 0.6)
    ending_tokens = max_tokens - beginning_tokens - 10  # 10 tokens for the separator
    
    # Get the respective parts
    beginning = encoding.decode(tokens[:beginning_tokens])
    ending = encoding.decode(tokens[-ending_tokens:])
    
    # Combine with a separator
    truncated = beginning + "\n...[content truncated due to length]...\n" + ending
    
    return truncated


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
    driver = get_neo4j_driver(
        os.environ.get("NEO4J_URI"),
        os.environ.get("NEO4J_USER"),
        os.environ.get("NEO4J_PASSWORD")
    )

    # Abort early if we could not connect
    if driver is None:
        raise RuntimeError("Unable to establish Neo4j connection – check credentials in .env and network reachability.")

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
                code = record["code"] or ""
                documentation = record["documentation"] or ""
                
                # Truncate very large code files preemptively
                if len(code) > 30000:  # Approximately 7500 tokens
                    logger.info(f"Truncating large code file: {record['file_path']} ({len(code)} chars)")
                    code = truncate_text_for_embedding(code)
                
                # Truncate very large documentation
                if len(documentation) > 30000:
                    logger.info(f"Truncating large documentation: {record['file_path']} ({len(documentation)} chars)")
                    documentation = truncate_text_for_embedding(documentation)
                
                modules.append({
                    "file_path": record["file_path"],
                    "code": code,
                    "documentation": documentation
                })
            logger.info(f"Successfully fetched {len(modules)} modules.")
    except Exception as e:
        logger.error(f"Error fetching modules from Neo4j: {e}")
        raise
    finally:
        driver.close()
        logger.info("Closed Neo4j connection.")

    return modules


def index_module_code(index_name: str = "codegraph-code", clear_if_exists: bool = False) -> None:
    """
    Create vector embeddings for code in each MODULE node and
    upsert them into Pinecone. Skips modules with empty code.

    Args:
        index_name: Name of the Pinecone index to use
        clear_if_exists: If True, deletes the entire index before indexing. 
                         Set to False to add to existing index without clearing.
    """
    start_time = time.time()
    logger.info("Starting code-only vector index generation...")

    try:
        # Create or get the index with the clear_if_exists parameter
        index = create_or_get_pinecone_index(index_name=index_name, clear_if_exists=clear_if_exists)

        # Fetch modules from Neo4j
        modules = fetch_modules_from_neo4j()

        # Filter out modules that have no code
        modules_with_code = [m for m in modules if m["code"].strip()]
        logger.info(f"Found {len(modules_with_code)} modules that have code.")

        # Sort modules by code size to process smaller ones first
        modules_with_code.sort(key=lambda m: len(m["code"]))
        
        BATCH_SIZE = 50  # Smaller batch size to avoid token limits
        total_batches = (len(modules_with_code) + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_num, i in enumerate(range(0, len(modules_with_code), BATCH_SIZE), start=1):
            batch = modules_with_code[i: i + BATCH_SIZE]
            logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} items) for code embeddings...")

            # Prepare code texts
            texts = [
                f"File: {m['file_path']}\n\nCode:\n{m['code']}"
                for m in batch
            ]

            # Log some metrics about the batch
            max_text_length = max(len(text) for text in texts) if texts else 0
            avg_text_length = sum(len(text) for text in texts) / len(texts) if texts else 0
            logger.info(f"Batch metrics - Max text length: {max_text_length}, Avg text length: {avg_text_length:.1f}")

            try:
                embeddings = get_embeddings(texts, is_query=False)
                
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
            
            except Exception as e:
                logger.error(f"Error processing batch {batch_num}: {str(e)}")
                logger.error(f"Skipping batch {batch_num} and continuing...")
                continue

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
        
        # Sort modules by documentation size to process smaller ones first
        modules_with_docs.sort(key=lambda m: len(m["documentation"]))

        BATCH_SIZE = 50  # Smaller batch size to avoid token limits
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
            
            # Log some metrics about the batch
            max_text_length = max(len(text) for text in texts) if texts else 0
            avg_text_length = sum(len(text) for text in texts) / len(texts) if texts else 0
            logger.info(f"Batch metrics - Max text length: {max_text_length}, Avg text length: {avg_text_length:.1f}")

            try:
                embeddings = get_embeddings(texts, is_query=False)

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
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_num}: {str(e)}")
                logger.error(f"Skipping batch {batch_num} and continuing...")
                continue

        elapsed_time = time.time() - start_time
        logger.info(f"Documentation vector indexing complete! Total time: {elapsed_time:.2f} seconds")

    except Exception as e:
        logger.error(f"Error during documentation vector indexing: {e}")
        raise


if __name__ == "__main__":
    # Check if we should clear existing indexes (takes command line arg)
    import sys
    should_clear = "--clear" in sys.argv
    
    if should_clear:
        print("WARNING: Will clear existing Pinecone indexes before indexing!")
    else:
        print("Will add to existing Pinecone indexes without clearing them.")
    
    # First, index code with the specified clear_if_exists parameter
    index_module_code(index_name="codegraph-code", clear_if_exists=index_module_code)

    # Then, index documentation (reuses the same index without clearing)
    index_module_documentation(index_name="codegraph-code")
