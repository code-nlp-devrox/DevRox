import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any, Annotated, Union, Literal, TypedDict
import operator
import re
import time

from langchain_anthropic import ChatAnthropic

from codegraph.codegraph.config import SCHEMA_INFO, JS_TS_SCHEMA_INFO, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, get_schema_info
from codegraph.codegraph.text_to_cypher import text_to_cypher

from pinecone import Pinecone, ServerlessSpec
from neo4j import GraphDatabase
from openai import OpenAI
from .summarizer import SearchResult


client = OpenAI()

def get_embeddings_openai(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """
    Get embeddings for a list of texts using OpenAI's embeddings API.
    Uses the new OpenAI client interface.
    """
    try:
        response = client.embeddings.create(input=texts, model=model)
        embeddings = [item.embedding for item in response.data]
        return embeddings
    except Exception as e:
        logger.error(f"Error getting embeddings: {e}")
        # Return empty embeddings as fallback
        return [[0.0] * 1536 for _ in range(len(texts))]



logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
class CypherSearchEngine:
    """
    Implements Cypher-based graph search.
    Uses BM25 and vector search to retrieve relevant file paths first,
    then generates targeted Cypher queries that focus on these relevant files.
    """

    def __init__(self, llm: ChatAnthropic):
        self.llm = llm
        self.bm25_engine = BM25SearchEngine()
        self.vector_engine = VectorSearchEngine()

    def get_relevant_files(self, query: str, max_files: int = 10) -> List[str]:
        """
        Use both BM25 and vector search to identify relevant files 
        for the given query.
        """
        relevant_files = set()
        
        # Get files from BM25 search
        try:
            bm25_results = self.bm25_engine.search(query, max_results=max_files)
            for result in bm25_results:
                if hasattr(result, 'source') and result.source and 'error' not in result.source.lower():
                    relevant_files.add(result.source)
                    
                # Also check metadata file_path
                metadata = getattr(result, 'metadata', {}) or {}
                if metadata.get('file_path'):
                    relevant_files.add(metadata['file_path'])
        except Exception as e:
            logger.error(f"Error in BM25 search for relevant files: {e}")
            
        # Get files from vector search
        try:
            vector_results = self.vector_engine.search(query, top_k=max_files)
            for result in vector_results:
                if result.get('file_path'):
                    relevant_files.add(result['file_path'])
        except Exception as e:
            logger.error(f"Error in vector search for relevant files: {e}")
            
        logger.info(f"Found {len(relevant_files)} relevant files for Cypher queries")
        return list(relevant_files)

    def generate_cypher_queries(self, query: str, relevant_files: List[str] = None) -> List[str]:
        try:
            # Get the appropriate schema using the centralized function
            schema_info = get_schema_info()
            
            # If we have relevant files, include them in the prompt
            files_context = ""
            if relevant_files and len(relevant_files) > 0:
                files_str = "\n".join([f"- {file}" for file in relevant_files[:10]])
                files_context = f"""
Based on preliminary analysis, these files are most relevant to the query:
{files_str}

Focus your Cypher queries on exploring these files and their relationships.
"""
            
            prompt = f"""
You are an expert Neo4j developer. Given the following query about a codebase:
{query}

{files_context}
Generate exactly 4 concise Cypher queries, one per line with no additional commentary.

You are generating queries for a knowledge graph with the following schema:
{schema_info}

If specific files were provided, make sure at least 2 queries directly reference or filter by these file paths.

Output only the queries.
"""
            response = self.llm.invoke(prompt)
            queries = [line.strip() for line in response.content.split('\n') if line.strip()]
            logger.info(f"Generated {len(queries)} cypher queries for input query: '{query}'")
            return queries
        except Exception as e:
            logger.error(f"Error generating Cypher queries: {e}")
            
            # Create a fallback query that uses the relevant files if available
            if relevant_files and len(relevant_files) > 0:
                fallback_query = "MATCH (m:MODULE) WHERE m.file_path IN $file_paths RETURN m.file_path, m.code LIMIT 5"
                return [fallback_query]
            else:
                # Simple fallback query in case of error
                return ["MATCH (n) RETURN n LIMIT 5"]

    def search(self, query: str) -> List[SearchResult]:
        # First get relevant files using BM25 and vector search
        relevant_files = self.get_relevant_files(query)
        
        # Generate Cypher queries that focus on the relevant files
        queries = self.generate_cypher_queries(query, relevant_files)
        
        results = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_query = {}
            
            for q in queries:
                # For queries that use file paths parameter, add it
                if "$file_paths" in q and relevant_files:
                    # Create a parameter dict with the file paths
                    params = {"query": q, "params": {"file_paths": relevant_files}}
                    future = executor.submit(text_to_cypher, params)
                else:
                    future = executor.submit(text_to_cypher, {"query": q})
                    
                future_to_query[future] = q
                
            for future in as_completed(future_to_query):
                q = future_to_query[future]
                try:
                    res = future.result()
                    if hasattr(res, "content"):
                        results.append(SearchResult(
                            source="cypher",
                            content=res.content,
                            metadata={"query": q, "relevant_files": relevant_files[:5] if relevant_files else []}
                        ))
                except Exception as e:
                    logger.error(f"Cypher search failed for query '{q}': {e}")

        # If all searches failed, add a fallback result
        if not results:
            results.append(SearchResult(
                source="cypher_fallback",
                content="No results found in knowledge graph.",
                metadata={"query": query, "error": "All queries failed", "relevant_files": relevant_files[:5] if relevant_files else []}
            ))

        return results


class VectorSearchEngine:
    def __init__(self):
        try:
            self.pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY", ""))

            # We now unify everything under one index: "codegraph"
            index_name = "codegraph-code"
            if index_name not in self.pc.list_indexes().names():
                # In case the index wasn't created yet
                self.pc.create_index(
                    name=index_name,
                    dimension=1536,  # Dimension for your chosen embedding model
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud=os.environ.get("PINECONE_CLOUD", "aws"),
                        region=os.environ.get("PINECONE_REGION", "us-east-1")
                    )
                )
            self.index = self.pc.Index(index_name)
            self.is_available = True
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {e}")
            self.is_available = False

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.is_available:
            logger.error("Pinecone is not available, skipping vector search")
            return []

        try:
            logger.info(f"Generating embedding for query: {query}")
            query_embedding = get_embeddings_openai([query])[0]

            logger.info("Querying Pinecone index...")
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )

            logger.info(f"Raw Pinecone results: {results}")

            modules = []
            for match in results.matches:
                metadata = match.metadata
                logger.info(f"Match metadata: {metadata}")

                modules.append({
                    'file_path': metadata.get('file_path', ''),
                    # We now retrieve the actual code or docs from 'document'
                    'text': metadata.get('document', ''),
                    'score': match.score,
                    'has_code': metadata.get('has_code', False),
                    'has_documentation': metadata.get('has_documentation', False)
                })

            logger.info(f"Processed {len(modules)} results with content")
            return modules
        except Exception as e:
            logger.error(f"Vector search failed: {str(e)}", exc_info=True)
            return []


class CodeVectorSearchEngine:
    """Implements vector-based code search."""

    def __init__(self):
        self.engine = VectorSearchEngine()

    def search(self, query: str) -> List[SearchResult]:
        try:
            # Increased top_k to get more results before deduplication
            modules = self.engine.search(query, top_k=20)
            results = [
                SearchResult(
                    source=module.get('file_path', 'unknown_file'),
                    # Include full content without truncation
                    content=module.get('text', ''),
                    metadata={"score": module.get('score', 1.0)}
                )
                for module in modules
            ]

            # If no results, add a fallback message
            if not results:
                results.append(SearchResult(
                    source="vector_fallback",
                    content="No relevant code files found.",
                    metadata={"query": query}
                ))

            return results
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return [SearchResult(
                source="vector_error",
                content=f"Vector search failed: {str(e)}",
                metadata={"error": str(e)}
            )]


class BM25SearchEngine:
    """
    Implements BM25-based search for code files and documentation.
    BM25 is particularly good for keyword matching which makes it ideal for
    matching file names and code documentation.
    """

    def __init__(self):
        self.driver = None
        try:
            self.driver = GraphDatabase.driver(
                NEO4J_URI,
                auth=(NEO4J_USER, NEO4J_PASSWORD)
            )
            self.is_available = True
        except Exception as e:
            logger.error(f"Failed to initialize Neo4j connection for BM25: {e}")
            self.is_available = False

        # BM25 parameters
        self.k1 = 1.5  # Term frequency saturation parameter
        self.b = 0.75  # Document length normalization parameter

    def __del__(self):
        if self.driver:
            try:
                self.driver.close()
            except Exception:
                pass

    def _preprocess_query(self, query: str) -> List[str]:
        """Preprocess the query to extract meaningful terms."""
        # Convert to lowercase
        query = query.lower()

        # Remove special characters
        query = re.sub(r'[^\w\s]', ' ', query)

        # Tokenize and remove stop words
        stop_words = {'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'of', 'and', 'or'}
        terms = [term for term in query.split() if term not in stop_words and len(term) > 1]

        return terms

    def search(self, query: str, max_results: int = 10) -> List[SearchResult]:
        """
        Perform BM25 search on the codebase.
        Prioritizes file name matches but also considers documentation and code content.
        """
        if not self.is_available:
            logger.error("Neo4j connection is not available for BM25 search")
            return [SearchResult(
                source="bm25_error",
                content="BM25 search unavailable: database connection error.",
                metadata={"error": "Neo4j connection error"}
            )]

        try:
            query_terms = self._preprocess_query(query)
            if not query_terms:
                return [SearchResult(
                    source="bm25_warning",
                    content="Query contains no meaningful search terms after preprocessing.",
                    metadata={"query": query}
                )]

            # Construct a Cypher query that will fetch modules and their metadata
            # We'll implement BM25 calculation in Python for more flexibility
            cypher_query = """
            MATCH (m:MODULE)
            RETURN m.file_path as file_path,
                   m.name as module_name,
                   m.documentation as documentation,
                   m.code as code,
                   size(m.code) as code_length
            """

            with self.driver.session() as session:
                result = list(session.run(cypher_query))

                # Calculate BM25 scores for each module
                scored_results = []

                # Get corpus stats
                avg_code_length = sum(r["code_length"] for r in result) / max(1, len(result))

                for r in result:
                    file_path = r["file_path"]
                    module_name = r["module_name"] or ""
                    documentation = r["documentation"] or ""
                    code = r["code"] or ""
                    code_length = r["code_length"] or 1

                    # Calculate BM25 score components
                    file_name_score = self._calculate_filename_score(file_path, query_terms)
                    doc_score = self._calculate_bm25_score(documentation, query_terms, code_length, avg_code_length)
                    code_score = self._calculate_bm25_score(code, query_terms, code_length, avg_code_length)

                    # Combine scores with weights that prioritize file names
                    combined_score = file_name_score + doc_score + code_score

                    if combined_score > 0:
                        # Include full code without truncation
                        content = f"File: {file_path}\n\nModule: {module_name}\n\nDocumentation:\n{documentation}\n\nCode:\n{code}"
                        scored_results.append({
                            "score": combined_score,
                            "result": SearchResult(
                                source=file_path,
                                content=content,
                                metadata={
                                    "file_path": file_path,
                                    "module_name": module_name,
                                    "file_score": file_name_score,
                                    "doc_score": doc_score,
                                    "code_score": code_score,
                                    "combined_score": combined_score
                                }
                            )
                        })

                # Sort by score and return top results
                scored_results.sort(key=lambda x: x["score"], reverse=True)
                top_results = [item["result"] for item in scored_results[:max_results]]

                if not top_results:
                    top_results = [SearchResult(
                        source="bm25_no_results",
                        content="No relevant files found for the given query terms.",
                        metadata={"query": query}
                    )]

                return top_results

        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return [SearchResult(
                source="bm25_error",
                content=f"BM25 search error: {str(e)}",
                metadata={"error": str(e)}
            )]

    def _calculate_filename_score(self, file_path: str, query_terms: List[str]) -> float:
        """Calculate a score based on how well the file name matches query terms."""
        file_name = file_path.lower().split('/')[-1]

        # Direct match on file name gets highest score
        score = 0.0
        for term in query_terms:
            # Exact file name match
            if term == file_name or term + '.py' == file_name:
                score += 10.0
            # Term appears in file name
            elif term in file_name:
                score += 5.0
            # Term appears in path
            elif term in file_path.lower():
                score += 2.0

        return score

    def _calculate_bm25_score(self, text: str, query_terms: List[str], doc_length: int, avg_doc_length: float) -> float:
        """Calculate the BM25 score for a text against query terms."""
        if not text or not query_terms:
            return 0.0

        text = text.lower()
        score = 0.0

        for term in query_terms:
            # Count term frequency in document
            term_freq = text.count(term)
            if term_freq == 0:
                continue

            # BM25 formula
            numerator = term_freq * (self.k1 + 1)
            denominator = term_freq + self.k1 * (1 - self.b + self.b * (doc_length / avg_doc_length))
            term_score = numerator / denominator

            score += term_score

        return score
