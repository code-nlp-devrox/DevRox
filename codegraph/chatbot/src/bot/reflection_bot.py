import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any, Annotated, Union, Literal, TypedDict
import operator
import re
import time

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel, Field

# Import your KG schema and cypher conversion function
from codegraph.codegraph.config import SCHEMA_INFO, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.text_to_cypher import text_to_cypher

from pinecone import Pinecone, ServerlessSpec
from neo4j import GraphDatabase
from openai import OpenAI

client = OpenAI()  # Initialize OpenAI client

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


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

class ContentSummarizer:
    """
    Utility class to summarize content from different search methods
    while preserving all useful information.
    """
    
    def __init__(self, llm):
        self.llm = llm
        
    def summarize_for_query(self, search_results, query, search_type):
        """
        Summarize search results in the context of the user query.
        Different search types have different summarization approaches.
        """
        if not search_results:
            return search_results
            
        if search_type == "bm25":
            return self._summarize_bm25_results(search_results, query)
        elif search_type == "vector":
            return self._summarize_vector_results(search_results, query)
        elif search_type == "cypher":
            return self._summarize_cypher_results(search_results, query)
        else:
            return search_results
    
    def _summarize_bm25_results(self, results, query):
        """
        Summarize BM25 results, focusing on filename matches and relevant documentation.
        Preserves all useful info, especially code snippets that relate to the query.
        """
        summarized_results = []
        
        for result in results:
            # Skip already summarized results or error messages
            if result.source.startswith("bm25_") or not result.content:
                summarized_results.append(result)
                continue
                
            try:
                content = result.content
                metadata = result.metadata or {}
                
                # For short content, skip summarization
                if len(content) < 1000:
                    summarized_results.append(result)
                    continue
                
                # Extract code and documentation sections
                code_sections = []
                doc_sections = []
                
                if "Code Preview:" in content:
                    parts = content.split("Code Preview:")
                    if len(parts) > 1:
                        code_sections.append("Code Preview:" + parts[1])
                        
                if "Documentation:" in content:
                    parts = content.split("Documentation:")
                    if len(parts) > 1:
                        doc_part = parts[1].split("\n\n", 1)[0] if "\n\n" in parts[1] else parts[1]
                        doc_sections.append("Documentation:" + doc_part)
                
                # If we've extracted both code and documentation, summarize only the documentation
                if code_sections and doc_sections and len(doc_sections[0]) > 500:
                    summary_prompt = f"""
You are an expert code analyst. Summarize the following documentation to better answer this query: "{query}"
Focus on summarizing only the documentation to be more concise, but preserve all information relevant to the query.
Keep all code snippets intact.

{doc_sections[0]}
"""
                    response = self.llm.invoke(summary_prompt)
                    summarized_doc = response.content.strip()
                    
                    # Reconstruct the content with file info, summarized documentation, and original code
                    file_info = content.split("Documentation:", 1)[0] if "Documentation:" in content else ""
                    new_content = f"{file_info}\nDocumentation: {summarized_doc}\n\n{code_sections[0]}"
                    
                    # Create new result with summarized content
                    summarized_result = SearchResult(
                        source=result.source,
                        content=new_content,
                        metadata={**metadata, "summarized": True}
                    )
                    summarized_results.append(summarized_result)
                else:
                    # If we can't clearly separate document and code, keep original
                    summarized_results.append(result)
                    
            except Exception as e:
                # On error, keep original result
                logging.error(f"Error summarizing BM25 result: {e}")
                summarized_results.append(result)
                
        return summarized_results
    
    def _summarize_vector_results(self, results, query):
        """
        Summarize vector search results, focusing on relevant code snippets and their meaning.
        Preserves all useful info, especially code that answers the query.
        """
        summarized_results = []
        
        for result in results:
            # Skip already summarized results or error messages
            if result.source.startswith("vector_") or not result.content:
                summarized_results.append(result)
                continue
                
            try:
                content = result.content
                metadata = result.metadata or {}
                
                # For short content, skip summarization
                if len(content) < 1000:
                    summarized_results.append(result)
                    continue
                
                # Vector results often have large code blocks - we need to identify relevant parts
                summary_prompt = f"""
You are an expert code analyst. Given a query and a code file, extract and highlight ONLY the most relevant parts 
to answer the query. Your response should:

1. Identify key functions/classes/methods that answer the query
2. Maintain the full signature and important code of these elements
3. Provide a brief description of what each element does related to the query
4. Do not remove any imports or critical definition code

Query: "{query}"

File content:
{content}

Format your response to keep the file path at the top, followed by your extracted relevant code sections with brief explanations.
"""
                response = self.llm.invoke(summary_prompt)
                summarized_content = response.content.strip()
                
                # Create new result with summarized content
                summarized_result = SearchResult(
                    source=result.source,
                    content=summarized_content,
                    metadata={**metadata, "summarized": True}
                )
                summarized_results.append(summarized_result)
                    
            except Exception as e:
                # On error, keep original result
                logging.error(f"Error summarizing vector result: {e}")
                summarized_results.append(result)
                
        return summarized_results
    
    def _summarize_cypher_results(self, results, query):
        """
        Summarize Cypher results, focusing on structural relationships.
        Cypher results are often already concise, so this focuses on clarifying relationships.
        """
        summarized_results = []
        
        for result in results:
            # Skip already summarized results or error messages
            if result.source.startswith("cypher_") or not result.content:
                summarized_results.append(result)
                continue
                
            try:
                content = result.content
                metadata = result.metadata or {}
                
                # Extract the original Cypher query if available
                original_query = metadata.get("query", "")
                
                # For short content or if it's already well-formatted, skip summarization
                if len(content) < 500 or "No results found" in content:
                    summarized_results.append(result)
                    continue
                
                # Cypher results can be verbose - enhance them with query-focused interpretation
                summary_prompt = f"""
You are an expert in code graph analysis. Review this Cypher query result and enhance it for the user query: "{query}"

Original Cypher query: {original_query}

Query result:
{content}

Create a short summary at the beginning that explains what these results show in relation to the query.
Then organize the results clearly, preserving ALL relationships and specific module/class/function names.
"""
                response = self.llm.invoke(summary_prompt)
                summarized_content = response.content.strip()
                
                # Create new result with summarized content
                summarized_result = SearchResult(
                    source=result.source,
                    content=summarized_content, 
                    metadata={**metadata, "summarized": True}
                )
                summarized_results.append(summarized_result)
                    
            except Exception as e:
                # On error, keep original result
                logging.error(f"Error summarizing Cypher result: {e}")
                summarized_results.append(result)
                
        return summarized_results



class SearchResult(BaseModel):
    """Container for search results."""
    source: str = Field(description="Source of the search result")
    content: str = Field(description="Content of the search result")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "content": self.content,
            "metadata": self.metadata or {}
        }


def keep_first_nonempty_str(a: str, b: str) -> str:
    """Custom merge function that keeps the first non-empty string."""
    return a if a.strip() else b


def add_with_limit(a: List[Any], b: List[Any], limit: int = 10) -> List[Any]:
    """Custom merge function that adds two lists but keeps only up to limit items."""
    result = a + b
    return result[-limit:] if len(result) > limit else result


class ResultFusion:
    """
    A class that handles the fusion of search results from different search mechanisms
    (BM25, Vector, and Cypher) to create a more relevant combined result set with improved
    duplicate detection and handling.
    """

    def __init__(self):
        self.weights = {
            "bm25": 0.3,
            "vector": 0.3,
            "cypher": 0.4
        }

    def normalize_scores(self, results, search_type):
        """
        Normalize scores within a result set to be between 0 and 1.
        """
        if not results:
            return []

        # Extract scores based on search type
        if search_type == "bm25":
            scores = [
                float(r.get("metadata", {}).get("combined_score", 0))
                for r in results if r.get("metadata")
            ]
        elif search_type == "vector":
            scores = [
                float(r.get("metadata", {}).get("relevance_score", 0))
                for r in results if r.get("metadata")
            ]
        elif search_type == "cypher":
            # Cypher results might not have explicit scores, so we'll assign linearly decreasing scores
            scores = [1.0 - (i * 0.1) for i in range(len(results))]
            scores = [max(0.1, s) for s in scores]  # Ensure minimum score
        else:
            scores = [0.0] * len(results)

        # Normalize scores if we have non-zero max
        max_score = max(scores) if scores and max(scores) > 0 else 1.0
        if max_score > 0:
            normalized_scores = [s / max_score for s in scores]
        else:
            normalized_scores = [0.0] * len(scores)

        # Attach normalized scores back to results
        for i, result in enumerate(results):
            if i < len(normalized_scores):
                if not result.get("metadata"):
                    result["metadata"] = {}
                result["metadata"]["normalized_score"] = normalized_scores[i]

        return results

    def _get_normalized_path(self, file_path):
        """
        Normalize a file path for better duplicate detection.
        Handles cases where the same file might have slightly different path representations.
        """
        if not file_path or not isinstance(file_path, str):
            return ""

        # Remove leading ./ or / if present
        path = file_path.lstrip('./').lstrip('/')

        # Take just the actual filename in case paths differ
        if '/' in path:
            filename = path.split('/')[-1]
            return filename

        return path

    def _calculate_content_similarity(self, content1, content2):
        """
        Calculate similarity between two content strings.
        Returns a float between 0 (completely different) and 1 (identical).
        Uses a simple approach based on character overlaps.
        """
        if not content1 or not content2:
            return 0.0

        # Convert both to lowercase for better comparison
        c1 = content1.lower()
        c2 = content2.lower()

        # Get a set of character 3-grams for each content
        def get_trigrams(text):
            return set(text[i:i + 3] for i in range(len(text) - 2))

        trigrams1 = get_trigrams(c1)
        trigrams2 = get_trigrams(c2)

        # Calculate Jaccard similarity
        if not trigrams1 or not trigrams2:
            return 0.0

        intersection = len(trigrams1.intersection(trigrams2))
        union = len(trigrams1.union(trigrams2))

        return intersection / union if union > 0 else 0.0

    def _results_are_duplicates(self, result1, result2, content_similarity_threshold=0.8):
        """
        Enhanced duplicate detection that goes beyond simple path matching.
        Considers:
        1. Normalized file paths
        2. Content similarity
        3. Content hash matching
        """
        # First check normalized path
        path1 = self._get_normalized_path(result1.get("source", ""))
        path2 = self._get_normalized_path(result2.get("source", ""))

        # If normalized paths match and they're not empty, they're duplicates
        if path1 and path1 == path2:
            return True

        # Check for path in metadata as a fallback
        metadata1 = result1.get("metadata", {})
        metadata2 = result2.get("metadata", {})

        meta_path1 = self._get_normalized_path(metadata1.get("file_path", ""))
        meta_path2 = self._get_normalized_path(metadata2.get("file_path", ""))

        if meta_path1 and meta_path1 == meta_path2:
            return True

        # Content-based similarity check - this is our new powerful deduplication method
        content1 = result1.get("content", "")
        content2 = result2.get("content", "")

        # Skip very short content
        if len(content1) < 50 or len(content2) < 50:
            return False

        # First check a quick hash of the first 1000 chars - if identical, they're duplicates
        content_start1 = content1[:1000] if len(content1) > 1000 else content1
        content_start2 = content2[:1000] if len(content2) > 1000 else content2

        if hash(content_start1) == hash(content_start2):
            return True

        # For more nuanced detection, calculate similarity score
        similarity = self._calculate_content_similarity(content1, content2)
        return similarity > content_similarity_threshold

    def fuse_results(self, grouped_results):
        """
        Combine results from different search mechanisms with appropriate weighting.
        Returns the top combined results with duplicates removed using enhanced detection.
        """
        all_results = []

        # Normalize scores within each result type
        for search_type, results in grouped_results.items():
            if search_type not in self.weights or "error" in search_type:
                continue

            normalized_results = self.normalize_scores(results, search_type)

            # Apply search type weight and add to combined results
            for result in normalized_results:
                source = result.get("source", "")
                # Skip error or empty results
                if "error" in source.lower() or "no_results" in source.lower() or not source:
                    continue

                # Calculate weighted score
                norm_score = result.get("metadata", {}).get("normalized_score", 0.0)
                weighted_score = norm_score * self.weights[search_type]

                # Add to all results with search type info
                all_results.append({
                    "source": source,
                    "content": result.get("content", ""),
                    "metadata": result.get("metadata", {}),
                    "search_type": search_type,
                    "weighted_score": weighted_score
                })

        # Enhanced duplicate removal with improved content similarity detection
        unique_results = []
        duplicate_count = 0

        for result in all_results:
            is_duplicate = False
            for i, existing in enumerate(unique_results):
                if self._results_are_duplicates(result, existing):
                    is_duplicate = True
                    duplicate_count += 1
                    # If new result has higher score, replace the existing one
                    if result["weighted_score"] > existing["weighted_score"]:
                        unique_results[i] = result
                        # Add the source type to metadata for tracking
                        unique_results[i]["metadata"]["merged_from"] = existing.get("search_type", "unknown")
                    else:
                        # Add this source type to the existing result's metadata for tracking
                        if "merged_from" not in existing["metadata"]:
                            existing["metadata"]["merged_from"] = result.get("search_type", "unknown")
                    break

            if not is_duplicate:
                unique_results.append(result)

        logger.info(
            f"Results fusion: {len(unique_results)} unique results from {len(all_results)} total (removed {duplicate_count} duplicates)")

        # Sort by weighted score
        unique_results.sort(key=lambda x: x["weighted_score"], reverse=True)

        return unique_results

    def generate_merged_content(self, results):
        """
        When we have duplicate results from different search methods,
        merge their content to create a more comprehensive result.
        """
        # Group results by normalized path
        path_groups = {}
        for result in results:
            norm_path = self._get_normalized_path(result.get("source", ""))
            if not norm_path:
                # Fallback to metadata path
                norm_path = self._get_normalized_path(result.get("metadata", {}).get("file_path", ""))

            if norm_path:
                if norm_path not in path_groups:
                    path_groups[norm_path] = []
                path_groups[norm_path].append(result)

        # For each group, merge content from different search types
        merged_results = []
        for path, group in path_groups.items():
            if len(group) == 1:
                merged_results.append(group[0])
                continue

            # Sort by search type priority: BM25 > Vector > Cypher
            search_priority = {"bm25": 0, "vector": 1, "cypher": 2}
            group.sort(key=lambda x: search_priority.get(x.get("search_type", ""), 999))

            # Take highest scoring result as base
            base_result = max(group, key=lambda x: x.get("weighted_score", 0))

            # Combine metadata from all sources
            combined_metadata = {}
            for r in group:
                combined_metadata.update(r.get("metadata", {}))

            # Combine content (taking the most detailed parts from each)
            content_parts = {}
            for r in group:
                search_type = r.get("search_type", "")
                content = r.get("content", "")

                # Extract different parts based on markers
                if "Documentation:" in content:
                    doc_parts = content.split("Documentation:", 1)
                    if len(doc_parts) > 1:
                        content_parts["documentation"] = doc_parts[1].split("\n\n", 1)[0]

                if "Code:" in content:
                    code_parts = content.split("Code:", 1)
                    if len(code_parts) > 1:
                        content_parts["code"] = code_parts[1]

                # For BM25, file information is valuable
                if search_type == "bm25" and "File:" in content:
                    file_parts = content.split("File:", 1)
                    if len(file_parts) > 1:
                        content_parts["file_info"] = file_parts[1].split("\n\n", 1)[0]

                # For Cypher, structural information is valuable
                if search_type == "cypher":
                    content_parts["structure"] = content

            # Build merged content
            merged_content = []

            if "file_info" in content_parts:
                merged_content.append(f"File:{content_parts['file_info']}")

            if "documentation" in content_parts:
                merged_content.append(f"Documentation:{content_parts['documentation']}")

            if "code" in content_parts:
                merged_content.append(f"Code:{content_parts['code']}")

            if "structure" in content_parts and "cypher" in [r.get("search_type") for r in group]:
                merged_content.append(f"Structure Information:\n{content_parts['structure']}")

            # Create merged result
            merged_result = {
                "source": base_result["source"],
                "content": "\n\n".join(merged_content),
                "metadata": combined_metadata,
                "search_type": "merged",
                "weighted_score": base_result["weighted_score"] * 1.1,  # Boost merged results slightly
                "original_types": [r.get("search_type") for r in group]
            }

            merged_results.append(merged_result)

        # Sort by weighted score
        merged_results.sort(key=lambda x: x["weighted_score"], reverse=True)

        return merged_results

    def format_results(self, fused_results, max_results=10):
        """
        Format the fused results for presentation to the user.
        Prioritizes showing the most relevant information.
        """
        # First merge content from different search methods for the same file
        merged_results = self.generate_merged_content(fused_results)

        # Limit to top results
        top_results = merged_results[:max_results]

        formatted_results = []
        for i, result in enumerate(top_results):
            source = result["source"]
            content = result["content"]
            search_type = result.get("search_type", "unknown")
            score = result.get("weighted_score", 0.0)

            # Prepare the header based on search type
            if search_type == "merged":
                original_types = result.get("original_types", [])
                type_str = "+".join([t.upper() for t in original_types])
                formatted = f"Result {i + 1}: {source} (via {type_str}, score: {score:.2f})\n"
            else:
                # If there's information about merged sources, show it
                merged_from = result.get("metadata", {}).get("merged_from", "")
                if merged_from:
                    formatted = f"Result {i + 1}: {source} (via {search_type.upper()}+{merged_from.upper()}, score: {score:.2f})\n"
                else:
                    formatted = f"Result {i + 1}: {source} (via {search_type.upper()}, score: {score:.2f})\n"

            # Add content
            formatted += content

            formatted_results.append(formatted)

        return "\n\n" + "\n\n".join(formatted_results)

class AgentState(TypedDict):
    """State type for the graph."""
    messages: Annotated[List[BaseMessage], operator.add]
    search_results: Annotated[List[Dict[str, Any]], operator.add]
    original_query: Annotated[str, keep_first_nonempty_str]  # Store the original query using custom merge function
    iteration_count: Annotated[int, operator.add]  # Track number of iterations
    error_count: Annotated[int, operator.add]  # Track number of errors
    start_time: Annotated[float, operator.add]  # Track execution time


def trim_state(state: AgentState) -> AgentState:
    """
    Keeps only the initial query and the most recent message in the state.
    Preserves original_query and iteration_count.
    Creates a new state dict instead of modifying the passed one.
    """
    new_state = state.copy()
    if new_state["messages"]:
        initial = new_state["messages"][0]
        last = new_state["messages"][-1] if len(new_state["messages"]) > 1 else None
        new_state["messages"] = [initial, last] if last is not None else [initial]
    return new_state


class CypherSearchEngine:
    """
    Implements Cypher-based graph search.
    Now uses an LLM (ChatAnthropic) call to generate multiple bite-sized Cypher queries.
    """

    def __init__(self, llm: ChatAnthropic):
        self.llm = llm

    def generate_cypher_queries(self, query: str) -> List[str]:
        try:
            prompt = f"""
You are an expert Neo4j developer. Given the following query about a codebase:
{query}

Generate exactly 4 concise Cypher queries, one per line with no additional commentary.

You are generating queries for a knowledge graph with the following schema:
{SCHEMA_INFO}

Output only the queries.
"""
            response = self.llm.invoke(prompt)
            queries = [line.strip() for line in response.content.split('\n') if line.strip()]
            logger.info(f"Generated {len(queries)} cypher queries for input query: '{query}'")
            return queries
        except Exception as e:
            logger.error(f"Error generating Cypher queries: {e}")
            # Return simple fallback query in case of error
            return ["MATCH (n) RETURN n LIMIT 5"]

    def search(self, query: str) -> List[SearchResult]:
        queries = self.generate_cypher_queries(query)
        results = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_query = {executor.submit(text_to_cypher, {"query": q}): q for q in queries}
            for future in as_completed(future_to_query):
                q = future_to_query[future]
                try:
                    res = future.result()
                    if hasattr(res, "content"):
                        results.append(SearchResult(
                            source="cypher",
                            content=res.content,
                            metadata={"query": q}
                        ))
                except Exception as e:
                    logger.error(f"Cypher search failed for query '{q}': {e}")

        # If all searches failed, add a fallback result
        if not results:
            results.append(SearchResult(
                source="cypher_fallback",
                content="No results found in knowledge graph.",
                metadata={"query": query, "error": "All queries failed"}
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
                top_k=top_k,  # This is now controlled by the parameter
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

class ReflectionBot:
    def __init__(
            self,
            model_name: str = "claude-3-5-sonnet-20240620",
            temperature: float = 0,
            max_tokens: int = 4000,  # Reduced max tokens for faster responses
            timeout_seconds: int = 30  # Reduced timeout for quicker termination
    ):
        self.llm = ChatAnthropic(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        self.cypher_engine = CypherSearchEngine(self.llm)
        self.vector_engine = CodeVectorSearchEngine()
        self.bm25_engine = BM25SearchEngine()  # Initialize the BM25 search engine
        self.timeout_seconds = timeout_seconds
        self.graph = self._build_graph()

    # Add a new method for BM25 search
    def _bm25_search(self, state: AgentState) -> AgentState:
        try:
            initial_query = state["original_query"]
            if not initial_query.strip():
                logger.warning("Empty query received in BM25 search")
                return state

            if len(state["messages"]) > 1:
                last_message = state["messages"][-1].content.lower()
                missing_aspects = [
                    line.strip('- ').strip()
                    for line in last_message.split('\n')
                    if line.strip() and (
                            'missing' in line.lower() or 'could be improved' in line.lower() or 'need to' in line.lower())
                ]
                enhanced_query = f"{initial_query} Additionally, find details on: {', '.join(missing_aspects)}" if missing_aspects else initial_query
            else:
                enhanced_query = initial_query

            logger.info(f"Executing BM25 search with query: {enhanced_query}")

            # Get results from the BM25 search engine - no limit on max_results to get all potential matches
            results = self.bm25_engine.search(enhanced_query, max_results=30)  # Increased from default 10

            # Deduplicate results based on content hash
            deduplicated_results = []
            seen_content_hashes = set()

            for result in results:
                # Skip empty content
                if not result.content:
                    continue

                # Use hash of content for deduplication
                content_hash = hash(result.content)

                if content_hash not in seen_content_hashes:
                    seen_content_hashes.add(content_hash)
                    deduplicated_results.append(result)
                    logger.info(f"Keeping unique BM25 result: {result.source}")
                else:
                    logger.info(f"Removing duplicate BM25 result: {result.source}")

            logger.info(
                f"Deduplicated BM25 results: {len(deduplicated_results)} unique items from {len(results)} total")

            # Create a new state instead of modifying the old one
            new_state = state.copy()
            new_state["search_results"] = state["search_results"] + [
                {"type": "bm25", "data": r.to_dict()} for r in deduplicated_results
            ]
            return new_state

        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            new_state = state.copy()
            new_state["error_count"] += 1
            new_state["search_results"] = state["search_results"] + [{
                "type": "bm25_error",
                "data": {"source": "error", "content": f"BM25 search error: {str(e)}"}
            }]
            return new_state

    def _filter_relevant_results(self, state: AgentState) -> AgentState:
        """
        After deduplication, filter results to keep only those necessary to answer the query.
        Uses an LLM to evaluate relevance and importance of each result and rank them accordingly.
        """
        try:
            # Get the last message which should contain the fused search results
            if not state["messages"] or len(state["messages"]) < 1:
                logger.warning("No messages to filter relevance")
                return state

            last_message = state["messages"][-1].content
            original_query = state["original_query"]

            # Extract the individual results from the formatted message
            results = []
            current_result = None

            for line in last_message.split('\n'):
                if line.startswith('Result ') and ': ' in line:
                    # If we were building a previous result, add it to results
                    if current_result:
                        results.append(current_result)
                    # Start a new result
                    result_id = line.split(':', 1)[0].strip()
                    source = line.split(':', 1)[1].split('(', 1)[0].strip()
                    current_result = {
                        "id": result_id,
                        "source": source,
                        "content": line + '\n'
                    }
                elif current_result:
                    current_result["content"] += line + '\n'

            # Add the last result if it exists
            if current_result:
                results.append(current_result)

            # If we couldn't parse results, return the original state
            if not results:
                logger.warning("Could not parse results from last message")
                return state

            logger.info(f"Extracted {len(results)} results for relevance filtering")

            # For very few results (3 or fewer), no need to filter
            if len(results) <= 3:
                logger.info("Too few results to filter, keeping all")
                return state

            # Use LLM to evaluate the relevance of each result to the query
            relevance_prompt = f"""
    You are an expert code analyst helping filter search results for code analysis.

    Original query: {original_query}

    I have {len(results)} code search results. For each result, evaluate its relevance and 
    necessity for answering the query on a scale of 0-10:
    - 10: Essential, directly answers the query
    - 7-9: Very relevant, provides important context
    - 4-6: Somewhat relevant, provides supplementary information
    - 0-3: Not relevant or redundant

    For each result, respond with ONLY a number (0-10) followed by a one-sentence explanation.
    Use EXACTLY this format for each result, one per line:
    RESULT #: SCORE - EXPLANATION

    For example:
    RESULT 1: 8 - Contains the main implementation that answers the query.
    RESULT 2: 3 - Tangentially related but not necessary for answering.

    Here are the results to evaluate:

    """
            # Add each result with a separator to make it clear
            for i, result in enumerate(results):
                # Truncate very long results to avoid token limits
                content = result["content"]
                if len(content) > 1500:
                    content = content[:1500] + "... [content truncated]"
                relevance_prompt += f"\n--- RESULT {i + 1} ---\n{content}\n--- END RESULT {i + 1} ---\n"

            logger.info("Sending results to LLM for relevance evaluation")
            relevance_response = self.llm.invoke(relevance_prompt)
            logger.info(f"LLM relevance response: {relevance_response.content}")

            # Parse the response to get relevance scores
            scored_results = []

            # Multiple regex patterns to catch different formats
            patterns = [
                r'RESULT\s+(\d+):\s*(\d+(?:\.\d+)?)\s*-\s*(.*)',  # RESULT #: SCORE - EXPLANATION
                r'Result\s+(\d+):\s*(\d+(?:\.\d+)?)\s*-\s*(.*)',  # Result #: SCORE - EXPLANATION
                r'\[?(\d+)\]?:\s*(\d+(?:\.\d+)?)\s*-\s*(.*)',  # [#]: SCORE - EXPLANATION or #: SCORE - EXPLANATION
                r'(\d+)[\.:\)]\s*(\d+(?:\.\d+)?)\s*-\s*(.*)'  # #. SCORE - EXPLANATION or #: SCORE - EXPLANATION
            ]

            # Try to parse results with any of the patterns
            found_scores = False
            for pattern in patterns:
                score_pattern = re.compile(pattern, re.IGNORECASE)
                matches = score_pattern.findall(relevance_response.content)

                if matches:
                    found_scores = True
                    logger.info(f"Found {len(matches)} scores using pattern: {pattern}")

                    for match in matches:
                        try:
                            result_id = int(match[0]) - 1  # Convert to 0-based index
                            score = float(match[1])
                            explanation = match[2].strip()

                            if 0 <= result_id < len(results):
                                scored_results.append({
                                    "original_id": result_id,
                                    "result": results[result_id],
                                    "score": score,
                                    "explanation": explanation
                                })
                                logger.info(f"Scored Result {result_id + 1}: {score}/10 - {explanation}")
                            else:
                                logger.warning(f"Invalid result ID {result_id + 1} in relevance scoring")
                        except (ValueError, IndexError) as e:
                            logger.error(f"Error parsing relevance score: {e}")

                    # If we found scores with this pattern, no need to try others
                    break

            # If structured approach fails, attempt to extract scores line by line
            if not found_scores:
                logger.warning("Could not parse scores using regex patterns, trying line-by-line")
                for line in relevance_response.content.strip().split('\n'):
                    # Try to find lines with result numbers and scores
                    if 'result' in line.lower() and ':' in line and '-' in line:
                        try:
                            # Extract result number
                            result_part = line.lower().split('result')[1].split(':')[0].strip()
                            result_id = int(''.join(filter(str.isdigit, result_part))) - 1

                            # Extract score
                            score_part = line.split(':')[1].split('-')[0].strip()
                            score = float(''.join(filter(lambda x: x.isdigit() or x == '.', score_part)))

                            # Extract explanation
                            explanation = line.split('-', 1)[1].strip() if '-' in line else ""

                            if 0 <= result_id < len(results):
                                scored_results.append({
                                    "original_id": result_id,
                                    "result": results[result_id],
                                    "score": score,
                                    "explanation": explanation
                                })
                                logger.info(f"Scored Result {result_id + 1}: {score}/10 - {explanation}")
                                found_scores = True
                            else:
                                logger.warning(f"Invalid result ID {result_id + 1} in relevance scoring")
                        except (ValueError, IndexError) as e:
                            logger.error(f"Error parsing line '{line}': {e}")

            # If we still couldn't parse any scores, use a backup approach
            if not scored_results:
                logger.warning("Could not parse relevance scores using any method, using fallback approach")
                # Assign decreasing scores based on original order
                for i, result in enumerate(results):
                    score = max(10 - i, 3)  # Score from 10 down to 3
                    scored_results.append({
                        "original_id": i,
                        "result": result,
                        "score": score,
                        "explanation": "Score assigned by fallback method"
                    })

                logger.info("Applied fallback scoring to all results")

            # Sort by relevance score (descending)
            scored_results.sort(key=lambda x: x["score"], reverse=True)

            # Keep only results with score >= 4, or at least top 3 results if all scores are low
            filtered_results = [r for r in scored_results if r["score"] >= 4]
            if len(filtered_results) < 3 and scored_results:
                filtered_results = scored_results[:min(3, len(scored_results))]

            logger.info(f"Filtered to {len(filtered_results)} relevant results from {len(results)} total")

            # Reformat the results message with only the relevant results, ordered by relevance
            new_message = "Filtered Search Results (ordered by relevance):\n\n"

            for i, scored in enumerate(filtered_results):
                result = scored["result"]
                # Adjust the result ID to reflect new ordering
                old_header = result["content"].split('\n', 1)[0]
                new_header = f"Result {i + 1}: {result['source']} (relevance: {scored['score']:.1f}/10)"

                # Add explanation if available
                if scored["explanation"]:
                    new_header += f" - {scored['explanation']}"

                # Replace old header with new header
                new_content = result["content"].replace(old_header, new_header, 1)
                new_message += new_content + "\n\n"

            # Add a summary of the filtering
            new_message += f"\nRelevance Filtering Summary:\n"
            new_message += f"- Original results: {len(results)}\n"
            new_message += f"- Kept results: {len(filtered_results)}\n"
            new_message += f"- Filtered out: {len(results) - len(filtered_results)}\n"

            # Create a new state with the filtered message
            new_state = state.copy()
            new_state["messages"] = state["messages"][:-1] + [AIMessage(content=new_message)]
            return new_state

        except Exception as e:
            logger.error(f"Error filtering relevant results: {e}", exc_info=True)
            # On error, just return the original state
            return state

    def _should_continue(self, state: AgentState) -> Union[
        Literal["initial"], Literal["refine_response"], Literal["error_fallback"]]:
        """
        Determines if the agent should continue iterating or finalize response.
        Now doesn't modify the state - only makes decisions.
        """
        # Safety check - default to refine_response for any unexpected state
        if not isinstance(state, dict):
            logger.error("Invalid state object received")
            return "refine_response"

        # Make sure all required fields exist
        required_fields = ["start_time", "iteration_count", "error_count", "original_query", "messages"]
        for field in required_fields:
            if field not in state:
                logger.error(f"State missing required field: {field}")
                return "refine_response"

        # Check for timeout first
        try:
            elapsed_time = time.time() - state["start_time"]
            if elapsed_time > self.timeout_seconds:
                logger.warning(f"Timeout reached after {elapsed_time:.2f} seconds, forcing refine_response")
                return "refine_response"
        except Exception as e:
            logger.error(f"Error checking timeout: {e}")
            return "refine_response"

        # Check iteration count - this is the most important check for preventing infinite recursion
        try:
            if state["iteration_count"] >= 3:
                logger.warning("Reached maximum iteration count (3), forcing refine_response")
                return "refine_response"
        except Exception as e:
            logger.error(f"Error checking iteration count: {e}")
            return "refine_response"

        # Check error count
        try:
            if state["error_count"] >= 2:
                logger.warning(f"Error threshold reached ({state['error_count']}), going to error_fallback")
                return "error_fallback"
        except Exception as e:
            logger.error(f"Error checking error count: {e}")
            return "refine_response"

        # Content evaluation - only if we pass the safety checks above
        try:
            query = state["original_query"]
            # Safely check if we have messages to evaluate
            if not state["messages"] or len(state["messages"]) < 2:
                return "initial"

            last_message = state["messages"][-1].content

            # Always default to refine_response if the content is too long
            # This prevents the LLM from evaluating large contexts that might cause timeouts
            if len(last_message) > 10000:
                logger.warning("Last message too long, defaulting to refine_response")
                return "refine_response"

            eval_prompt = f"""
You are an expert evaluator. Assess the following answer for completeness and correctness regarding the codebase query from the user.

Criteria:
- Does the answer answer the query in a clear way?
- Does the answer include relevant code snippets, if needed?
- Or does it identify any missing context or details?

Respond with exactly one word:
- 'initial' if additional search or details are needed to answer the question, or 
- 'refine_response' if the question is answered to a good enough degree.

Query:
{query}

Answer to evaluate:
{last_message}

If uncertain, respond with 'refine_response'.
"""
            evaluation_response = self.llm.invoke(eval_prompt)
            decision = evaluation_response.content.strip().lower()

            # Only accepting very specific responses now
            if decision == "initial" and state["iteration_count"] < 2:
                return "initial"
            else:
                # Any other response defaults to refine_response
                return "refine_response"

        except Exception as e:
            logger.error(f"Error in evaluation: {e}")
            return "refine_response"  # Default to finishing in case of evaluation errors

    def _error_fallback(self, state: AgentState) -> AgentState:
        """
        Provides a fallback response when too many errors occur.
        """
        query = state["original_query"]
        fallback_prompt = f"""
You are a helpful assistant responding to a query about code. Unfortunately, there were issues accessing the code database.

Based on general knowledge, provide a helpful response to this query about code:
{query}

Please acknowledge that you weren't able to search the specific codebase and are responding with general information.
"""
        response = self.llm.invoke(fallback_prompt)
        new_state = state.copy()
        new_state["messages"] = [AIMessage(content=response.content)]
        return new_state

    def _initial_response(self, state: AgentState) -> AgentState:
        query = state["original_query"]
        previous_answer = state["messages"][1].content if len(state["messages"]) > 1 else None

        try:
            if previous_answer:
                prompt = f"""
You are a senior software engineer with deep knowledge of the codebase stored in a knowledge graph with the following schema:
{SCHEMA_INFO}

Given the query:
{query}

The previous answer was insufficient:
{previous_answer}

Please analyze the query and list, in bullet points, the specific aspects or details that are missing or need further investigation to provide a comprehensive answer.
"""
            else:
                prompt = f"""
You are a senior software engineer with deep knowledge of the codebase stored in a knowledge graph with the following schema:
{SCHEMA_INFO}

Analyze the following query:
{query}

Provide an outline in bullet points of the key aspects of the code that need to be examined to answer this query comprehensively.
"""
            response = self.llm.invoke(prompt)

            # Create a new state instead of modifying the old one
            new_state = state.copy()
            new_state["messages"] = state["messages"] + [AIMessage(content=response.content)]
            new_state["iteration_count"] += 1
            return new_state

        except Exception as e:
            logger.error(f"Error in initial response: {e}")
            new_state = state.copy()
            new_state["error_count"] += 1
            new_state["messages"] = state["messages"] + [AIMessage(content="Error analyzing query, retrying...")]
            return new_state

    def _cypher_search(self, state: AgentState) -> AgentState:
        try:
            initial_query = state["original_query"]
            if len(state["messages"]) > 1:
                last_message = state["messages"][-1].content.lower()
                missing_aspects = [
                    line.strip('- ').strip()
                    for line in last_message.split('\n')
                    if line.strip() and (
                            'missing' in line.lower() or 'could be improved' in line.lower() or 'need to' in line.lower())
                ]
                enhanced_query = f"{initial_query} Additionally, find details on: {', '.join(missing_aspects)}" if missing_aspects else initial_query
            else:
                enhanced_query = initial_query

            results = self.cypher_engine.search(enhanced_query)

            # Deduplicate results from Cypher search
            deduplicated_results = []
            seen_content_hashes = set()

            for result in results:
                # Create a hash based on content to identify duplicates
                # Skip empty or None content
                if not result.content:
                    continue

                # Use hash of content for deduplication
                content_hash = hash(result.content)

                if content_hash not in seen_content_hashes:
                    seen_content_hashes.add(content_hash)
                    deduplicated_results.append(result)
                    logger.info(f"Keeping unique Cypher result: {result.source}")
                else:
                    logger.info(f"Removing duplicate Cypher result: {result.source}")

            logger.info(
                f"Deduplicated Cypher results: {len(deduplicated_results)} unique items from {len(results)} total")

            # Create a new state instead of modifying the old one
            new_state = state.copy()
            new_state["search_results"] = state["search_results"] + [
                {"type": "cypher", "data": r.to_dict()} for r in deduplicated_results
            ]
            return new_state

        except Exception as e:
            logger.error(f"Error in cypher search: {e}")
            new_state = state.copy()
            new_state["error_count"] += 1
            new_state["search_results"] = state["search_results"] + [{
                "type": "cypher_error",
                "data": {"source": "error", "content": f"Error during cypher search: {str(e)}"}
            }]
            return new_state

    def _vector_search_and_enrich(self, state: AgentState) -> AgentState:
        try:
            initial_query = state["original_query"]
            if not initial_query.strip():
                logger.warning("Empty query received in vector search")
                # Don't modify the state in case of empty query
                return state

            if len(state["messages"]) > 1:
                last_message = state["messages"][-1].content.lower()
                missing_aspects = [
                    line.strip('- ').strip()
                    for line in last_message.split('\n')
                    if line.strip() and (
                            'missing' in line.lower() or 'could be improved' in line.lower() or 'need to' in line.lower())
                ]
                enhanced_query = f"{initial_query} Additionally, find details on: {', '.join(missing_aspects)}" if missing_aspects else initial_query
            else:
                enhanced_query = initial_query

            if not enhanced_query.strip():
                logger.warning("Empty enhanced query generated")
                enhanced_query = initial_query

            logger.info(f"Executing vector search with query: {enhanced_query}")

            try:
                query_embedding = get_embeddings_openai([enhanced_query])[0]
            except Exception as e:
                logger.error(f"Failed to get embeddings: {e}")
                new_state = state.copy()
                new_state["error_count"] += 1
                return new_state

            # Safely access Pinecone
            try:
                pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY", ""))
                index = pc.Index("codegraph-code")

                # Remove any top_k limit to get all relevant results
                results = index.query(
                    vector=query_embedding,
                    top_k=20,  # Increased from 5 to 20 to get more results before deduplication
                    include_metadata=True
                )

                logger.info(f"Vector search returned {len(results.matches)} results")

                file_paths = [match.metadata.get("file_path") for match in results.matches if
                              match.metadata.get("file_path")]

                if not file_paths:
                    logger.warning("No valid file paths found in vector search results")
                    new_state = state.copy()
                    new_state["search_results"] = state["search_results"] + [{
                        "type": "vector",
                        "data": {
                            "source": "no_results",
                            "content": "No relevant code found for the query.",
                            "metadata": {"query": enhanced_query}
                        }
                    }]
                    return new_state

            except Exception as e:
                logger.error(f"Pinecone search failed: {e}")
                new_state = state.copy()
                new_state["error_count"] += 1
                new_state["search_results"] = state["search_results"] + [{
                    "type": "vector_error",
                    "data": {"source": "error", "content": f"Vector search error: {str(e)}"}
                }]
                return new_state

            # Safely access Neo4j
            cypher_query = """
            MATCH (m:MODULE)
            WHERE m.file_path IN $file_paths
            OPTIONAL MATCH (m)-[:CONTAINS]->(symbol)
            RETURN m.file_path as file_path,
                   m.code as code,
                   m.documentation as documentation,
                   COLLECT(DISTINCT {
                       type: CASE 
                           WHEN 'CLASS' IN LABELS(symbol) THEN 'class'
                           WHEN 'FUNCTION' IN LABELS(symbol) THEN 'function'
                           WHEN 'METHOD' IN LABELS(symbol) THEN 'method'
                           ELSE null
                       END,
                       name: symbol.name,
                       code: symbol.code
                   }) as symbols
            """

            try:
                driver = GraphDatabase.driver(
                    NEO4J_URI,
                    auth=(NEO4J_USER, NEO4J_PASSWORD)
                )

                enriched_results = []

                with driver.session() as session:
                    kg_results = list(session.run(cypher_query, {"file_paths": file_paths}))

                relevance_prompt = f"""
    You are an expert code analyst. Evaluate the following file information for its relevance to the query.

    Criteria:
    - Does the file's code directly relate to the query?
    - Does it contain implementation details that would help answer the query?
    - Are the symbols (classes/functions/methods) relevant?
    - Is it a core file for the functionality requested?

    Query: {enhanced_query}

    For the file information provided below, respond with a single line containing only a float between 0 and 1:
    1.0 = Highly relevant, essential for answering the query.
    0.0 = Not relevant at all.

    File information:
    """
                for kg_result in kg_results:
                    try:
                        file_path = kg_result["file_path"]
                        code = kg_result["code"] or ""
                        documentation = kg_result["documentation"] or ""
                        symbols = kg_result["symbols"] or []

                        vector_score = next(
                            (match.score for match in results.matches
                             if match.metadata.get("file_path") == file_path),
                            0.0
                        )

                        context = f"""
    File: {file_path}

    Documentation:
    {documentation}

    Code:
    {code}

    Symbols:
    {', '.join(f"{s['type']}: {s['name']}" for s in symbols if s['type'])}
    """
                        logger.info(f"Evaluating relevance of {file_path}")
                        response = self.llm.invoke(relevance_prompt + context)

                        # Improved regex to extract float with validation
                        score_text = response.content.strip()
                        match_float = re.search(r"^(?:Rating: )?([0-9]*\.?[0-9]+)$", score_text)
                        if match_float:
                            try:
                                relevance_score = float(match_float.group(1))
                                # Validate the range
                                if relevance_score < 0 or relevance_score > 1:
                                    logger.warning(f"Score out of range: {relevance_score}, clamping")
                                    relevance_score = max(0.0, min(1.0, relevance_score))
                            except ValueError:
                                logger.warning(f"Could not convert to float: {match_float.group(1)}")
                                relevance_score = vector_score  # Fallback to vector score
                        else:
                            logger.warning(f"Could not parse relevance score from: '{score_text}', using vector score")
                            relevance_score = vector_score

                        logger.info(f"File {file_path} received relevance score: {relevance_score}")

                        # Only keep relevance threshold - but lowered to 0.1 to be more inclusive
                        if relevance_score > 0.1:
                            enriched_results.append({
                                "type": "vector",
                                "data": {
                                    "source": file_path,
                                    "content": f"Documentation: {documentation}\n\nCode: {code}",
                                    "metadata": {
                                        "file_path": file_path,
                                        "symbols": symbols,
                                        "relevance_score": relevance_score
                                    }
                                }
                            })
                    except Exception as e:
                        logger.error(f"Error processing file {file_path}: {e}")
                        continue

                # Deduplicate results based on content hash
                deduplicated_results = []
                seen_content_hashes = set()

                for result in enriched_results:
                    if not result["data"]["content"]:
                        continue

                    content_hash = hash(result["data"]["content"])

                    if content_hash not in seen_content_hashes:
                        seen_content_hashes.add(content_hash)
                        deduplicated_results.append(result)
                        logger.info(f"Keeping unique vector result: {result['data']['source']}")
                    else:
                        logger.info(f"Removing duplicate vector result: {result['data']['source']}")

                logger.info(
                    f"Deduplicated vector results: {len(deduplicated_results)} unique items from {len(enriched_results)} total")

                # Sort by relevance
                deduplicated_results.sort(key=lambda x: x["data"]["metadata"]["relevance_score"], reverse=True)

                logger.info(f"Search and enrichment complete. Keeping {len(deduplicated_results)} relevant results")

                new_state = state.copy()
                new_state["search_results"] = state["search_results"] + deduplicated_results

                # Add a fallback if no results
                if not deduplicated_results:
                    new_state["search_results"].append({
                        "type": "vector",
                        "data": {
                            "source": "no_results",
                            "content": "No relevant code found for the query.",
                            "metadata": {"query": enhanced_query}
                        }
                    })

                return new_state

            except Exception as e:
                logger.error(f"Neo4j query failed: {e}")
                new_state = state.copy()
                new_state["error_count"] += 1
                new_state["search_results"] = state["search_results"] + [{
                    "type": "vector_error",
                    "data": {"source": "error", "content": f"Error enriching results: {str(e)}"}
                }]
                return new_state

            finally:
                try:
                    if 'driver' in locals():
                        driver.close()
                except Exception:
                    pass

        except Exception as e:
            logger.error(f"Vector search and enrichment failed: {str(e)}", exc_info=True)
            new_state = state.copy()
            new_state["error_count"] += 1
            new_state["search_results"] = state["search_results"] + [{
                "type": "vector_error",
                "data": {"source": "error", "content": f"General vector search error: {str(e)}"}
            }]
            return new_state

    def _process_results(self, state: AgentState) -> AgentState:
        """
        Process search results from all search engines and combine them intelligently.
        Uses result fusion to prioritize the most relevant results.
        """
        try:
            search_results = state["search_results"]

            # Check if we have any results to process
            if not search_results:
                logger.warning("No search results to process")
                new_state = state.copy()
                new_state["messages"] = state["messages"] + [
                    AIMessage(content="No relevant information found in the codebase.")]
                return new_state

            # Group results by search type
            grouped_results = {
                "bm25": [r["data"] for r in search_results if r["type"] == "bm25"],
                "vector": [r["data"] for r in search_results if r["type"] == "vector"],
                "cypher": [r["data"] for r in search_results if r["type"] == "cypher"],
                "errors": [r["data"] for r in search_results if "error" in r["type"]]
            }

            # Initialize the result fusion mechanism
            fusion = ResultFusion()

            # Fuse the results from different search engines
            fused_results = fusion.fuse_results(grouped_results)

            # Format the combined results for presentation
            formatted_results = fusion.format_results(fused_results,
                                                      max_results=15)  # Increased max_results to give relevance filter more to work with

            # Process errors if any
            errors_str = ""
            if grouped_results["errors"]:
                errors_str = "\n\nSearch Errors (for reference):\n" + "\n".join([
                    f"- {r.get('content', 'Unknown error')}"
                    for r in grouped_results["errors"]
                ])

            summary = f"Deduplicated Search Results:\n\n{formatted_results}{errors_str}"

            # Add search statistics
            stats = f"\n\nSearch Statistics:\n"
            stats += f"- BM25 Results: {len(grouped_results['bm25'])}\n"
            stats += f"- Vector Results: {len(grouped_results['vector'])}\n"
            stats += f"- Cypher Results: {len(grouped_results['cypher'])}\n"
            stats += f"- Total Unique Results after Deduplication: {len(fused_results)}\n"
            stats += f"- These results will be further filtered based on relevance to your query.\n"

            summary += stats

            # Create a new state with updated messages
            new_state = state.copy()
            new_state["messages"] = state["messages"] + [AIMessage(content=summary)]
            # Clear search results after processing to avoid duplicates
            new_state["search_results"] = []
            return new_state

        except Exception as e:
            logger.error(f"Error processing results: {e}")
            new_state = state.copy()
            new_state["error_count"] += 1
            new_state["messages"] = state["messages"] + [
                AIMessage(content=f"Error processing search results: {str(e)}")]
            # Clear search results to avoid processing them again
            new_state["search_results"] = []
            return new_state

    def _refine_response(self, state: AgentState) -> AgentState:
        trimmed_state = trim_state(state)  # Use the trimmed state for refining

        try:
            query = trimmed_state["original_query"]
            messages = trimmed_state["messages"]

            # Find the most recent AI message for context
            ai_messages = [m for m in messages if isinstance(m, AIMessage)]
            context = ai_messages[-1].content if ai_messages else "No previous response available."

            refinement_prompt = f"""
Extract and refine the comprehensive answer about the codebase from the previous response.
Remove all self-reflection, commentary, or evaluation details. Only keep information that helps answer the user query: {query}
Return only the answer to the user query formatted in markdown format.

Previous response:
{context}
"""
            response = self.llm.invoke(refinement_prompt)

            # Create a new state with the refined response
            new_state = state.copy()
            new_state["messages"] = [HumanMessage(content=query), AIMessage(content=response.content)]
            return new_state

        except Exception as e:
            logger.error(f"Error refining response: {e}")
            new_state = state.copy()
            # Use the latest AI message if available, otherwise create a generic response
            ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
            if ai_messages:
                content = ai_messages[-1].content
            else:
                content = f"Error refining response: {str(e)}. Please try a more specific query."

            new_state["messages"] = [HumanMessage(content=query), AIMessage(content=content)]
            return new_state

    def _generate_response(self, state: AgentState) -> AgentState:
        trimmed_state = trim_state(state)  # Use the trimmed state for generating response

        try:
            messages = trimmed_state["messages"]
            original_query = trimmed_state["original_query"]

            # Get the last message which contains the filtered results
            context = messages[-1].content if len(messages) > 1 else ""

            reflection_prompt = f"""
    You are an expert code analyst responding to a query about a codebase. You have to answer a query and you are provided a bunch of code and documentation as context that contains answer to the query.

    Original Query: {original_query}

    Based on the context below, provide a comprehensive answer that directly addresses the query.

    Filtered Search Results:
    {context}
    """
            response = self.llm.invoke(reflection_prompt)

            # Create a new state with the response message
            new_state = state.copy()
            new_state["messages"] = state["messages"] + [AIMessage(content=response.content)]
            return new_state

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            new_state = state.copy()
            new_state["error_count"] += 1
            new_state["messages"] = state["messages"] + [
                AIMessage(content=f"Error generating comprehensive response: {str(e)}")]
            return new_state

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(AgentState)

        # Add all nodes
        builder.add_node("initial", self._initial_response)
        builder.add_node("cypher_search", self._cypher_search)
        builder.add_node("vector_search_and_enrich", self._vector_search_and_enrich)
        builder.add_node("bm25_search", self._bm25_search)  # Add new BM25 search node
        builder.add_node("process_results", self._process_results)
        builder.add_node("filter_relevant_results", self._filter_relevant_results)  # Add new relevance filter
        builder.add_node("generate_response", self._generate_response)
        builder.add_node("refine_response", self._refine_response)
        builder.add_node("error_fallback", self._error_fallback)

        # Start node connects to initial analysis
        builder.add_edge(START, "initial")

        # Connect initial to all search methods in parallel
        builder.add_edge("initial", "cypher_search")
        builder.add_edge("initial", "vector_search_and_enrich")
        builder.add_edge("initial", "bm25_search")  # Add edge to BM25 search

        # All search methods feed into process_results
        builder.add_edge("cypher_search", "process_results")
        builder.add_edge("vector_search_and_enrich", "process_results")
        builder.add_edge("bm25_search", "process_results")  # Add edge from BM25 search

        # Process results leads to relevance filtering
        builder.add_edge("process_results", "filter_relevant_results")

        # Filtered results lead to generating response
        builder.add_edge("filter_relevant_results", "generate_response")

        # Conditional edges for generate_response with safety guarantees
        builder.add_conditional_edges(
            "generate_response",
            self._should_continue,
            {
                "initial": "initial",
                "refine_response": "refine_response",
                "error_fallback": "error_fallback"
            }
        )

        # Final nodes connect to END
        builder.add_edge("refine_response", END)
        builder.add_edge("error_fallback", END)

        return builder.compile()

    def analyze(self, query: str) -> str:
        try:
            if not query.strip():
                return "Empty query received. Please provide a valid question about the codebase."

            # Preliminary check to see if the query is codebase related
            relevance_check_prompt = f"""
You are an expert codebase analyst.
Determine if the following query is related to a codebase. If it includes any technical terms that could possibly relate to a codebase then it is most likely a question about codebase.
Answer with only one word: 'related' if it is, or 'unrelated' if it is not. If unclear, just answer with 'related'.

Query: {query}
"""
            relevance_response = self.llm.invoke(relevance_check_prompt)
            if "unrelated" in relevance_response.content.lower():
                quick_prompt = f"You are a helpful assistant. {query}"
                quick_response = self.llm.invoke(quick_prompt)
                return quick_response.content

            # Initialize the state with proper values for all fields
            initial_state = {
                "messages": [HumanMessage(content=query)],
                "search_results": [],
                "original_query": query,
                "iteration_count": 0,
                "error_count": 0,
                "start_time": time.time()
            }

            # Set explicit recursion limit to prevent infinite loops
            # Use invoke instead of stream to set the recursion_limit
            try:
                # First try with standard execution
                final_state = self.graph.invoke(
                    initial_state,
                    {"recursion_limit": 10}  # Explicit limit to prevent infinite recursion
                )

                if not final_state or not final_state["messages"]:
                    return "Failed to process query. Please try again with a more specific question."

                # Return the last message from the final state
                return final_state["messages"][-1].content

            except Exception as inner_e:
                logger.error(f"Graph execution failed: {inner_e}. Falling back to direct LLM response.")

                # If the graph execution fails, fall back to a direct LLM response
                fallback_prompt = f"""
You are a helpful assistant responding to a technical question about a codebase.
Please provide a general answer based on your knowledge:

Query: {query}

Note: I'm providing a general response as I couldn't access the specific codebase details.
"""
                fallback_response = self.llm.invoke(fallback_prompt)
                return fallback_response.content

        except Exception as e:
            logger.error(f"Error in analyze method: {str(e)}", exc_info=True)
            return f"An error occurred while analyzing your query: {str(e)}. Please try again with a more specific question about the codebase."


_bot: Optional[ReflectionBot] = None


def get_bot() -> ReflectionBot:
    """Get or create the global ReflectionBot instance."""
    global _bot
    if _bot is None:
        _bot = ReflectionBot()
    return _bot