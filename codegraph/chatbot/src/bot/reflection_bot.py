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
            modules = self.engine.search(query, top_k=5)
            results = [
                SearchResult(
                    source=module.get('file_path', 'unknown_file'),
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
        self.timeout_seconds = timeout_seconds
        self.graph = self._build_graph()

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

            # Create a new state instead of modifying the old one
            new_state = state.copy()
            new_state["search_results"] = state["search_results"] + [{"type": "cypher", "data": r.to_dict()} for r in
                                                                     results]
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

                results = index.query(
                    vector=query_embedding,
                    top_k=5,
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
                            "file_path": "no_results",
                            "content": "No relevant files found.",
                            "relevance_score": 0.0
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

                        # Only keep highly relevant results
                        if relevance_score > 0.2:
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

                # Sort by relevance and limit to top results
                enriched_results.sort(key=lambda x: x["data"]["metadata"]["relevance_score"], reverse=True)
                enriched_results = enriched_results[:5]  # Limit to top 5 most relevant

                logger.info(f"Search and enrichment complete. Keeping {len(enriched_results)} relevant results")

                new_state = state.copy()
                new_state["search_results"] = state["search_results"] + enriched_results

                # Add a fallback if no results
                if not enriched_results:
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
        try:
            search_results = state["search_results"]

            # Check if we have any results to process
            if not search_results:
                logger.warning("No search results to process")
                new_state = state.copy()
                new_state["messages"] = state["messages"] + [
                    AIMessage(content="No relevant information found in the codebase.")]
                return new_state

            grouped_results = {
                "cypher_results": [r["data"] for r in search_results if r["type"] == "cypher"],
                "vector_results": [r["data"] for r in search_results if r["type"] == "vector"],
                "errors": [r["data"] for r in search_results if "error" in r["type"]]
            }

            # Process Cypher results
            cypher_results_str = ""
            if grouped_results["cypher_results"]:
                cypher_results_str = "From Cypher Search:\n" + "\n\n".join([
                    f"Source: {r.get('source', 'Unknown')}\n{r.get('content', 'No content')}"
                    for r in grouped_results["cypher_results"]
                ])

            # Process Vector results
            vector_results_str = ""
            if grouped_results["vector_results"]:
                vector_results_str = "From Vector Search:\n" + "\n\n".join([
                    f"File: {r.get('source', 'Unknown')}\n{r.get('content', 'No content')}"
                    for r in grouped_results["vector_results"]
                ])

            # Process errors if any
            errors_str = ""
            if grouped_results["errors"]:
                errors_str = "Search Errors (for reference):\n" + "\n".join([
                    f"- {r.get('content', 'Unknown error')}"
                    for r in grouped_results["errors"]
                ])

            # Combine all results
            summary_parts = []
            if cypher_results_str:
                summary_parts.append(cypher_results_str)
            if vector_results_str:
                summary_parts.append(vector_results_str)
            if errors_str:
                summary_parts.append(errors_str)

            summary = "Search Results:\n\n" + "\n\n".join(summary_parts)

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

    def _generate_response(self, state: AgentState) -> AgentState:
        trimmed_state = trim_state(state)  # Use the trimmed state for generating response

        try:
            messages = trimmed_state["messages"]
            context = "\n".join(m.content for m in messages if m)
            reflection_prompt = f"""
Based on the initial analysis and gathered search results, provide a comprehensive answer regarding the codebase.

**Comprehensive Answer:**
- Include a detailed explanation of the code structure.
- Reference specific code modules and symbols.
- Describe interactions between different components.
- Highlight important implementation notes.

**Self-Reflection:**
- Identify any gaps in the answer.
- Indicate if further search is necessary.

Format your answer using markdown with clear headers for each section.

Context:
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
Return only the answer to the user query formatted in markdown with clear sections and inline code references.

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

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(AgentState)

        # Add all nodes
        builder.add_node("initial", self._initial_response)
        builder.add_node("cypher_search", self._cypher_search)
        builder.add_node("vector_search_and_enrich", self._vector_search_and_enrich)
        builder.add_node("process_results", self._process_results)
        builder.add_node("generate_response", self._generate_response)
        builder.add_node("refine_response", self._refine_response)
        builder.add_node("error_fallback", self._error_fallback)

        # Define custom routing functions that implement forced termination
        def initial_router(state: AgentState) -> str:
            """Route from initial node with safety checks"""
            if state["iteration_count"] >= 3:
                return "refine_response"
            if state["error_count"] >= 2:
                return "error_fallback"
            return "cypher_search"  # Normal flow

        # Start node connects to initial analysis
        builder.add_edge(START, "initial")

        # Connect initial to both search methods in parallel
        builder.add_edge("initial", "cypher_search")
        builder.add_edge("initial", "vector_search_and_enrich")

        # Both search methods feed into process_results
        builder.add_edge("cypher_search", "process_results")
        builder.add_edge("vector_search_and_enrich", "process_results")

        # Process results leads to generating response
        builder.add_edge("process_results", "generate_response")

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