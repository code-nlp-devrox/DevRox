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

# Import your KG schema and cypher conversion function
from codegraph.codegraph.config import SCHEMA_INFO, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.text_to_cypher import text_to_cypher

from pinecone import Pinecone, ServerlessSpec
from neo4j import GraphDatabase
from openai import OpenAI
from .result_fusion import ResultFusion
from .search_engines import CypherSearchEngine, CodeVectorSearchEngine, BM25SearchEngine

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

class ReflectionBot:
    def __init__(
            self,
            model_name: str = "claude-3-5-sonnet-20240620",
            temperature: float = 0,
            max_tokens: int = 8000,
            timeout_seconds: int = 30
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