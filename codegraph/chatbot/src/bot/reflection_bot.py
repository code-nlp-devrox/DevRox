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
from codegraph.codegraph.config import SCHEMA_INFO, JS_TS_SCHEMA_INFO, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, get_openai_llm, get_schema_info, get_llm, get_provider_llm
from codegraph.codegraph.text_to_cypher import text_to_cypher
from codegraph.chatbot.vector_index import get_embeddings

from pinecone import Pinecone, ServerlessSpec
from neo4j import GraphDatabase
from .result_fusion import ResultFusion
from .search_engines import CypherSearchEngine, CodeVectorSearchEngine, BM25SearchEngine
import dotenv

# Shared Neo4j connection helper
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

dotenv.load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def keep_first_nonempty_str(a: str, b: str) -> str:
    """Custom merge function that keeps the first non-empty string."""
    return a if a.strip() else b


def add_with_limit(a: List[Any], b: List[Any], limit: int = 10) -> List[Any]:
    """Custom merge function that adds two lists but keeps only up to limit items."""
    result = a + b
    return result[-limit:] if len(result) > limit else result


def max_int(a: int, b: int) -> int:
    """Merge reducer that keeps the larger of two integers.

    This is useful for counters that are incremented once per *logical* iteration
    but appear in multiple parallel branches of the graph. Using addition would
    over-count (one per branch). Taking the maximum preserves the real
    iteration number regardless of the fan-out width.
    """
    return a if a >= b else b


class AgentState(TypedDict):
    """State type for the graph."""
    messages: Annotated[List[BaseMessage], operator.add]
    search_results: Annotated[List[Dict[str, Any]], operator.add]
    original_query: Annotated[str, keep_first_nonempty_str]  # Store the original query using custom merge function
    iteration_count: Annotated[int, max_int]  # Track number of outer iterations. We use `max_int` so parallel branches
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
            temperature: float = 0,
            max_tokens: int = 8000,
            timeout_seconds: int = 30
    ):
        self.big_llm = get_provider_llm(use_large_model=True)
        self.small_llm = get_provider_llm(use_large_model=False)
        self.cypher_engine = CypherSearchEngine(self.small_llm)
        self.vector_engine = CodeVectorSearchEngine()
        self.bm25_engine = BM25SearchEngine()  # Initialize the BM25 search engine
        self.timeout_seconds = timeout_seconds
        self.result_fusion = ResultFusion(small_llm=self.small_llm)  # Initialize ResultFusion with small_llm
        self.graph = self._build_graph()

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
                    # Removed individual result logging
                else:
                    # Removed duplicate result logging
                    pass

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
        Optimizes token usage by chunking large result sets.
        """
        try:
            # Get the last message which should contain the fused search results
            if not state["messages"] or len(state["messages"]) < 1:
                logger.warning("No messages to filter relevance")
                return state

            last_message = state["messages"][-1].content
            
            # Check if already filtered by ResultFusion's LLM-based filtering
            if "LLM decided to keep" in last_message or "llm_decision" in last_message:
                logger.info("Skipping redundant relevance filtering - already filtered by ResultFusion")
                return state
                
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

            # Process result chunks to avoid token limits
            max_chunk_size = 5  # Process at most 5 results at a time
            chunks = [results[i:i+max_chunk_size] for i in range(0, len(results), max_chunk_size)]
            all_scored_results = []
            
            logger.info(f"Processing {len(chunks)} chunks of results")
            
            for chunk_idx, chunk in enumerate(chunks):
                # Prepare a relevance prompt for just this chunk
                relevance_prompt = f"""
You are an expert code analyst helping filter search results for code analysis.

Original query: {original_query}

I have {len(chunk)} code search results. For each result, evaluate its relevance and 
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
                # Add each result in this chunk with a separator
                for i, result in enumerate(chunk):
                    # Truncate very long results more aggressively to avoid token limits
                    content = result["content"]
                    if len(content) > 1000:  # Reduced from 1500
                        content = content[:1000] + "... [content truncated]"
                    relevance_prompt += f"\n--- RESULT {i + 1} ---\n{content}\n--- END RESULT {i + 1} ---\n"

                # Removed chunk processing log
                # Use small LLM to evaluate relevance - this is a high token usage operation
                relevance_response = self.small_llm.invoke(relevance_prompt)
                
                # Parse the response
                scored_chunk = self._parse_relevance_scores(relevance_response.content, chunk)
                all_scored_results.extend(scored_chunk)
            
            # Sort all results by relevance score
            all_scored_results.sort(key=lambda x: x["score"], reverse=True)

            # Keep only results with score >= 4, or at least top 3 results if all scores are low
            filtered_results = [r for r in all_scored_results if r["score"] >= 4]
            if len(filtered_results) < 3 and all_scored_results:
                filtered_results = all_scored_results[:min(3, len(all_scored_results))]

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

    def _parse_relevance_scores(self, response_content, results):
        """Helper method to parse relevance scores from LLM response"""
        scored_results = []
        
        # Multiple regex patterns to catch different formats
        patterns = [
            r'RESULT\s+(\d+):\s*(\d+(?:\.\d+)?)\s*-\s*(.*)',  # RESULT #: SCORE - EXPLANATION
            r'Result\s+(\d+):\s*(\d+(?:\.\d+)?)\s*-\s*(.*)',  # Result #: SCORE - EXPLANATION
            r'\[?(\d+)\]?:\s*(\d+(?:\.\d+)?)\s*-\s*(.*)',     # [#]: SCORE - EXPLANATION or #: SCORE - EXPLANATION
            r'(\d+)[\.:\)]\s*(\d+(?:\.\d+)?)\s*-\s*(.*)'      # #. SCORE - EXPLANATION or #: SCORE - EXPLANATION
        ]

        # Try to parse results with any of the patterns
        found_scores = False
        for pattern in patterns:
            score_pattern = re.compile(pattern, re.IGNORECASE)
            matches = score_pattern.findall(response_content)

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
                            # Removed debug log for each individual score
                        else:
                            logger.warning(f"Invalid result ID {result_id + 1} in relevance scoring")
                    except (ValueError, IndexError) as e:
                        logger.error(f"Error parsing relevance score: {e}")

                # If we found scores with this pattern, no need to try others
                break

        # If structured approach fails, attempt to extract scores line by line
        if not found_scores:
            logger.warning("Could not parse scores using regex patterns, trying line-by-line")
            for line in response_content.strip().split('\n'):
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
                            # Removed debug log for each individual score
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
            
        return scored_results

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

            # (Length-based short-circuit removed – allow evaluator to inspect full message)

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
            evaluation_response = self.small_llm.invoke(eval_prompt)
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
        response = self.small_llm.invoke(fallback_prompt)
        new_state = state.copy()
        new_state["messages"] = [AIMessage(content=response.content)]
        return new_state

    def _initial_response(self, state: AgentState) -> AgentState:
        query = state["original_query"]
        previous_answer = state["messages"][1].content if len(state["messages"]) > 1 else None

        try:
            # Get appropriate schema using the centralized function
            schema_info = get_schema_info()
            
            if previous_answer:
                prompt = f"""
You are a senior software engineer with deep knowledge of the codebase stored in a knowledge graph with the following schema:
{schema_info}

Given the query:
{query}

The previous answer was insufficient:
{previous_answer}

Please analyze the query and list, in bullet points, the specific aspects or details that are missing or need further investigation to provide a comprehensive answer.
"""
            else:
                prompt = f"""
You are a senior software engineer with deep knowledge of the codebase stored in a knowledge graph with the following schema:
{schema_info}

Analyze the following query:
{query}

Provide an outline in bullet points of the key aspects of the code that need to be examined to answer this query comprehensively.
"""
            response = self.small_llm.invoke(prompt)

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
                query_embedding = get_embeddings([enhanced_query])[0]
            except Exception as e:
                logger.error(f"Failed to get embeddings: {e}")
                new_state = state.copy()
                new_state["error_count"] += 1
                return new_state

            # Safely access Pinecone
            try:
                pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY", ""))
                index = pc.Index("codegraph-code")

                # Get vector results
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

            # Build Cypher query to fetch module details for the Pinecone hits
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

            driver = get_neo4j_driver(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

            if driver is None:
                raise RuntimeError("Unable to establish Neo4j connection – check credentials.")

            enriched_results = []

            with driver.session() as session:
                kg_results = list(session.run(cypher_query, {"file_paths": file_paths}))

            # Process the results from Neo4j without LLM-based relevance scoring
            for kg_result in kg_results:
                try:
                    file_path = kg_result["file_path"]
                    code = kg_result["code"] or ""
                    documentation = kg_result["documentation"] or ""
                    symbols = kg_result["symbols"] or []

                    # Get the original vector score from Pinecone
                    vector_score = next(
                        (match.score for match in results.matches
                         if match.metadata.get("file_path") == file_path),
                        0.0
                    )

                    # Include all results without LLM-based relevance filtering
                    enriched_results.append({
                        "type": "vector",
                        "data": {
                            "source": file_path,
                            "content": f"Documentation: {documentation}\n\nCode: {code}",
                            "metadata": {
                                "file_path": file_path,
                                "symbols": symbols,
                                "vector_score": vector_score  # Keep original vector score
                            }
                        }
                    })
                    # Removed individual file logging
                    
                except Exception as e:
                    logger.error(f"Error processing file {file_path}: {e}")
                    continue

            # Deduplicate results based on content hash (keeping this logic)
            deduplicated_results = []
            seen_content_hashes = set()

            for result in enriched_results:
                if not result["data"]["content"]:
                    continue

                content_hash = hash(result["data"]["content"])

                if content_hash not in seen_content_hashes:
                    seen_content_hashes.add(content_hash)
                    deduplicated_results.append(result)
                    # Removed individual result logging
                else:
                    # Removed duplicate result logging
                    pass

            logger.info(
                f"Deduplicated vector results: {len(deduplicated_results)} unique items from {len(enriched_results)} total")

            # Do not sort by relevance - results will be ordered as they came from the vector search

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
            original_query = state["original_query"]  # Get the original query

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

            # Add the original query to help with relevance determination
            grouped_results["original_query"] = original_query

            # Use the result_fusion instance created in __init__
            # Fuse the results from different search engines
            fused_results = self.result_fusion.fuse_results(grouped_results)

            # Format the combined results for presentation
            formatted_results = self.result_fusion.format_results(fused_results,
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
        """
        Refine the results into a final answer, possibly using multiple results and reasoning.
        This is a preparation step before generating the final response.
        Uses small LLM to process and summarize code contexts before the final response generation.
        """
        try:
            query = state["original_query"]
            search_results = state["search_results"]

            # Prepare context including both Cypher and Vector search results
            code_contexts = []
            sources = []
            
            # Group results by type to avoid repetition
            for result in search_results:
                result_type = result.get("type", "unknown")
                result_data = result.get("data", {})
                
                # Skip error results
                if "error" in result_type:
                    continue
                    
                content = result_data.get("content", "")
                source = result_data.get("source", "unknown")
                
                if content and len(content.strip()) > 0:
                    # Avoid duplicates by checking if source is already included
                    if source not in sources:
                        # Truncate very long contents
                        if len(content) > 3000:
                            content = content[:3000] + "... [content truncated]"
                        code_contexts.append(f"From {source}:\n{content}")
                        sources.append(source)

            # Get the appropriate schema using the centralized function
            schema_info = get_schema_info()
            
            # Check if we need to chunk the context due to large size
            # Increased to 100k tokens (approximately characters for simplicity)
            MAX_CONTEXT_SIZE = 100000
            total_context_size = sum(len(ctx) for ctx in code_contexts)
            
            if total_context_size > MAX_CONTEXT_SIZE:
                logger.info(f"Context size ({total_context_size} chars) exceeds 100k limit, chunking and summarizing")
                summarized_context = self._summarize_chunked_context(code_contexts, query, schema_info)
            else:
                # No need to chunk, just join
                summarized_context = "\n\n".join(code_contexts)
            
            # Create a new state with the prepared context
            new_state = state.copy()
            new_state["prepared_context"] = summarized_context
            new_state["schema_info"] = schema_info  # Store schema info for generate_response
            return new_state
            
        except Exception as e:
            logger.error(f"Error in response refinement: {e}", exc_info=True)
            return state
            
    def _summarize_chunked_context(self, code_contexts, query, schema_info):
        """
        Summarize large context by processing it in chunks.
        Returns a consolidated context that fits within token limits.
        """
        if not code_contexts:
            return ""
            
        # Create chunks that are approximately 20k tokens (roughly 20k characters for simplicity)
        TARGET_CHUNK_SIZE = 20000
        chunks = []
        current_chunk = []
        current_size = 0
        
        for context in code_contexts:
            context_size = len(context)
            
            # If adding this context would exceed the target size, start a new chunk
            if current_size + context_size > TARGET_CHUNK_SIZE and current_chunk:
                chunks.append(current_chunk)
                current_chunk = [context]
                current_size = context_size
            else:
                current_chunk.append(context)
                current_size += context_size
                
        # Add the last chunk if it's not empty
        if current_chunk:
            chunks.append(current_chunk)
        
        logger.info(f"Summarizing {len(code_contexts)} context blocks in {len(chunks)} chunks (20k tokens per chunk)")
        chunk_summaries = []
        
        for i, chunk in enumerate(chunks):
            joined_chunk = "\n\n".join(chunk)
            
            # Prepare prompt for summarizing this chunk
            prompt = f"""You are analyzing code for a query and need to extract the most relevant information.

Query: {query}

Code context (chunk {i+1}/{len(chunks)}):
{joined_chunk}

Extract and summarize the most important information from this code context that helps answer the query.
Focus on:
1. Key functions, classes, or code snippets directly related to the query
2. Important variable definitions or data structures
3. Logic flows or algorithms that address the query

Be concise but precise. Keep code snippets intact when they're directly relevant.
"""
            
            # Process this chunk with the small LLM
            try:
                summary_response = self.small_llm.invoke(prompt)
                chunk_summaries.append(summary_response.content)
                logger.info(f"Successfully summarized chunk {i+1}/{len(chunks)}")
            except Exception as e:
                logger.error(f"Error summarizing chunk {i+1}: {e}")
                # Fall back to using a portion of the original chunk
                fallback_summary = joined_chunk[:2000] + "... [truncated]"
                chunk_summaries.append(fallback_summary)
        
        # Combine all summarized chunks
        combined_summary = "\n\n".join(chunk_summaries)
        
        # If combined summary is still too large, do a final condensation
        if len(combined_summary) > 50000:  # Increased limit for final condensation
            logger.info("Combined summaries still too large, performing final condensation")
            final_prompt = f"""You are consolidating multiple code summaries to answer this query:

Query: {query}

The following are summaries of different parts of the codebase:

{combined_summary[:40000]}

Create a final consolidated summary that captures the most important information to answer the query.
Focus on concrete code details, keeping the most relevant code snippets intact.
"""
            try:
                final_response = self.small_llm.invoke(final_prompt)
                return final_response.content
            except Exception as e:
                logger.error(f"Error in final summary condensation: {e}")
                # Fall back to truncation
                return combined_summary[:50000] + "... [content truncated]"
        
        return combined_summary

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

    Based on the context below, provide a comprehensive answer that directly addresses the query. Include all relevant details and code snippets.

    Filtered Search Results:
    {context}
    """
            # Use big_llm for generating the final comprehensive response
            response = self.big_llm.invoke(reflection_prompt)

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
            relevance_response = self.big_llm.invoke(relevance_check_prompt)
            if "unrelated" in relevance_response.content.lower():
                quick_prompt = f"You are a helpful assistant. {query}"
                quick_response = self.big_llm.invoke(quick_prompt)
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
                fallback_response = self.small_llm.invoke(fallback_prompt)
                return fallback_response.content

        except Exception as e:
            logger.error(f"Error in analyze method: {str(e)}", exc_info=True)
            return f"An error occurred while analyzing your query: {str(e)}. Please try again with a more specific question about the codebase."

    def analyze_with_history(self, query: str, history: List[Dict[str, str]]) -> str:
        """
        Analyze a query with conversation history context.
        
        Args:
            query: The current user query
            history: List of previous messages with 'role' and 'content' keys
        
        Returns:
            The bot's response as a string
        """
        try:
            if not query.strip():
                return "Empty query received. Please provide a valid question about the codebase."

            # Build conversation context from history
            context_messages = []
            
            # Add conversation history to messages
            for msg in history[-6:]:  # Keep last 6 messages to avoid token limits
                role = msg.get('role', 'user')
                content = msg.get('content', '')
                if role == 'user':
                    context_messages.append(HumanMessage(content=content))
                elif role == 'assistant':
                    context_messages.append(AIMessage(content=content))
            
            # Add current query
            context_messages.append(HumanMessage(content=query))
            
            # Check if query is codebase related considering the conversation context
            relevance_check_prompt = f"""
You are an expert codebase analyst.
Based on the conversation history and the current query, determine if this is related to a codebase.
Consider the context from previous messages when making this determination.

Conversation history (last {len(context_messages)-1} messages):
{chr(10).join([f"{msg.__class__.__name__}: {msg.content[:200]}..." for msg in context_messages[:-1]])}

Current query: {query}

Answer with only one word: 'related' if it is about the codebase, or 'unrelated' if it is not. If unclear but the conversation was about code, answer 'related'.
"""
            relevance_response = self.big_llm.invoke(relevance_check_prompt)
            if "unrelated" in relevance_response.content.lower():
                # Even for unrelated queries, consider conversation context
                quick_prompt = f"""You are a helpful assistant. Based on our conversation history:

{chr(10).join([f"{msg.__class__.__name__}: {msg.content[:500]}..." for msg in context_messages[:-1]])}

Current question: {query}

Please provide a helpful response considering our previous discussion."""
                quick_response = self.big_llm.invoke(quick_prompt)
                return quick_response.content

            # Create enhanced query that considers conversation context
            enhanced_query = query
            if len(context_messages) > 1:
                # Extract relevant context from previous messages
                context_prompt = f"""Based on this conversation history:
{chr(10).join([f"{msg.__class__.__name__}: {msg.content[:300]}..." for msg in context_messages[:-1]])}

And the current query: {query}

What specific aspects of the codebase should we focus on? Consider any files, functions, or topics mentioned previously.
Respond with a brief, focused summary."""
                
                context_response = self.small_llm.invoke(context_prompt)
                enhanced_query = f"{query}\n\nContext from conversation: {context_response.content}"
                logger.info(f"Enhanced query with conversation context")

            # Initialize the state with conversation context
            initial_state = {
                "messages": context_messages,
                "search_results": [],
                "original_query": enhanced_query,  # Use enhanced query with context
                "iteration_count": 0,
                "error_count": 0,
                "start_time": time.time()
            }

            # Set explicit recursion limit to prevent infinite loops
            try:
                # Execute with conversation-aware state
                final_state = self.graph.invoke(
                    initial_state,
                    {"recursion_limit": 10}
                )

                if not final_state or not final_state["messages"]:
                    return "Failed to process query. Please try again with a more specific question."

                # Return the last message from the final state
                return final_state["messages"][-1].content

            except Exception as inner_e:
                logger.error(f"Graph execution failed: {inner_e}. Falling back to direct LLM response.")

                # Fallback with conversation context
                fallback_prompt = f"""You are a helpful assistant responding to a technical question about a codebase.
Based on our conversation history:

{chr(10).join([f"{msg.__class__.__name__}: {msg.content[:500]}..." for msg in context_messages[:-1]])}

Current question: {query}

Please provide a helpful response considering our previous discussion.
Note: I'm providing a general response as I couldn't access the specific codebase details."""
                
                fallback_response = self.small_llm.invoke(fallback_prompt)
                return fallback_response.content

        except Exception as e:
            logger.error(f"Error in analyze_with_history method: {str(e)}", exc_info=True)
            return f"An error occurred while analyzing your query: {str(e)}. Please try again."


_bot: Optional[ReflectionBot] = None


def get_bot() -> ReflectionBot:
    """Get or create the global ReflectionBot instance."""
    global _bot
    if _bot is None:
        _bot = ReflectionBot()
    return _bot