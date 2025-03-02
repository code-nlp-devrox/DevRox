import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any, Annotated, Union, Literal, TypedDict
import operator
import re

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
    response = client.embeddings.create(input=texts, model=model)
    embeddings = [item.embedding for item in response.data]
    return embeddings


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


class AgentState(TypedDict):
    """State type for the graph."""
    messages: Annotated[List[BaseMessage], operator.add]
    search_results: Annotated[List[Dict[str, Any]], operator.add]
    original_query: Annotated[str, keep_first_nonempty_str]  # Store the original query using custom merge function
    iteration_count: Annotated[int, operator.add]  # Track number of iterations


def trim_state(state: AgentState) -> AgentState:
    """
    Keeps only the initial query and the most recent message in the state.
    Preserves original_query and iteration_count.
    """
    if state["messages"]:
        initial = state["messages"][0]
        last = state["messages"][-1] if len(state["messages"]) > 1 else None
        state["messages"] = [initial, last] if last is not None else [initial]
    return state


class CypherSearchEngine:
    """
    Implements Cypher-based graph search.
    Now uses an LLM (ChatAnthropic) call to generate multiple bite-sized Cypher queries.
    """

    def __init__(self, llm: ChatAnthropic):
        self.llm = llm

    def generate_cypher_queries(self, query: str) -> List[str]:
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
        return results


class VectorSearchEngine:
    def __init__(self):
        self.pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        if "codegraph" not in self.pc.list_indexes().names():
            self.pc.create_index(
                name="codegraph",
                dimension=1536,  # Dimension for text-embedding-3-small
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=os.environ.get("PINECONE_CLOUD", "aws"),
                    region=os.environ.get("PINECONE_REGION", "us-east-1")
                )
            )
        self.index = self.pc.Index("codegraph")

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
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
            return [
                SearchResult(
                    source=module['file_path'],
                    content=module['text'],
                    metadata={"score": module.get('score', 1.0)}
                )
                for module in modules
            ]
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []


class ReflectionBot:
    def __init__(
            self,
            model_name: str = "claude-3-5-sonnet-20240620",
            temperature: float = 0,
            max_tokens: int = 8000
    ):
        self.llm = ChatAnthropic(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        self.cypher_engine = CypherSearchEngine(self.llm)
        self.vector_engine = CodeVectorSearchEngine()
        self.graph = self._build_graph()

    def _should_continue(self, state: AgentState) -> Union[str, Literal["initial", "refine_response"]]:
        state = trim_state(state)
        # Check iteration count first
        if state["iteration_count"] >= 3:
            logger.warning("Reached maximum iteration count (3), forcing refine_response")
            return "refine_response"

        query = state["original_query"]
        last_message = state["messages"][-1].content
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

If uncertain, respond with 'initial'.
"""
        evaluation_response = self.llm.invoke(eval_prompt)
        decision = evaluation_response.content.strip().lower()
        if decision == "initial":
            state["messages"] = [state["messages"][0], state["messages"][-1]]
            state["iteration_count"] += 1
            return "initial"
        elif decision == "refine_response":
            return "refine_response"
        else:
            logger.warning(f"Unexpected evaluation response: '{decision}'. Defaulting to 'initial'.")
            state["messages"] = [state["messages"][0], state["messages"][-1]]
            state["iteration_count"] += 1
            return "initial"

    def _initial_response(self, state: AgentState) -> AgentState:
        query = state["original_query"]
        previous_answer = state["messages"][1].content if len(state["messages"]) > 1 else None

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
        return {
            "messages": [AIMessage(content=response.content)],
            "search_results": [],
            "original_query": state["original_query"],
            "iteration_count": state["iteration_count"]
        }

    def _cypher_search(self, state: AgentState) -> AgentState:
        initial_query = state["original_query"]
        if len(state["messages"]) > 1:
            last_message = state["messages"][-1].content.lower()
            missing_aspects = [
                line.strip('- ').strip()
                for line in last_message.split('\n')
                if 'missing' in line.lower() or 'could be improved' in line.lower()
            ]
            enhanced_query = f"{initial_query} Additionally, find details on: {', '.join(missing_aspects)}" if missing_aspects else initial_query
        else:
            enhanced_query = initial_query

        results = self.cypher_engine.search(enhanced_query)
        return {
            "messages": [],
            "search_results": [{"type": "cypher", "data": r.to_dict()} for r in results],
            "original_query": state["original_query"],
            "iteration_count": state["iteration_count"]
        }

    def _vector_search_and_enrich(self, state: AgentState) -> AgentState:
        try:
            initial_query = state["original_query"]
            if not initial_query.strip():
                logger.warning("Empty query received in vector search")
                return {
                    "messages": state["messages"],
                    "search_results": [],
                    "original_query": state["original_query"],
                    "iteration_count": state["iteration_count"]
                }

            if len(state["messages"]) > 1:
                last_message = state["messages"][-1].content.lower()
                missing_aspects = [
                    line.strip('- ').strip()
                    for line in last_message.split('\n')
                    if 'missing' in line.lower() or 'could be improved' in line.lower()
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
                return {
                    "messages": state["messages"],
                    "search_results": [],
                    "original_query": state["original_query"],
                    "iteration_count": state["iteration_count"]
                }

            pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
            index = pc.Index("codegraph")

            results = index.query(
                vector=query_embedding,
                top_k=5,
                include_metadata=True
            )

            logger.info(f"Vector search returned {len(results.matches)} results: {results.matches}")

            file_paths = [match.metadata.get("file_path") for match in results.matches if
                          match.metadata.get("file_path")]

            if not file_paths:
                logger.warning("No valid file paths found in vector search results")
                return {
                    "messages": state["messages"],
                    "search_results": [],
                    "original_query": state["original_query"],
                    "iteration_count": state["iteration_count"]
                }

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

            driver = GraphDatabase.driver(
                NEO4J_URI,
                auth=(NEO4J_USER, NEO4J_PASSWORD)
            )

            enriched_results = []
            try:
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

For the file information provided below, respond with exactly one float between 0 and 1:
1.0 = Highly relevant, essential for answering the query.
0.0 = Not relevant at all.

File information:
"""
                for kg_result in kg_results:
                    try:
                        file_path = kg_result["file_path"]
                        code = kg_result["code"]
                        documentation = kg_result["documentation"]
                        symbols = kg_result["symbols"]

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
                        # Use regex to extract the first float number from the response.
                        match_float = re.search(r"([0-9]*\.?[0-9]+)", response.content)
                        if match_float:
                            relevance_score = float(match_float.group(1))
                        else:
                            logger.warning(f"Could not parse relevance score for {file_path}, defaulting to 0")
                            relevance_score = 0.0

                        logger.info(f"File {file_path} received relevance score: {relevance_score}")

                        if relevance_score > 0.2:
                            enriched_results.append({
                                "type": "vector",
                                "data": {
                                    "file_path": file_path,
                                    "code": code,
                                    "documentation": documentation,
                                    "symbols": symbols,
                                    "relevance_score": relevance_score
                                }
                            })
                    except Exception as e:
                        logger.error(f"Error processing file {file_path}: {e}")
                        continue

                enriched_results.sort(key=lambda x: x["data"]["relevance_score"], reverse=True)
                logger.info(f"Search and enrichment complete. Keeping {len(enriched_results)} relevant results")

                return {
                    "messages": state["messages"],
                    "search_results": enriched_results,
                    "original_query": state["original_query"],
                    "iteration_count": state["iteration_count"]
                }

            finally:
                driver.close()

        except Exception as e:
            logger.error(f"Vector search and enrichment failed: {str(e)}", exc_info=True)
            return {
                "messages": state["messages"],
                "search_results": [],
                "original_query": state["original_query"],
                "iteration_count": state["iteration_count"]
            }

    def _process_results(self, state: AgentState) -> AgentState:
        search_results = state["search_results"]
        grouped_results = {
            "cypher_results": [r["data"] for r in search_results if r["type"] == "cypher"],
            "vector_results": [r["data"] for r in search_results if r["type"] == "vector"]
        }
        cypher_results_str = "\n".join([
            f"From Cypher Search:\n{r['content']}\nSource: {r['source']}"
            for r in grouped_results["cypher_results"]
        ])
        vector_results_str = "\n".join([
            f"From Vector Search:\nFile: {r['file_path']}\nContent: {r['code'] if 'code' in r else r.get('content', '')}"
            for r in grouped_results["vector_results"]
        ])
        summary = f"""Search Results:

{cypher_results_str}

{vector_results_str}"""
        return {
            "messages": [AIMessage(content=summary)],
            "search_results": [],
            "original_query": state["original_query"],
            "iteration_count": state["iteration_count"]
        }

    def _generate_response(self, state: AgentState) -> AgentState:
        state = trim_state(state)
        messages = state["messages"]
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
        return {
            "messages": [AIMessage(content=response.content)],
            "search_results": [],
            "original_query": state["original_query"],
            "iteration_count": state["iteration_count"]
        }

    def _refine_response(self, state: AgentState) -> AgentState:
        state = trim_state(state)
        query = state["original_query"]
        messages = state["messages"]
        context = messages[-1].content
        refinement_prompt = f"""
Extract and refine the comprehensive answer about the codebase from the previous response.
Remove all self-reflection, commentary, or evaluation details. Only keep information that helps answer the user query: {query}
Return only the answer to the user query formatted in markdown with clear sections and inline code references.

Previous response:
{context}
"""
        response = self.llm.invoke(refinement_prompt)
        return {
            "messages": [AIMessage(content=response.content)],
            "search_results": [],
            "original_query": state["original_query"],
            "iteration_count": state["iteration_count"]
        }

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(AgentState)

        builder.add_node("initial", self._initial_response)
        builder.add_node("cypher_search", self._cypher_search)
        builder.add_node("vector_search_and_enrich", self._vector_search_and_enrich)
        builder.add_node("process_results", self._process_results)
        builder.add_node("generate_response", self._generate_response)
        builder.add_node("refine_response", self._refine_response)

        builder.add_edge(START, "initial")
        builder.add_edge("initial", "cypher_search")
        builder.add_edge("initial", "vector_search_and_enrich")
        builder.add_edge("vector_search_and_enrich", "process_results")
        builder.add_edge("cypher_search", "process_results")
        builder.add_edge("process_results", "generate_response")
        builder.add_edge("refine_response", END)

        builder.add_conditional_edges(
            "generate_response",
            self._should_continue,
            ["initial", "refine_response"]
        )

        return builder.compile()

    def analyze(self, query: str) -> str:
        try:
            if not query.strip():
                return "Empty query received. Please provide a valid question about the codebase."

            # Preliminary check to see if the query is codebase related
            relevance_check_prompt = f"""
You are an expert codebase analyst.
Determine if the following query is related to a codebase.
Answer with only one word: 'related' if it is, or 'unrelated' if it is not.

Query: {query}
"""
            relevance_response = self.llm.invoke(relevance_check_prompt)
            if "unrelated" in relevance_response.content.lower():
                quick_prompt = f"You are a helpful assistant. {query}"
                quick_response = self.llm.invoke(quick_prompt)
                return quick_response.content

            initial_state = {
                "messages": [HumanMessage(content=query)],
                "search_results": [],
                "original_query": query,
                "iteration_count": 0
            }
            events = self.graph.stream(initial_state, stream_mode="values")
            final_state = None
            for state in events:
                final_state = state
            if not final_state or not final_state["messages"]:
                return "Failed to process query."
            return final_state["messages"][-1].content
        except Exception as e:
            logger.error(f"Error in analyze method: {str(e)}", exc_info=True)
            return f"An error occurred: {str(e)}"


_bot: Optional[ReflectionBot] = None


def get_bot() -> ReflectionBot:
    """Get or create the global ReflectionBot instance."""
    global _bot
    if _bot is None:
        _bot = ReflectionBot()
    return _bot