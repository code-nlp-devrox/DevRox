import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any, Annotated, Union, Literal, TypedDict
import operator

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel, Field

# Import your KG schema and cypher conversion function
from codegraph.codegraph.config import SCHEMA_INFO, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.text_to_cypher import text_to_cypher

import os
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


class AgentState(TypedDict):
    """State type for the graph."""
    messages: Annotated[List[BaseMessage], operator.add]
    search_results: Annotated[List[Dict[str, Any]], operator.add]


class CypherSearchEngine:
    """
    Implements Cypher-based graph search.
    Now uses an LLM (ChatAnthropic) call to generate multiple bite-sized Cypher queries.
    """
    def __init__(self, llm: ChatAnthropic):
        self.llm = llm

    def generate_cypher_queries(self, query: str) -> List[str]:
        prompt = (
            "You are an expert Neo4j developer. Given the following query about a codebase, "
            "generate 4 to 5 short, bite-sized Cypher queries that can retrieve relevant context from the graph. "
            "Output one query per line without any extra commentary.\n\n"
            f"Query: {query}\n\n"
            "Cypher Queries:"
        )
        response = self.llm.invoke(prompt)
        queries = [line.strip() for line in response.content.split('\n') if line.strip()]
        logger.info(f"Generated {len(queries)} cypher queries for input query: '{query}'")
        return queries

    def search(self, query: str) -> List[SearchResult]:
        queries = self.generate_cypher_queries(query)
        results = []
        with ThreadPoolExecutor(max_workers=1) as executor:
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
        max_tokens: int = 4000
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
        last_message = state["messages"][-1].content
        eval_prompt = (
            "You are an expert evaluator. Assess the following answer for completeness and correctness in addressing the query. "
            "If you determine that the answer is missing important context or details, respond with 'initial'. "
            "If the answer is complete and high quality, respond with 'refine_response'. "
            "Respond with only one of these two words.\n\n"
            f"Answer to evaluate:\n{last_message}"
        )
        evaluation_response = self.llm.invoke(eval_prompt)
        decision = evaluation_response.content.strip().lower()
        if "initial" in decision:
            state["messages"] = [state["messages"][0], state["messages"][-1]]
            return "initial"
        else:
            return "refine_response"

    def _initial_response(self, state: AgentState) -> AgentState:
        query = state["messages"][0].content
        previous_answer = state["messages"][1].content if len(state["messages"]) > 1 else None
        
        if previous_answer:
            prompt = f"""You are a senior software engineer with deep knowledge of the codebase stored in a knowledge graph with the following schema: {SCHEMA_INFO}.

The following query about the codebase needs more detailed investigation: {query}

The previous answer was insufficient:
{previous_answer}

Analyze what specific aspects are missing or need more detail, and outline what additional information we need to search for.
Focus particularly on gaps in the previous answer.
"""
        else:
            prompt = f"""You are a senior software engineer with deep knowledge of the codebase stored in a knowledge graph with the following schema: {SCHEMA_INFO}.

Analyze this query about the codebase: {query}

Draft an outline for an ideal response including which specific aspects of the code you'll need to examine.
"""
        response = self.llm.invoke(prompt)
        return {
            "messages": [AIMessage(content=response.content)],
            "search_results": []
        }

    def _cypher_search(self, state: AgentState) -> AgentState:
        initial_query = state["messages"][0].content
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
            "search_results": [{"type": "cypher", "data": r.to_dict()} for r in results]
        }

    def _vector_search_and_enrich(self, state: AgentState) -> AgentState:
        try:
            initial_query = state["messages"][0].content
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

            logger.info(f"Executing vector search with query: {enhanced_query}")
            
            query_embedding = get_embeddings_openai([enhanced_query])[0]
            
            pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
            index = pc.Index("codegraph")
            
            results = index.query(
                vector=query_embedding,
                top_k=5,
                include_metadata=True
            )
            
            logger.info(f"Vector search returned {len(results.matches)} results: {results.matches}")
            
            file_paths = [match.metadata.get("file_path") for match in results.matches if match.metadata.get("file_path")]
            
            if not file_paths:
                logger.warning("No valid file paths found in vector search results")
                return {"messages": state["messages"], "search_results": []}
            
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
                You are an expert code analyst. Given a query about code and detailed information about a source file, 
                determine if this file is relevant for answering the query. Consider:
                1. Does the file's code directly relate to the query?
                2. Does it contain implementation details that would help answer the query?
                3. Are the symbols (classes/functions/methods) relevant to the query?
                4. Is it a core file for the functionality being asked about?

                Query: {enhanced_query}

                Respond with only a float between 0 and 1, where:
                1.0 = Highly relevant, essential for answering the query
                0.0 = Not relevant to the query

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
                        try:
                            relevance_score = float(response.content.strip())
                        except ValueError:
                            logger.warning(f"Could not parse relevance score for {file_path}, defaulting to 0")
                            relevance_score = 0.0
                        
                        logger.info(f"File {file_path} received relevance score: {relevance_score}")
                        
                        if relevance_score > 0.2:
                            enriched_results.append({
                                "type": "enriched",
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
                    "search_results": enriched_results
                }
                
            finally:
                driver.close()
                
        except Exception as e:
            logger.error(f"Vector search and enrichment failed: {str(e)}", exc_info=True)
            return {
                "messages": state["messages"],
                "search_results": []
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
            f"From Vector Search:\nFile: {r['source']}\nContent: {r['content']}"
            for r in grouped_results["vector_results"]
        ])

        summary = f"""Search Results:

{cypher_results_str}

{vector_results_str}"""

        return {
            "messages": [AIMessage(content=summary)],
            "search_results": []
        }

    def _generate_response(self, state: AgentState) -> AgentState:
        messages = state["messages"]
        reflection_prompt = """Based on the initial analysis and search results, provide:

1. A comprehensive answer about the codebase, including:
   - Direct references to code locations
   - Explanation of key components
   - Interaction details between different parts of the code
   - Any important implementation notes

2. A self-reflection on the answer quality, identifying any missing context or improvements needed.

3. Do not include a numerical confidence score; instead, focus solely on whether additional search is required.
If the answer is missing context, your response should clearly indicate that more search is needed.

Context:
{context}
"""
        context = "\n".join(m.content for m in messages)
        response = self.llm.invoke(reflection_prompt.format(context=context))
        return {
            "messages": [AIMessage(content=response.content)],
            "search_results": []
        }

    def _refine_response(self, state: AgentState) -> AgentState:
        messages = state["messages"]
        refinement_prompt = """Extract and refine only the comprehensive answer about the codebase from the previous response.
Remove any self-reflection or instructions.
Format the response neatly with markdown for code references and clarity.

Previous response:
{context}
"""
        context = messages[-1].content
        response = self.llm.invoke(refinement_prompt.format(context=context))
        return {
            "messages": [AIMessage(content=response.content)],
            "search_results": []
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
            initial_state = {
                "messages": [HumanMessage(content=query)],
                "search_results": []
            }
            events = self.graph.stream(initial_state, stream_mode="values")
            final_state = None
            for state in events:
                final_state = state
            if not final_state or not final_state["messages"]:
                return "Failed to process query."
            return final_state["messages"][-1].content
        except Exception as e:
            return f"An error occurred: {str(e)}"


_bot: Optional[ReflectionBot] = None


def get_bot() -> ReflectionBot:
    """Get or create the global ReflectionBot instance."""
    global _bot
    if _bot is None:
        _bot = ReflectionBot()
    return _bot
