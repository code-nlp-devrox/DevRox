import os
import time
import logging
from typing import Optional, Union, Dict, List, Any
from dataclasses import dataclass
from functools import lru_cache
from pydantic import BaseModel, Field, ValidationError
from neo4j import GraphDatabase, Session, Transaction
from neo4j.exceptions import Neo4jError
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from .config import SCHEMA_INFO
from langchain_core.tools import tool

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """Container for query results"""
    cypher_query: str
    raw_results: List[Dict[str, Any]]
    code_snippets: List[str]
    error: Optional[str] = None


class TextToCypherInput(BaseModel):
    """Input for text_to_cypher function"""
    query: str = Field(..., description="The natural language query to convert to Cypher")


class DatabaseError(Exception):
    """Custom exception for database-related errors"""
    pass


class QueryGenerationError(Exception):
    """Custom exception for query generation errors"""
    pass


class CypherQueryGenerator:
    def __init__(self, retries: int = 3, retry_delay: int = 1):
        """
        Initialize the Cypher Query Generator

        Args:
            retries: Number of retries for database operations
            retry_delay: Delay between retries in seconds
        """
        self.retries = retries
        self.retry_delay = retry_delay

        # Initialize Neo4j connection
        try:
            self.driver = GraphDatabase.driver(
                os.environ['NEO4J_URI'],
                auth=(os.environ['NEO4J_USER'], os.environ['NEO4J_PASSWORD']),
                max_connection_lifetime=200
            )
            self._verify_connection()
        except Exception as e:
            logger.error(f"Failed to initialize Neo4j connection: {e}")
            raise DatabaseError(f"Database initialization failed: {e}")

        # Initialize Anthropic model
        try:
            self.llm = ChatAnthropic(
                model="claude-3-5-sonnet-20240620",
                temperature=0,
                max_tokens=4000
            )
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            raise

        # Cache for query results
        self.query_cache = {}

    def _verify_connection(self):
        """Verify database connection is working"""
        try:
            with self.driver.session() as session:
                session.run("RETURN 1")
        except Exception as e:
            raise DatabaseError(f"Database connection test failed: {e}")

    @lru_cache(maxsize=100)
    def generate_cypher(self, query: str) -> str:
        """
        Generate Cypher query from natural language

        Args:
            query: Natural language query

        Returns:
            Generated Cypher query
        """
        try:
            system_prompt = f"""You are a Cypher query generator specializing in code analysis queries.

            Schema Information:
            {SCHEMA_INFO}

            Instructions:
            1. Generate a Cypher query that:
               - Finds relevant code snippets and files
               - Includes relationships between components
               - Retrieves enough context for meaningful answers

            2. Use these relationships:
               - CONTAINS: Links modules to their contents
               - DEPENDS_ON: Shows module dependencies
               - REEXPORTS: Shows symbol re-exports

            3. Always include in RETURN:
               - Relevant code snippets (m.code, c.code, etc.)
               - File paths for context
               - Related symbols and their relationships

            4. Format:
               - Return only the Cypher query
               - No explanations or text
               - Must be a valid Cypher query
            """

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=query)
            ]

            response = self.llm.invoke(messages)

            # Basic validation of Cypher query
            cypher_query = response.content.strip()
            if not cypher_query.upper().startswith("MATCH") and not cypher_query.upper().startswith("CALL"):
                raise QueryGenerationError("Generated query doesn't start with MATCH or CALL")

            return cypher_query

        except Exception as e:
            logger.error(f"Query generation error: {e}")
            raise QueryGenerationError(f"Failed to generate Cypher query: {e}")

    def execute_query(self, cypher_query: str) -> QueryResult:
        """
        Execute Cypher query with retries

        Args:
            cypher_query: Cypher query to execute

        Returns:
            QueryResult containing results and any code snippets
        """
        for attempt in range(self.retries):
            try:
                with self.driver.session() as session:
                    result = session.run(cypher_query)
                    records = list(result.data())

                    # Extract code snippets from results
                    code_snippets = []
                    for record in records:
                        for key, value in record.items():
                            if isinstance(value, str) and (
                                    key.endswith('code') or
                                    key.endswith('implementation') or
                                    'source' in key.lower()
                            ):
                                code_snippets.append(value)

                    return QueryResult(
                        cypher_query=cypher_query,
                        raw_results=records,
                        code_snippets=code_snippets
                    )

            except Neo4jError as e:
                logger.warning(f"Database error (attempt {attempt + 1}/{self.retries}): {e}")
                if attempt == self.retries - 1:
                    raise DatabaseError(f"Database query failed after {self.retries} attempts: {e}")
                time.sleep(self.retry_delay)

            except Exception as e:
                logger.error(f"Unexpected error executing query: {e}")
                raise

    def process_query(self, query: str) -> AIMessage:
        """
        Process natural language query and return formatted results

        Args:
            query: Natural language query

        Returns:
            AIMessage containing formatted response
        """
        try:
            # Check cache first
            cache_key = query.lower().strip()
            if cache_key in self.query_cache:
                logger.info("Returning cached result")
                return self.query_cache[cache_key]

            # Generate and execute query
            cypher_query = self.generate_cypher(query)
            logger.info(f"Generated Cypher query: {cypher_query}")

            query_result = self.execute_query(cypher_query)

            if not query_result.raw_results:
                # Try again with a modified query if no results
                modified_query = f"{query} AND ALSO return any related code snippets and file paths"
                cypher_query = self.generate_cypher(modified_query)
                logger.info(f"Retrying with modified query: {cypher_query}")
                query_result = self.execute_query(cypher_query)

            # Format results
            response = self.format_results(query, query_result)

            # Cache the result
            self.query_cache[cache_key] = response

            return response

        except QueryGenerationError as e:
            logger.error(f"Query generation failed: {e}")
            return AIMessage(
                content=f"I had trouble understanding how to search for that information. Could you rephrase your question? Error: {str(e)}")

        except DatabaseError as e:
            logger.error(f"Database error: {e}")
            return AIMessage(
                content=f"I encountered a database error while searching. Please try again later. Error: {str(e)}")

        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return AIMessage(content="I encountered an unexpected error. Please try a different question.")

    def format_results(self, original_query: str, query_result: QueryResult) -> AIMessage:
        """
        Format query results into a comprehensive response

        Args:
            original_query: Original natural language query
            query_result: QueryResult containing raw results and code snippets

        Returns:
            AIMessage containing formatted response
        """
        try:
            if not query_result.raw_results:
                return AIMessage(
                    content="I couldn't find any relevant information. Could you try rephrasing your question?")

            prompt = f"""Analyze these code analysis results and provide a detailed response.

            Original question: {original_query}

            Database results: {query_result.raw_results}

            Code snippets found:
            {query_result.code_snippets}

            Instructions:
            1. Base all explanations strictly on the provided code context. Do not make any assumptions.
            2. Include relevant code snippets with context. Format code snippets with markdown
            3. Explain relationships between components
            4. Reference specific files/modules
            5. Explain any non-obvious technical decisions visible in the code
            """

            response = self.llm.invoke([HumanMessage(content=prompt)])
            return AIMessage(content=response.content)

        except Exception as e:
            logger.error(f"Error formatting results: {e}")
            return AIMessage(
                content="I found some information but encountered an error formatting the response. Here are the raw results: " + str(
                    query_result.raw_results))

    def close(self):
        """Cleanup resources"""
        try:
            if self.driver:
                self.driver.close()
        except Exception as e:
            logger.error(f"Error closing driver: {e}")


# Global generator instance with connection pooling
_generator = None


def get_generator() -> CypherQueryGenerator:
    """Get or create global generator instance with connection pooling"""
    global _generator
    if _generator is None:
        logger.info("Creating new CypherQueryGenerator instance")
        _generator = CypherQueryGenerator()
    return _generator


@tool(args_schema=TextToCypherInput)
def text_to_cypher(query: str, max_retries: int = 3) -> Union[str, AIMessage]:
    """Convert natural language queries to Cypher and execute them with code snippet retrieval"""
    if not query:
        return AIMessage(content="I need a valid query to search the knowledge graph. Could you please provide one?")

    try:
        generator = get_generator()
        return generator.process_query(query)
    except Exception as e:
        logger.error(f"Tool error: {e}")
        return AIMessage(content=f"Error querying the knowledge graph. Please try a different question.")