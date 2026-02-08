import os
import logging
from typing import Optional, Union, Dict, List, Any
from dataclasses import dataclass
from functools import lru_cache
from pydantic import BaseModel, Field
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from .config import get_openai_llm, get_schema_info, get_llm, get_provider_llm
from langchain_core.tools import tool
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """Container for query results"""
    content: str
    error: Optional[str] = None


class TextToCypherInput(BaseModel):
    """Input for text_to_cypher function"""
    query: str = Field(..., description="The natural language query to convert to Cypher")


class CypherQueryGenerator:
    def __init__(self, max_tokens=10000):
        """Initialize the Cypher Query Generator"""
        try:
            self.driver = get_neo4j_driver(
                os.environ.get('NEO4J_URI'),
                os.environ.get('NEO4J_USER'),
                os.environ.get('NEO4J_PASSWORD')
            )
            if self.driver is None:
                raise RuntimeError("Unable to establish Neo4j connection for CypherQueryGenerator")
            self._verify_connection()
        except Exception as e:
            logger.error(f"Failed to initialize Neo4j connection: {e}")
            raise

        # Initialize both small and large LLMs for different complexity tasks
        self.small_llm = get_provider_llm(use_large_model=False)
        self.large_llm = get_provider_llm(use_large_model=True)

        # Set the maximum token limit for results
        self.max_tokens = max_tokens
        # Approximate character to token ratio (4 characters ≈ 1 token)
        self.char_token_ratio = 4

    def _verify_connection(self):
        """Verify database connection is working"""
        try:
            with self.driver.session() as session:
                session.run("RETURN 1")
        except Exception as e:
            logger.error(f"Database connection test failed: {e}")
            raise

    @lru_cache(maxsize=100)
    def generate_cypher(self, query: str) -> str:
        """Generate Cypher query from natural language"""
        # Get the appropriate schema using the centralized function
        schema_info = get_schema_info()
        
        system_prompt = f"""You are a Cypher query generator for code analysis.

Schema Information:
{schema_info}

Generate a Cypher query that:
1. Finds relevant code snippets and files
2. Includes relationships between components (CONTAINS, DEPENDS_ON, REEXPORTS)
3. Always includes code content and file paths in the results
4. Uses LIMIT clauses to restrict the result size (use LIMIT 15 or smaller)
5. Focuses on the most relevant code and relationships only

Return only the Cypher query, no explanations."""

        try:
            response = self.small_llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=query)
            ])
            cypher_query = response.content.strip()

            # Ensure query has a LIMIT clause
            if "LIMIT" not in cypher_query.upper():
                cypher_query += " LIMIT 15"

            return cypher_query

        except Exception as e:
            logger.error(f"Query generation error: {e}")
            raise

    def execute_query(self, cypher_query: str) -> str:
        """Execute Cypher query and return formatted results with simple token limiting"""
        try:
            with self.driver.session() as session:
                result = session.run(cypher_query)
                records = list(result.data())

                if not records:
                    return "No relevant code found."

                # Format the full response
                response_parts = []

                # Add query information
                response_parts.append(f"Cypher Query: {cypher_query}")

                # Add file paths section
                file_paths = set()
                for record in records:
                    for key, value in record.items():
                        if isinstance(value, str) and 'path' in key.lower():
                            file_paths.add(value)

                if file_paths:
                    file_paths_text = "Relevant files:\n" + "\n".join(f"- {path}" for path in sorted(file_paths))
                    response_parts.append(file_paths_text)

                # Add code snippets section
                code_snippets = []
                for record in records:
                    for key, value in record.items():
                        if isinstance(value, str) and any(
                                code_term in key.lower() for code_term in ['code', 'implementation', 'source']):
                            code_snippets.append(value)

                if code_snippets:
                    combined_snippets = "\n\n".join(code_snippets)
                    response_parts.append("Code snippets:\n```python\n" + combined_snippets + "\n```")

                # Combine all parts into the full response
                full_response = "\n\n".join(response_parts)

                # Simple token limiting - estimate token count using char_token_ratio
                # and truncate if needed
                estimated_tokens = len(full_response) / self.char_token_ratio

                if estimated_tokens > self.max_tokens:
                    # Truncate to approximately max_tokens
                    char_limit = self.max_tokens * self.char_token_ratio
                    truncated_response = full_response[
                                         :char_limit] + "\n\n... [Results truncated to fit 10,000 token limit]"
                    return truncated_response
                else:
                    return full_response

        except Neo4jError as e:
            logger.error(f"Database error: {e}")
            error_message = str(e)
            # Truncate error message if it's too long
            if len(error_message) > 500:
                error_message = error_message[:500] + "... [error message truncated]"
            return f"Error executing database query: {error_message}"

        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return f"Unexpected error: {str(e)[:500]}"

    def close(self):
        """Cleanup resources"""
        if self.driver:
            try:
                self.driver.close()
            except Exception as e:
                logger.error(f"Error closing driver: {e}")


_generator = None


def get_generator() -> CypherQueryGenerator:
    """Get or create the global CypherQueryGenerator instance"""
    global _generator
    if _generator is None:
        logger.info("Creating new CypherQueryGenerator instance")
        _generator = CypherQueryGenerator()
    return _generator


@tool(args_schema=TextToCypherInput)
def text_to_cypher(query: str) -> Union[str, AIMessage]:
    """Convert natural language to Cypher and execute query"""
    if not query.strip():
        return AIMessage(content="Please provide a valid query to search the knowledge graph.")

    try:
        generator = get_generator()
        cypher_query = generator.generate_cypher(query)
        result = generator.execute_query(cypher_query)

        # No additional token check needed here since it's handled in execute_query
        return AIMessage(content=result)
    except Exception as e:
        logger.error(f"Tool error: {e}")
        return AIMessage(content=f"Error querying the knowledge graph: {str(e)[:500]}")