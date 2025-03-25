import os
import logging
from typing import Optional, Union, Dict, List, Any
from dataclasses import dataclass
from functools import lru_cache
from pydantic import BaseModel, Field
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from .config import SCHEMA_INFO
from langchain_core.tools import tool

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
            self.driver = GraphDatabase.driver(
                os.environ['NEO4J_URI'],
                auth=(os.environ['NEO4J_USER'], os.environ['NEO4J_PASSWORD'])
            )
            self._verify_connection()
        except Exception as e:
            logger.error(f"Failed to initialize Neo4j connection: {e}")
            raise

        self.llm = ChatAnthropic(
            model="claude-3-5-sonnet-20240620",
            temperature=0,
            max_tokens=4000
        )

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
        system_prompt = f"""You are a Cypher query generator for code analysis.

Schema Information:
{SCHEMA_INFO}

Generate a Cypher query that:
1. Finds relevant code snippets and files
2. Includes relationships between components (CONTAINS, DEPENDS_ON, REEXPORTS)
3. Always includes code content and file paths in the results
4. Uses LIMIT clauses to restrict the result size (use LIMIT 15 or smaller)
5. Focuses on the most relevant code and relationships only

Return only the Cypher query, no explanations."""

        try:
            response = self.llm.invoke([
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
        """Execute Cypher query and return formatted results with token limiting"""
        try:
            with self.driver.session() as session:
                result = session.run(cypher_query)
                records = list(result.data())

                if not records:
                    return "No relevant code found."

                # Calculate char limit based on token limit
                char_limit = self.max_tokens * self.char_token_ratio
                current_length = 0

                # Extract and format limited results
                file_paths = set()
                code_snippets = []
                truncated = False

                # Track how many records we've processed
                processed_records = 0

                for record in records:
                    record_text = ""

                    # Extract file paths
                    for key, value in record.items():
                        if isinstance(value, str) and 'path' in key.lower():
                            file_paths.add(value)

                    # Extract code snippets with size checking
                    for key, value in record.items():
                        if isinstance(value, str) and any(
                                code_term in key.lower() for code_term in ['code', 'implementation', 'source']):
                            # Truncate code snippet if it's too large
                            if len(value) > 2000:
                                snippet = value[:2000] + "... [truncated]"
                            else:
                                snippet = value

                            # Check if adding this snippet would exceed our limit
                            if current_length + len(snippet) > char_limit:
                                truncated = True
                                break

                            code_snippets.append(snippet)
                            current_length += len(snippet)

                    processed_records += 1

                    # Check if we've reached our limit
                    if truncated or current_length > char_limit:
                        break

                    # Hard limit on number of records to process
                    if processed_records >= 25:
                        truncated = True
                        break

                # Format the response
                response_parts = []

                # Add query information
                response_parts.append(f"Cypher Query: {cypher_query}")

                # Add file paths section
                if file_paths:
                    file_paths_text = "Relevant files:\n" + "\n".join(f"- {path}" for path in sorted(file_paths)[:20])
                    # Check if adding this would exceed our limit
                    if current_length + len(file_paths_text) <= char_limit:
                        response_parts.append(file_paths_text)
                        current_length += len(file_paths_text)
                    else:
                        truncated = True

                # Add code snippets section
                if code_snippets:
                    # Join snippets until we reach our limit
                    combined_snippets = ""
                    for snippet in code_snippets:
                        if current_length + len(snippet) + 20 <= char_limit:  # 20 for extra formatting
                            combined_snippets += snippet + "\n\n"
                            current_length += len(snippet) + 2
                        else:
                            truncated = True
                            break

                    if combined_snippets:
                        response_parts.append("Code snippets:\n```python\n" + combined_snippets.strip() + "\n```")

                # Add truncation notice
                if truncated:
                    response_parts.append(
                        f"Note: Results were truncated to fit within token limit. Showing {processed_records} of {len(records)} results.")

                return "\n\n".join(response_parts)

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

        # Final check to ensure we're not exceeding token limits
        if len(result) > generator.max_tokens * generator.char_token_ratio:
            truncated_result = result[
                               :generator.max_tokens * generator.char_token_ratio - 100] + "... [Results truncated to fit token limit]"
            return AIMessage(content=truncated_result)

        return AIMessage(content=result)
    except Exception as e:
        logger.error(f"Tool error: {e}")
        return AIMessage(content=f"Error querying the knowledge graph: {str(e)[:500]}")