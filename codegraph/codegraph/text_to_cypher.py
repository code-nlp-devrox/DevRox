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
    def __init__(self):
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

Return only the Cypher query, no explanations."""

        try:
            response = self.llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=query)
            ])
            return response.content.strip()
        except Exception as e:
            logger.error(f"Query generation error: {e}")
            raise

    def execute_query(self, cypher_query: str) -> str:
        """Execute Cypher query and return formatted results"""
        try:
            with self.driver.session() as session:
                result = session.run(cypher_query)
                records = list(result.data())

                # Extract code snippets and context
                code_snippets = []
                file_paths = set()
                for record in records:
                    for key, value in record.items():
                        if isinstance(value, str):
                            if any(code_term in key.lower() for code_term in ['code', 'implementation', 'source']):
                                code_snippets.append(value)
                            elif 'path' in key.lower():
                                file_paths.add(value)

                if not records:
                    return "No relevant code found."

                # Format the response
                response_parts = []
                if file_paths:
                    response_parts.append("Relevant files:\n" + "\n".join(f"- {path}" for path in file_paths))
                if code_snippets:
                    response_parts.append("Code snippets:\n```python\n" + "\n\n".join(code_snippets) + "\n```")

                return "\n\n".join(response_parts)

        except Neo4jError as e:
            logger.error(f"Database error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise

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
        return AIMessage(content=result)
    except Exception as e:
        logger.error(f"Tool error: {e}")
        return AIMessage(content=f"Error querying the knowledge graph: {str(e)}")