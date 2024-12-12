import os
import openai
from ..utils.logger import logger

openai.api_key = os.getenv("OPENAI_API_KEY")

class TranslationAgent:
    """
    The TranslationAgent uses an LLM (OpenAI GPT-4) to convert natural language queries
    into Cypher queries for the knowledge graph.
    """

    def __init__(self, model="gpt-4"):
        self.model = model

    def translate_query(self, natural_language_query):
        """
        Calls an LLM model (GPT-4) to translate a natural language query into Cypher.
        If the LLM doesn't produce a valid query, falls back to a default.
        """
        logger.info(f"Translating query via LLM: {natural_language_query}")
        cypher_query = self._llm_translate_query(natural_language_query)

        # Basic validation
        if not cypher_query.strip().lower().startswith("match"):
            logger.warning("LLM did not return a valid Cypher query, using fallback.")
            cypher_query = "MATCH (n) RETURN n LIMIT 10"

        return cypher_query

    def _llm_translate_query(self, nl_query: str) -> str:
        """
        Calls OpenAI's ChatCompletion API with GPT-4 to translate the NL query.
        """
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are an AI assistant that converts natural language questions "
                    "about a code graph into Cypher queries. The code graph is stored in Neo4j. "
                    "Return only the Cypher query without explanations."
                )
            },
            {
                "role": "user",
                "content": nl_query
            }
        ]

        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=prompt,
                temperature=0.1,
                max_tokens=200,
                system_message=(
                    "You are an AI assistant that converts natural language questions about a code graph into Cypher queries. "
                    "The code graph is stored in Neo4j. "
                    "Available node labels: MODULE, CLASS, METHOD, FUNCTION, FIELD, GLOBAL_VARIABLE. "
                    "Available relationships: CONTAINS, INHERITS, HAS_METHOD, HAS_FIELD, USES. "
                    "MODULE nodes have a 'name' property to identify the module. "
                    "Classes are linked to their module by a CONTAINS relationship: (m:MODULE)-[:CONTAINS]->(c:CLASS). "
                    "Methods and fields are related to classes by HAS_METHOD and HAS_FIELD. "
                    "Given a user query, produce a Cypher query that correctly uses these labels and relationships. "
                    "Return only the Cypher query without explanations."
                )
            )
            cypher_query = response["choices"][0]["message"]["content"].strip()
            logger.info("LLM produced Cypher query successfully.")
            return cypher_query
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {e}")
            # Fallback query
            return "MATCH (n) RETURN n LIMIT 10"
