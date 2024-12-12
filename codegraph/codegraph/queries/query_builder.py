import os
import openai
from ..utils.logger import logger

openai.api_key = os.getenv("OPENAI_API_KEY")

def build_query_from_nl(natural_language_str):
    """
    Transforms a natural language query into a Cypher query using an LLM-based translation (OpenAI GPT-4).
    """
    cypher_query = llm_translate_query(natural_language_str)

    # Perform basic validation or fallback if needed.
    if not cypher_query.strip().lower().startswith("match"):
        # If the LLM failed to produce a valid query, fallback to a default.
        logger.warning("LLM did not return a valid Cypher query, using fallback.")
        cypher_query = "MATCH (n) RETURN n LIMIT 10"

    return cypher_query

def llm_translate_query(nl_query: str) -> str:
    """
    Calls OpenAI GPT-4 to translate the user's natural language query into a Cypher query.

    In this production-oriented placeholder:
    - We send a system message explaining the role and a user message with the NL query.
    - The LLM is instructed to return only the Cypher query without additional explanations.
    """

    prompt = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant that converts natural language questions about a code graph into Cypher queries. "
                "The code graph is stored in Neo4j, and you must return a valid Cypher query without explanations or additional text. "
                "The query should reflect the user's request as closely as possible."
            )
        },
        {
            "role": "user",
            "content": nl_query
        }
    ]

    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=prompt,
            temperature=0.1,
            max_tokens=200,
            n=1,
            stop=None
        )

        # Extract the content of the assistant's reply
        cypher_query = response["choices"][0]["message"]["content"].strip()
        logger.info("LLM produced Cypher query successfully.")
        return cypher_query

    except Exception as e:
        logger.error(f"Error calling OpenAI API: {e}")
        # Fallback to a default query if the call fails
        return "MATCH (n) RETURN n LIMIT 10"
