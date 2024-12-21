import os
import openai
from ..utils.logger import logger

openai.api_key = os.getenv("OPENAI_API_KEY")

# A detailed schema description to guide the LLM:
SCHEMA_INFO = """
SCHEMA:
Node Labels and their relevant properties:
- MODULE: {name, file_path}
- CLASS: {name, file_path, code_ref}
- METHOD: {name, class, file_path, signature, code_ref}
- FUNCTION: {name, file_path, signature, code_ref}
- GLOBAL_VARIABLE: {name, file_path}
- NOTE: {uuid, text, kind}

Relationships:
- (MODULE)-[:CONTAINS]->(CLASS|FUNCTION|GLOBAL_VARIABLE)
- (CLASS)-[:HAS_METHOD]->(METHOD)
- (CLASS)-[:INHERITS]->(CLASS)
- (FUNCTION)-[:CALLS]->(FUNCTION)
- (Any symbol)-[:HAS_NOTE]->(NOTE)

Do NOT reference FIELD, HAS_FIELD, USES, TESTS, parameters, returnType, comments, docstrings or other non-existent properties/relationships.
ONLY use the node labels and relationships listed above.
"""

def translate_query(natural_language_query):
    """
    Translate the user's natural language query into a Cypher query using the LLM.
    We provide the SCHEMA_INFO as a system context so the LLM knows what is valid.
    """
    logger.info(f"Translating query via LLM: {natural_language_query}")

    prompt_messages = [
        {
            "role": "system",
            "content": SCHEMA_INFO.strip()
        },
        {
            "role": "user",
            "content": f'User query: "{natural_language_query}"\n\nGenerate a Cypher query that uses only the available node labels, properties, and relationships described in the schema. Do not use any unavailable labels, properties, or relationships.'
        }
    ]

    cypher_query = call_llm_for_cypher(prompt_messages)
    logger.info(f"LLM produced Cypher query successfully: {cypher_query}")
    return cypher_query

def call_llm_for_cypher(messages):
    """
    Calls the OpenAI API (GPT-4) to produce a Cypher query given the schema and user query.
    """
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=messages,
            temperature=0.0,  # reduce creativity, stick to facts
            max_tokens=300,
            n=1,
            stop=None
        )
        # The LLM should return a Cypher query as a plain text.
        # Extract the content of the assistant's message:
        content = response["choices"][0]["message"]["content"].strip()
        # Ideally, the LLM returns a query directly. If it adds explanation, you might need to parse out the query.
        # We'll assume it returns a clean Cypher query.
        return content
    except Exception as e:
        logger.error(f"Error calling LLM for cypher: {e}")
        # Fallback to a simple query if there's an error
        return "MATCH (m:MODULE)-[:CONTAINS]->(c:CLASS) RETURN c LIMIT 10"

