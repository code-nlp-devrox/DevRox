import os
from ..utils.logger import logger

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

    # Construct the prompt:
    # First, present the schema as a system-level constraint.
    # Then append the user’s query and instruct the LLM to produce a Cypher query aligned with the schema.
    prompt = f"""{SCHEMA_INFO}

User query: "{natural_language_query}"

Generate a Cypher query that uses only the available node labels, properties, and relationships described in the schema. Do not use any unavailable labels, properties, or relationships.
"""

    # Here you call your LLM. This depends on your implementation. For example:
    # cypher_query = call_llm_api(prompt)
    # We'll just simulate a function you already have:

    cypher_query = call_llm_for_cypher(prompt)  # You must define or already have this function
    logger.info("LLM produced Cypher query successfully.")
    return cypher_query

def call_llm_for_cypher(prompt):
    # Implement your LLM call. For example, using openai or another service.
    # Return the string of a generated Cypher query.
    # This is a placeholder implementation.
    return "MATCH (m:MODULE)-[:CONTAINS]->(c:CLASS) RETURN c LIMIT 10"
