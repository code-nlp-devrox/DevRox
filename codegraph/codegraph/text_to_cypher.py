import os
from langchain.chains import GraphCypherQAChain
from langchain_community.graphs import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts.prompt import PromptTemplate
from .config import SCHEMA_INFO
from langchain_core.tools import tool


@tool
def text_to_cypher(nl_query, max_retries=3):
    """convert nl queries to cypher queries"""
    graph = Neo4jGraph(url=os.environ['NEO4J_URI'], username=os.environ['NEO4J_USER'],
                       password=os.environ['NEO4J_PASSWORD'])

    def create_prompt(error_context=""):
        base_template = """Task:Generate Cypher statement to query a graph database.
        Instructions:
        Use only the provided relationship types and properties in the schema.
        You goal is to answer a question posed by the interviewer based on the code stored in the retrieved nodes. You can use DEPENDS_ON edge to figure out which modules/files are dependent on this given file. You can also use DEPENDS_ON edge to find the dependency files/modules for this given module/file. Use the REEXPORTS edge to answer questions about the symbols re-exported from other files in the codebase and the CONTAINS edge to answer questions about the symbols contained in the file.
        Also use REEXPORTS edge to figure out where the symbols contained in the file are re-exported to.   
        Do not use any other relationship types or properties that are not provided.
        Schema:
        {schema}
        Note: Do not include any explanations or apologies in your responses.
        Do not respond to any questions that might ask anything else than for you to construct a Cypher statement.
        Do not include any text except the generated Cypher statement.

        The question is:
        {query}
        
        """ + error_context + """

        Important: In the generated Cypher query, the RETURN statement must explicitly include the property values used in the query's filtering condition, alongside the main information requested from the original question.
        """
        return PromptTemplate(input_variables=["schema", "query"], template=base_template)

    graph.refresh_schema()
    last_error = None

    for attempt in range(max_retries):
        try:
            error_context = f"\nPrevious error from attempt {attempt}: {last_error}\nPlease fix the error and regenerate the query." if last_error else ""
            prompt = create_prompt(error_context)
            print(f"error context for retry {error_context}")
            chain = GraphCypherQAChain.from_llm(
                cypher_prompt=prompt,
                llm=ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0),
                cypher_llm=ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0),
                graph=graph,
                verbose=True,
                allow_dangerous_requests=True,
                validate_cypher=True
            )

            return chain.run({
                'schema': SCHEMA_INFO,
                'query': nl_query,
            })

        except Exception as e:
            last_error = str(e)
            if attempt == max_retries - 1:
                return ("Failed to generate Cypher query for the KG after " + str(max_retries) + " attempts. Please ask a simpler question.")