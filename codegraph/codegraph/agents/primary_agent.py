from ..utils.logger import logger
import os
from langchain.chains import GraphCypherQAChain
from langchain_community.graphs import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_core.prompts.prompt import PromptTemplate
from .config import SCHEMA_INFO

class PrimaryAgent:
    def __init__(self, nl_query):
        self.nl_query = nl_query

    def answer_question(self):
        logger.info(f"PrimaryAgent received question: {self.nl_query}")
        graph = Neo4jGraph(url=os.environ['NEO4J_URI'], username=os.environ['NEO4J_USER'],
                           password=os.environ['NEO4J_PASSWORD'])

        CYPHER_GENERATION_TEMPLATE = """Task:Generate Cypher statement to query a graph database.
            Instructions:
            Use only the provided relationship types and properties in the schema.
            Do not use any other relationship types or properties that are not provided.
            Schema:
            {schema}
            Note: Do not include any explanations or apologies in your responses.
            Do not respond to any questions that might ask anything else than for you to construct a Cypher statement.
            Do not include any text except the generated Cypher statement.

            The question is:
            {question} 

            Important: In the generated Cypher query, the RETURN statement must explicitly include the property values used in the query's filtering condition, alongside the main information requested from the original question.

            """

        CYPHER_GENERATION_PROMPT = PromptTemplate(
            input_variables=["schema", "query"], template=CYPHER_GENERATION_TEMPLATE
        )

        graph.refresh_schema()
        chain = GraphCypherQAChain.from_llm(
            cypher_prompt=CYPHER_GENERATION_PROMPT, llm=ChatOpenAI(temperature=0, model="gpt-4o"),
            cypher_llm=ChatOpenAI(temperature=0, model="gpt-4o"), graph=graph, verbose=True,
            allow_dangerous_requests=True
        )
        response = chain.run({'schema': SCHEMA_INFO, 'query': self.nl_query})
        return response

