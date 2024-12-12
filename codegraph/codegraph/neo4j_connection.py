from neo4j import GraphDatabase
from .config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from .utils.logger import logger


class Neo4jConnection:
    """Handles the connection to the Neo4j database and query execution."""

    def __init__(self, uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD):
        if not all([uri, user, password]):
            raise ValueError("Missing Neo4j configuration values.")
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        logger.info("Neo4j connection initialized.")

    def close(self):
        self.driver.close()
        logger.info("Neo4j connection closed.")

    def execute(self, query, parameters=None):
        """
        Execute a Cypher query and return the results as a list of dictionaries.
        By consuming the result here, we avoid ResultConsumedError later.
        """
        with self.driver.session() as session:
            logger.debug(f"Executing query: {query} with params: {parameters}")
            result = session.run(query, parameters or {})

            # Convert the result to a list of dictionaries right here
            records = [record.data() for record in result]

            return records
