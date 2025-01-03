from neo4j import GraphDatabase
import os
from .config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

class Neo4jConnection:
    def __init__(self, uri = NEO4J_URI, user = NEO4J_USER, password = NEO4J_PASSWORD):
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self._driver.close()

    def execute(self, query, params=None):
        with self._driver.session() as session:
            result = session.run(query, params or {})
            return list(result)
