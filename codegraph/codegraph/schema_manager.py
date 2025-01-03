from .neo4j_connection import Neo4jConnection
from .utils.logger import logger

class SchemaManager:
    """Manages Neo4j schema constraints and indexes."""

    def __init__(self, conn: Neo4jConnection):
        self.conn = conn

    def create_constraints(self):
        queries = [
            #"CREATE CONSTRAINT IF NOT EXISTS FOR (m:MODULE) REQUIRE m.name IS UNIQUE",
            #"CREATE CONSTRAINT IF NOT EXISTS FOR (c:CLASS) REQUIRE c.name IS UNIQUE"
        ]
        for cql in queries:
            self.conn.execute(cql)
        logger.info("Schema constraints created.")
