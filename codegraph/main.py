from codegraph.neo4j_connection import Neo4jConnection
from codegraph.schema_manager import SchemaManager
from codegraph.indexing.shallow_indexer import shallow_index_codebase
from codegraph.indexing.deep_indexer import complete_cross_file_relationships
from codegraph.utils.code_storage import CodeStorage
from codegraph.utils.logger import logger
from codegraph.config import CODEBASE_PATH

from codegraph.agents.primary_agent import PrimaryAgent
from codegraph.agents.translation_agent import TranslationAgent
from codegraph.agents.refinement_agent import RefinementAgent
from codegraph.agents.iterative_agent import IterativePipeline

def main():
    logger.info("Starting CODEXGRAPH system initialization...")
    conn = Neo4jConnection()
    schema_mgr = SchemaManager(conn)
    schema_mgr.create_constraints()

    code_storage = CodeStorage()

    # Phase 1: Shallow indexing
    shallow_index_codebase(conn, CODEBASE_PATH, code_storage)

    # Phase 2: Deep indexing
    complete_cross_file_relationships(conn)

    # Set up agents
    translation_agent = TranslationAgent()
    primary_agent = PrimaryAgent(conn, translation_agent)
    refinement_agent = RefinementAgent()
    pipeline = IterativePipeline(primary_agent, refinement_agent)

    # Example query
    question = "List all MODULE nodes in the database."
    results = pipeline.solve(question)
    logger.info(f"Results: {results}")

    conn.close()

if __name__ == "__main__":
    main()
