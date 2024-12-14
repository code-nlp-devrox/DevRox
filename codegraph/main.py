# main.py

from codegraph.neo4j_connection import Neo4jConnection
from codegraph.schema_manager import SchemaManager
from codegraph.indexing.shallow_indexer import shallow_index_codebase
from codegraph.indexing.deep_indexer import complete_cross_file_relationships
from codegraph.utils.code_storage import CodeStorage
from codegraph.utils.logger import logger
from codegraph.config import CODEBASE_PATH
from codegraph.agents.description_agent import DescriptionAgent
from codegraph.description_workflow import TopologicalDescriptionWorkflow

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

    description_agent = DescriptionAgent()
    repo_desc = "This repository consists files responsible for taking a codebase and converting its code into a knowledge graph. Then this knowledge graph can be queried with the help of LLM agents working together to answer questions about the codebase."
    workflow = TopologicalDescriptionWorkflow(conn, description_agent, repo_description=repo_desc)
    workflow.describe_all_nodes()

    conn.close()

if __name__ == "__main__":
    main()
