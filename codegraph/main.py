from codegraph.neo4j_connection import Neo4jConnection
from codegraph.schema_manager import SchemaManager
from codegraph.indexing.shallow_indexer import shallow_index_codebase
from codegraph.indexing.deep_indexer import complete_cross_file_relationships
from codegraph.utils.code_storage import CodeStorage, read_file_content
from codegraph.utils.logger import logger
from codegraph.config import CODEBASE_PATH
from codegraph.storm_workflow import STORMWorkflow
from dotenv import load_dotenv
import os

def main():

    # 1) Initialize Neo4j connection
    load_dotenv()

    logger.info("Starting CODEXGRAPH system initialization...")
    conn = Neo4jConnection()

    # 2) Possibly create or drop constraints
    _setup_constraints(conn)

    # 3) Path to your Python code
    PATH = CODEBASE_PATH

    # 4) Shallow indexing
    shallow_index_codebase(conn, PATH)

    # 5) Deep indexing
    complete_cross_file_relationships(conn)

    # 6) Generate outline
    file_path = "./codegraph/perspective_agent.py"
    topic = "This is a codebase that generates a knowledge graph given a codebase by parsing it using a multi LLM Agent architecture. It then uses more agents in a workflow called storm to generate documentation for any given file using another multi-LLM agentic system. The file path is ./codegraph/perspective_agent.py and the file name is perspective_agent"
    file_content = read_file_content(file_path)
    workflow = STORMWorkflow(topic, conn, file_path, file_content)
    outline = workflow.run()
    print("Generated outline:", outline)

    conn.close()

def _setup_constraints(conn):
    """
    Create composite constraints so we don't get collisions on (CLASS {name}) alone.
    """
    # Example usage:
    # conn.execute("DROP CONSTRAINT class_name_unique IF EXISTS;")
    # conn.execute("""
    # CREATE CONSTRAINT class_composite_unique
    # FOR (c:CLASS)
    # REQUIRE (c.name, c.declared_in) IS UNIQUE
    # """)
    pass

if __name__ == "__main__":
    main()
