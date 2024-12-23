from codegraph.neo4j_connection import Neo4jConnection
from codegraph.schema_manager import SchemaManager
from codegraph.indexing.shallow_indexer import shallow_index_codebase
from codegraph.indexing.deep_indexer import complete_cross_file_relationships
from codegraph.utils.code_storage import CodeStorage, read_file_content
from codegraph.utils.logger import logger
from codegraph.config import CODEBASE_PATH
from codegraph.storm_workflow import STORMWorkflow
from dotenv import load_dotenv

def main():
    logger.info("Starting CODEXGRAPH system initialization...")
    load_dotenv()
    conn = Neo4jConnection()
    schema_mgr = SchemaManager(conn)
    schema_mgr.create_constraints()

    code_storage = CodeStorage()

    # Phase 1: Shallow indexing
    shallow_index_codebase(conn, CODEBASE_PATH, code_storage)

    # Phase 2: Deep indexing
    complete_cross_file_relationships(conn)

    file_path = "./codegraph/storm_workflow.py"
    topic = "This is a codebase that generates a knowledge graph given a codebase by parsing it using a multi LLM Agent architecture. It then uses more agents in a workflow called storm to generate documentation for any given file using another multi-LLM agentic system. The file path is ./codegraph/storm_workflow.py and the file name is storm_workflow"
    file_content = read_file_content(file_path)
    workflow = STORMWorkflow(topic, conn, file_path, file_content)
    outline = workflow.run()
    print("Generated outline:", outline)

    conn.close()

if __name__ == "__main__":
    main()
