from codegraph.utils.logger import logger
from codegraph.storm_workflow import STORMWorkflow
from dotenv import load_dotenv
import os
import sys

def main():

    # Initialize env variables
    load_dotenv()

    default_repo_path = os.path.dirname(os.path.abspath(__file__))

    if len(sys.argv) > 1:
        codebase_path = sys.argv[1]
        logger.info(f"Using user-provided codebase path: {codebase_path}")
    else:
        codebase_path = default_repo_path
        logger.info(f"No codebase path argument provided; using default: {codebase_path}")

    # Start STORM Documentation Workflow
    file_path = "./codegraph/perspective_agent.py"
    topic = "This is a codebase that generates a knowledge graph given a codebase by parsing it using a multi LLM Agent architecture. It then uses more agents in a workflow called storm to generate documentation for any given file using another multi-LLM agentic system. The file path is ./codegraph/perspective_agent.py and the file name is 'perspective_agent'. Do not use any other name to find the module node."
    file_content = read_file_content(file_path)
    workflow = STORMWorkflow(topic, file_path, file_content)
    outline = workflow.run()
    print("Generated outline:", outline)

def read_file_content(file_path):
    """Reads the content of a file.

    Args:
        file_path (str): The path to the file.

    Returns:
        str: The content of the file.
    """

    try:
        with open(file_path, 'r') as file:
            content = file.read()
        return content
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None

if __name__ == "__main__":
    main()
