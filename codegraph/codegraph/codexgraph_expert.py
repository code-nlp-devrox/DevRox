from .agents.primary_agent import PrimaryAgent
from .agents.refinement_agent import RefinementAgent
from .agents.iterative_agent import IterativePipeline
from .utils.logger import logger

class CodexgraphExpert:
    def __init__(self, conn):
        # Set up the old agent pipeline
        self.primary_agent = PrimaryAgent(conn)
        self.refinement_agent = RefinementAgent()
        self.iterative_pipeline = IterativePipeline(self.primary_agent, self.refinement_agent)

    def query_classes(self, file_path):
        # Create a natural language query that the iterative pipeline can handle
        nl_query = f"List all classes defined in module with file path {file_path}."
        logger.info(f"CodexgraphExpert: querying classes with NL: {nl_query}")
        return self.iterative_pipeline.solve(nl_query)

    def query_functions(self, file_path):
        nl_query = f"List all functions defined in module with file path {file_path}."
        logger.info(f"CodexgraphExpert: querying functions with NL: {nl_query}")
        return self.iterative_pipeline.solve(nl_query)

    def query_docstring(self, name, file_path, node_type):
        nl_query = f"Retrieve the docstring of the {node_type.lower()} '{name}' in {file_path}."
        logger.info(f"CodexgraphExpert: querying docstring with NL: {nl_query}")
        return self.iterative_pipeline.solve(nl_query)

    def query_calls(self, name, file_path, node_type):
        nl_query = f"Who calls the {node_type.lower()} '{name}' in {file_path}?"
        logger.info(f"CodexgraphExpert: querying calls with NL: {nl_query}")
        return self.iterative_pipeline.solve(nl_query)
