import os
from utils.parsing_utils import parse_python_file

class CodeParsingAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()
        self.code_elements = []

    def parse_codebase(self, codebase_path):
        for root, dirs, files in os.walk(codebase_path):
            for file in files:
                if file.endswith('.py'):
                    file_path = os.path.join(root, file)
                    elements = parse_python_file(file_path)
                    self.code_elements.extend(elements)
        # Store code elements in LangGraph context
        self.langgraph.context['code_elements'] = self.code_elements
