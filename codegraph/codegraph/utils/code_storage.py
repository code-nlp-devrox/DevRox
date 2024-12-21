import os
from ..config import CODE_SNIPPET_STORAGE_PATH
from ..utils.logger import logger

class CodeStorage:
    """Responsible for storing and retrieving code snippets referenced in the graph."""

    def __init__(self, storage_path=CODE_SNIPPET_STORAGE_PATH):
        self.storage_path = storage_path
        os.makedirs(self.storage_path, exist_ok=True)

    def store_code_snippet(self, filepath, start_line, end_line):
        """Store code snippet and return a reference index."""
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
        snippet = lines[start_line - 1:end_line]
        snippet_str = "".join(snippet)

        # Create a unique key
        key = f"{os.path.basename(filepath)}_{start_line}_{end_line}.txt"
        snippet_file = os.path.join(self.storage_path, key)
        with open(snippet_file, "w", encoding="utf-8") as sf:
            sf.write(snippet_str)
        logger.debug(f"Stored code snippet for {filepath}:{start_line}-{end_line}")
        return key

    def retrieve_code_snippet(self, key):
        """Retrieve previously stored code snippet by key."""
        snippet_file = os.path.join(self.storage_path, key)
        if not os.path.exists(snippet_file):
            logger.error(f"Snippet not found: {key}")
            return None
        with open(snippet_file, "r", encoding="utf-8") as sf:
            return sf.read()

def read_file_content(file_path):

    with open(file_path, 'r') as file:

        content = file.read()

    return content