import os
from dotenv import load_dotenv

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
CODEBASE_PATH = os.getenv("CODEBASE_PATH", "./codebase")
CODE_SNIPPET_STORAGE_PATH = os.getenv("CODE_SNIPPET_STORAGE_PATH", "./snippet_storage")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2")
TOKENIZERS_PARALLELISM=True
retrieval_error_str = "Having trouble retrieving relevant context from Knowledge Graph for this question. Please ask a different question to broaden your understanding of the file."

# A detailed schema of the KG
SCHEMA_INFO = """
This schema covers a Python codebase, storing entire code on each relevant node and capturing cross-file references so you can query the entire codebase holistically.

Node Labels:

1. REPOSITORY
Properties:
- high-level documentation: 
- name: String (GitHub repository name)
- url: String (GitHub URL)
- branch: String (branch name)
- indexed_at: String (ISO formatted datetime)
- forks
- file_count
- last_updated
- indexed_at
- created_at
- language

2. MODULE
Properties:
- id: UUID (unique)
- name: String (module import path)
- file_path: String (full path)
- code: String (source code)
- documentation: String (Detailed explanation of the code in the file.)

3. CLASS
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- code: String (source code)

4. METHOD
Properties:
- id: UUID (unique)
- name: String
- class_id: String (reference to parent class)
- file_path: String
- signature: String (parameter signature)
- code: String (source code)

5. FUNCTION
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- signature: String (parameter signature)
- code: String (source code)

Relationships:

1. (REPOSITORY)-[:CONTAINS]->(MODULE)
Properties: None
Links the repository to all modules in the codebase.

2. (MODULE)-[:CONTAINS]->(CLASS|FUNCTION)
Properties: None
Represents the classes and functions directly contained in the module.

3. (CLASS)-[:HAS_METHOD]->(METHOD)
Properties: None
Links methods to their parent class.

4. (MODULE)-[:REEXPORTS]->(CLASS|FUNCTION|METHOD)
Properties: None
Tracks re-exported symbols from other files in the codebase.

5. (MODULE)-[:DEPENDS_ON]->(MODULE)
Properties: None
Indicates that one module depends on another module through imports.
"""