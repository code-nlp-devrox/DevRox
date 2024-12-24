from langchain_openai import ChatOpenAI
from ..utils.logger import logger
from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field

class SearchQuery(BaseModel):
    search_query: str = Field(
        None,
        description="Generate a string Neo4j Knowledge Graph query. It should be in the right output format so it can be executed as a query directly."
    )

# A detailed schema description to guide the LLM:
SCHEMA_INFO = """
# Neo4j Knowledge Graph Schema

This schema covers a Python codebase, storing **entire code** on each relevant node and capturing **cross-file references** so you can query the entire codebase holistically.

## Nodes

### 1. MODULE
- **name** (string): A human-readable name or identifier for the module (often the file stem).
- **file_path** (string): The full filesystem path to the `.py` file.
- **code** (string): The **entire source code** for the file.
- **docstring** (optional string): The top-level docstring if it exists.

**Purpose:**  
Represents a single `.py` file. Storing the entire file content makes it possible to reconstruct or analyze the code in detail.

---

### 2. CLASS
- **name** (string): The class name (e.g., `MyClass`).
- **file_path** (string): The file path to the module in which it’s defined.
- **code** (string): The **entire code snippet** representing this class, including its definition body.
- **docstring** (optional string): The docstring if present inside the class.

**Purpose:**  
Captures a Python class, including its body. The `file_path` helps you locate which module the class belongs to; the `name` identifies the symbol in queries.

---

### 3. METHOD
- **name** (string): The method name (e.g., `some_method`).
- **class** (string): The name of the class that owns this method.
- **file_path** (string): The file path for the module containing this class and method.
- **signature** (string): The method’s signature (parameters, default values, etc.).
- **code** (string): The **entire code** of the method body.
- **docstring** (optional string): Docstring if defined within the method.

**Purpose:**  
Represents an individual method inside a class, storing the entire body for analysis or documentation.

---

### 4. FUNCTION
- **name** (string): The function’s name.
- **file_path** (string): The file path for the module in which it’s defined.
- **signature** (string): The function’s signature.
- **code** (string): The **entire function code**.
- **docstring** (optional string): The function-level docstring if present.

**Purpose:**  
Captures a top-level or nested function, including its parameters and body.

---

### 5. GLOBAL_VARIABLE
- **name** (string): The variable name (e.g., `CONFIG`).
- **file_path** (string): The file path for the module in which it’s defined.
- **code** (optional string): If you’d like to store the exact line(s) or snippet where it’s declared.

**Purpose:**  
Represents any global or module-level variable. Optional code storage if you parse the exact snippet.

---

### 6. PACKAGE
- **name** (string): The name of an external package or library, e.g. `"requests"`, `"numpy"`, etc.

**Purpose:**  
When a module imports a library, this node is used to represent that external package.

---

### 7. NOTE
- **uuid** (string): Unique identifier (often a UUID).
- **text** (string): The textual content (could be a docstring, comment, or annotation).
- **kind** (string): The note’s classification (e.g., `"docstring"`, `"comment"`, `"TODO"`, etc.).

**Purpose:**  
Allows attaching any note/comment to a node (module, class, function, method, etc.) for extra context.

---

### 8. IMPORTED_SYMBOL (Optional Enhancement)
- **symbol_name** (string): The name of an imported symbol (e.g. `MyClass` or `my_function`).
- **alias** (optional string): Alias used in `import X as Y`.
- **source_module** (string): The name or file path of the module from which it’s imported.
- **code** (optional string): The snippet of the import statement.

**Purpose:**  
If you parse named imports thoroughly (e.g., `from utils import my_function`), you can store each imported symbol as a separate node. This can be connected with edges to the module that imported it and the module that defined it. (Some setups prefer a simpler approach: see `IMPORTS` edges below.)

---

## Relationships

### 1. (MODULE)-[:CONTAINS]->(CLASS|FUNCTION|GLOBAL_VARIABLE)
**Meaning:**  
A `.py` file **contains** classes, functions, and global variables.  
```mermaid
m:MODULE --> CONTAINS --> c:CLASS
m:MODULE --> CONTAINS --> f:FUNCTION
m:MODULE --> CONTAINS --> gv:GLOBAL_VARIABLE
"""

def translate_query(natural_language_query):
    """
    Translate the user's natural language query into a Cypher query using the LLM.
    We provide the SCHEMA_INFO as a system context so the LLM knows what is valid.
    """
    logger.info(f"Translating query via LLM: {natural_language_query}")

    prompt_messages = [
        (
            "system",
            f'User query in natural language: "{natural_language_query}"\n\nGenerate a Cypher query that uses only the available node labels, properties, and relationships described in the schema. Do not use any unavailable labels, properties, or relationships. Only retrieve things that are asked for in the natural language question by the user. This is the schema of the knowledge graph - {SCHEMA_INFO}. Make sure to retrieve the code for the relevant entities.',
        ),
    ]
    cypher_query = call_llm_for_cypher(prompt_messages)
    logger.info(f"LLM produced Cypher query successfully: {cypher_query} for prompt message: {prompt_messages}")
    return cypher_query

def call_llm_for_cypher(messages):
    """
    Calls the OpenAI API (GPT-4) to produce a Cypher query given the schema and user query.
    """
    llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(SearchQuery)
    try:
        response = llm.invoke(messages)
        # The LLM should return a Cypher query as a plain text.
        # Extract the content of the assistant's message:
        content = response.content
        # Ideally, the LLM returns a query directly. If it adds explanation, refinement agent should fix it.
        # We'll assume it returns a clean Cypher query.
        return content
    except Exception as e:
        logger.error(f"Error calling LLM for cypher: {e}")
        # Fallback to a simple query if there's an error
        return ""

