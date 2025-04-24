import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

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

# Default LLM provider to use - can be set as environment variable
DEFAULT_LLM_PROVIDER = os.getenv("DEFAULT_LLM_PROVIDER", "anthropic").lower()

# Default LLM configuration for Anthropic Claude
DEFAULT_CLAUDE_MODEL = "claude-3-5-sonnet-20240620"
DEFAULT_CLAUDE_TEMPERATURE = 0
DEFAULT_CLAUDE_MAX_TOKENS = 8000

# Default LLM configuration for OpenAI
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_OPENAI_TEMPERATURE = 0
DEFAULT_OPENAI_MAX_TOKENS = None
DEFAULT_OPENAI_TIMEOUT = None
DEFAULT_OPENAI_MAX_RETRIES = 2

def get_llm_attribute(llm, attr_name, default="Not available"):
    """
    Safely get an attribute from an LLM object, with fallback to default value.
    Handles different attribute locations between ChatOpenAI and ChatAnthropic.
    
    Args:
        llm: The LLM instance
        attr_name: The name of the attribute to access
        default: Default value to return if attribute is not found
        
    Returns:
        The attribute value or the default value
    """
    try:
        return getattr(llm, attr_name)
    except (AttributeError, TypeError):
        # For ChatOpenAI, some attributes might be in client configuration
        if isinstance(llm, ChatOpenAI) and hasattr(llm, 'client'):
            try:
                # Try to access from client configuration if available
                return getattr(llm.client, attr_name, default)
            except (AttributeError, TypeError):
                pass
        return default

def get_model_name(llm):
    """
    Get the model name from either ChatAnthropic or ChatOpenAI instance.
    This handles the difference in attribute naming between the two LLM providers.
    
    Args:
        llm: Either a ChatAnthropic or ChatOpenAI instance
        
    Returns:
        str: The name of the model being used
    """
    if isinstance(llm, ChatAnthropic):
        return llm.model
    elif isinstance(llm, ChatOpenAI):
        return llm.model_name
    else:
        return "Unknown model"

def get_llm(model_name=None, temperature=None, max_tokens=None, provider=None, **kwargs):
    """
    Unified LLM factory function that creates and returns an LLM instance based on the specified
    provider or the default provider from environment variables.
    
    Args:
        model_name (str): The name of the model to use
        temperature (float): The temperature parameter for generation (0-1)
        max_tokens (int): The maximum number of tokens to generate
        provider (str): 'anthropic' or 'openai' to specify which provider to use
        **kwargs: Additional keyword arguments to pass to the specific provider's function
        
    Returns:
        An LLM instance (either ChatAnthropic or ChatOpenAI)
    """
    # Determine which provider to use
    provider = provider or DEFAULT_LLM_PROVIDER
    
    if provider == "anthropic":
        return get_claude_llm(
            model_name=model_name or DEFAULT_CLAUDE_MODEL,
            temperature=temperature if temperature is not None else DEFAULT_CLAUDE_TEMPERATURE,
            max_tokens=max_tokens or DEFAULT_CLAUDE_MAX_TOKENS,
            **kwargs
        )
    elif provider == "openai":
        return get_openai_llm(
            model_name=model_name or DEFAULT_OPENAI_MODEL,
            temperature=temperature if temperature is not None else DEFAULT_OPENAI_TEMPERATURE,
            max_tokens=max_tokens,  # allow None as valid value
            **kwargs
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}. Use 'anthropic' or 'openai'.")

def get_claude_llm(model_name=DEFAULT_CLAUDE_MODEL, temperature=DEFAULT_CLAUDE_TEMPERATURE, max_tokens=DEFAULT_CLAUDE_MAX_TOKENS):
    """
    Creates and returns a configured ChatAnthropic instance with the specified parameters.
    
    Args:
        model_name (str): The name of the Claude model to use
        temperature (float): The temperature parameter for generation (0-1)
        max_tokens (int): The maximum number of tokens to generate
        
    Returns:
        ChatAnthropic: A configured ChatAnthropic instance
    """
    return ChatAnthropic(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )

def get_openai_llm(
    model_name=DEFAULT_OPENAI_MODEL, 
    temperature=DEFAULT_OPENAI_TEMPERATURE, 
    max_tokens=DEFAULT_OPENAI_MAX_TOKENS,
    timeout=DEFAULT_OPENAI_TIMEOUT,
    max_retries=DEFAULT_OPENAI_MAX_RETRIES,
    api_key=None,
    base_url=None,
    organization=None
):
    """
    Creates and returns a configured ChatOpenAI instance with the specified parameters.
    
    Args:
        model_name (str): The name of the OpenAI model to use
        temperature (float): The temperature parameter for generation (0-1)
        max_tokens (int): The maximum number of tokens to generate
        timeout (int): Timeout in seconds for the API call
        max_retries (int): Maximum number of retries for failed API calls
        api_key (str): OpenAI API key (defaults to environment variable if None)
        base_url (str): Custom base URL for API calls
        organization (str): OpenAI organization ID
        
    Returns:
        ChatOpenAI: A configured ChatOpenAI instance
    """
    kwargs = {
        "model": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "max_retries": max_retries
    }
    
    # Add optional parameters only if they're provided
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    if organization:
        kwargs["organization"] = organization
        
    return ChatOpenAI(**kwargs)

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

# JavaScript/TypeScript knowledge graph schema
JS_TS_SCHEMA_INFO = """
This schema covers a JavaScript/TypeScript codebase, storing entire code on each relevant node and capturing imports/exports and cross-file references to provide a complete picture of the codebase structure.

Node Labels:

1. REPOSITORY
Properties:
- id: UUID (unique)
- name: String (GitHub repository name)
- full_name: String (Owner/repo format)
- description: String (Repository description)
- url: String (GitHub URL)
- branch: String (branch name)
- indexed_at: String (ISO formatted datetime)
- stars: Integer (GitHub stars count)
- forks: Integer (GitHub forks count)
- language: String (Primary repository language)
- created_at: String (Creation timestamp)
- updated_at: String (Last update timestamp)
- stats: Object (Contains fileCount, classCount, functionCount, methodCount, totalSymbols)

2. FILE
Properties:
- id: UUID (unique)
- name: String (file path in dot notation)
- file_path: String (full path within repo)
- code: String (source code)

3. CLASS
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- code: String (source code)
- is_component: Boolean (whether it's a UI component)
- super_class: String (name of parent class if any)

4. METHOD
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- code: String (source code)
- signature: String (parameter signature)
- class_id: String (reference to parent class)
- is_static: Boolean
- is_constructor: Boolean

5. FUNCTION
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- code: String (source code)
- signature: String (parameter signature)
- is_arrow_function: Boolean
- is_component: Boolean (whether it's a UI component)

6. MISSING_MODULE
Properties:
- name: String (import path that couldn't be resolved)
- referenced_from: String (file path of the referencing file)

Relationships:

1. (REPOSITORY)-[:CONTAINS]->(FILE)
Properties: None
Links the repository to all files in the codebase.

2. (FILE)-[:CONTAINS]->(CLASS|FUNCTION)
Properties: None
Represents the classes and functions directly contained in the file.

3. (CLASS)-[:HAS_METHOD]->(METHOD)
Properties: None
Links methods to their parent class.

4. (FILE)-[:EXPORTS]->(CLASS|FUNCTION)
Properties:
- export_type: String ('default', 'named', 'all')
Tracks exports of symbols from files.

5. (FILE)-[:IMPORTS_FROM]->(FILE)
Properties:
- symbols: List[String] (imported symbol names)
- original_path: String (original import path as written in code)
- resolved_path: String (resolved absolute path)
Represents import relationships between files.

6. (FILE)-[:IMPORTS_MISSING]->(MISSING_MODULE)
Properties:
- original_path: String (original import path as written in code)
- symbols: List[String] (imported symbol names)
Tracks imports that couldn't be resolved to actual files.
"""