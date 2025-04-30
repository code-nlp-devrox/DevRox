import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import logging
from neo4j import GraphDatabase
from functools import lru_cache

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
CODEBASE_PATH = os.getenv("CODEBASE_PATH", "./codebase")
CODE_SNIPPET_STORAGE_PATH = os.getenv("CODE_SNIPPET_STORAGE_PATH", "./snippet_storage")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2")
TOKENIZERS_PARALLELISM=True
retrieval_error_str = "Having trouble retrieving relevant context from Knowledge Graph for this question. Please ask a different question to broaden your understanding of the file."

# Setup logger
logger = logging.getLogger(__name__)

# Default LLM provider to use - can be set as environment variable
DEFAULT_LLM_PROVIDER = os.getenv("DEFAULT_LLM_PROVIDER", "anthropic").lower()

# Default LLM configuration for Anthropic Claude
DEFAULT_CLAUDE_MODEL = "claude-3-5-sonnet-20240620"
CLAUDE_SMALL_MODEL = "claude-3-7-sonnet-20250219"
CLAUDE_LARGE_MODEL = "claude-3-7-sonnet-20250219"
DEFAULT_CLAUDE_TEMPERATURE = 0
DEFAULT_CLAUDE_MAX_TOKENS = 8000

# Default LLM configuration for OpenAI
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
OPENAI_SMALL_MODEL = "gpt-4.1-mini"
OPENAI_LARGE_MODEL = "gpt-4.1"
DEFAULT_OPENAI_TEMPERATURE = 0
DEFAULT_OPENAI_MAX_TOKENS = None
DEFAULT_OPENAI_TIMEOUT = None
DEFAULT_OPENAI_MAX_RETRIES = 2

# Default LLM configuration for Google Gemini
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash-001"
GEMINI_SMALL_MODEL = "gemini-2.5-pro-preview-03-25"
GEMINI_LARGE_MODEL = "gemini-2.5-flash-preview-04-17"
DEFAULT_GEMINI_TEMPERATURE = 0
DEFAULT_GEMINI_MAX_TOKENS = None
DEFAULT_GEMINI_TIMEOUT = None
DEFAULT_GEMINI_MAX_RETRIES = 2

# Cache for schema info to avoid repeated detection
_SCHEMA_INFO_CACHE = None

@lru_cache(maxsize=1)
def get_schema_info():
    """
    Detect and return the appropriate schema based on the codebase language.
    This is a centralized function to avoid duplication across components.
    
    The function will:
    1. First check the repository language property in the REPOSITORY node
    2. Fall back to checking for language-specific relationships (IMPORTS_FROM vs DEPENDS_ON)
    3. Cache the result to avoid repeated detection
    
    Returns:
        str: The schema information string (either SCHEMA_INFO or JS_TS_SCHEMA_INFO)
    """
    global _SCHEMA_INFO_CACHE
    if _SCHEMA_INFO_CACHE is not None:
        return _SCHEMA_INFO_CACHE
        
    try:
        with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
            with driver.session() as session:
                # First: check repository language property
                lang_query = """
                MATCH (repo:REPOSITORY)
                RETURN repo.language as language
                LIMIT 1
                """
                lang_result = session.run(lang_query)
                record = lang_result.single() if lang_result.peek() else None
                
                if record and record["language"]:
                    language = record["language"].lower()
                    
                    # Map language to schema
                    js_languages = ["javascript", "typescript", "jsx", "tsx"]
                    if language in js_languages:
                        logger.info(f"Using JavaScript/TypeScript schema (Repository language: {language})")
                        _SCHEMA_INFO_CACHE = JS_TS_SCHEMA_INFO
                        return _SCHEMA_INFO_CACHE
                    elif language == "python":
                        logger.info(f"Using Python schema (Repository language: {language})")
                        _SCHEMA_INFO_CACHE = SCHEMA_INFO
                        return _SCHEMA_INFO_CACHE
                
                # Fallback: Check relationships
                js_query = """
                MATCH ()-[r:IMPORTS_FROM]->()
                RETURN count(r) as count
                LIMIT 1
                """
                js_result = session.run(js_query)
                js_count = js_result.single()["count"] if js_result.peek() else 0
                
                py_query = """
                MATCH ()-[r:DEPENDS_ON]->()
                RETURN count(r) as count
                LIMIT 1
                """
                py_result = session.run(py_query)
                py_count = py_result.single()["count"] if py_result.peek() else 0
                
                # Determine schema type
                if js_count > 0 and py_count == 0:
                    logger.info("Using JavaScript/TypeScript schema (based on relationships)")
                    _SCHEMA_INFO_CACHE = JS_TS_SCHEMA_INFO
                else:
                    logger.info("Using Python schema (based on relationships)")
                    _SCHEMA_INFO_CACHE = SCHEMA_INFO
                    
                return _SCHEMA_INFO_CACHE
                
    except Exception as e:
        logger.warning(f"Error detecting schema type: {str(e)}. Defaulting to Python schema.")
        _SCHEMA_INFO_CACHE = SCHEMA_INFO
        return _SCHEMA_INFO_CACHE

@lru_cache(maxsize=1)
def get_language_type():
    """
    Get the detected language type of the codebase.
    Returns 'python' or 'javascript' based on repository analysis.
    This is a lightweight version of get_schema_info() when only
    the language type is needed.
    
    Returns:
        str: 'python' or 'javascript'
    """
    # Reuse the detection logic but just return the language type
    schema_info = get_schema_info()
    
    if schema_info == JS_TS_SCHEMA_INFO:
        return 'javascript'
    else:
        return 'python'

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

def get_llm(model_name=None, temperature=None, max_tokens=None, provider=None, use_large_model=False, **kwargs):
    """
    Unified LLM factory function that creates and returns an LLM instance based on the specified
    provider or the default provider from environment variables.
    
    Args:
        model_name (str): The name of the model to use
        temperature (float): The temperature parameter for generation (0-1)
        max_tokens (int): The maximum number of tokens to generate
        provider (str): 'anthropic', 'openai', or 'google' to specify which provider to use
        use_large_model (bool): Whether to use the large model variant
        **kwargs: Additional keyword arguments to pass to the specific provider's function
        
    Returns:
        An LLM instance (either ChatAnthropic, ChatOpenAI, or ChatGoogleGenerativeAI)
    """
    # Determine which provider to use
    provider = provider or DEFAULT_LLM_PROVIDER
    
    if provider == "anthropic":
        return get_claude_llm(
            model_name=model_name,
            temperature=temperature if temperature is not None else DEFAULT_CLAUDE_TEMPERATURE,
            max_tokens=max_tokens or DEFAULT_CLAUDE_MAX_TOKENS,
            use_large_model=use_large_model,
            **kwargs
        )
    elif provider == "openai":
        return get_openai_llm(
            model_name=model_name,
            temperature=temperature if temperature is not None else DEFAULT_OPENAI_TEMPERATURE,
            max_tokens=max_tokens,  # allow None as valid value
            use_large_model=use_large_model,
            **kwargs
        )
    elif provider == "google":
        return get_gemini_llm(
            model_name=model_name,
            temperature=temperature if temperature is not None else DEFAULT_GEMINI_TEMPERATURE,
            max_tokens=max_tokens,  # allow None as valid value
            use_large_model=use_large_model,
            **kwargs
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}. Use 'anthropic', 'openai', or 'google'.")

def get_claude_llm(model_name=None, temperature=DEFAULT_CLAUDE_TEMPERATURE, max_tokens=DEFAULT_CLAUDE_MAX_TOKENS, use_large_model=False):
    """
    Creates and returns a configured ChatAnthropic instance with the specified parameters.
    
    Args:
        model_name (str): The name of the Claude model to use
        temperature (float): The temperature parameter for generation (0-1)
        max_tokens (int): The maximum number of tokens to generate
        use_large_model (bool): Whether to use the large model variant
        
    Returns:
        ChatAnthropic: A configured ChatAnthropic instance
    """
    # If model_name is explicitly provided, use it
    # Otherwise, select based on use_large_model parameter
    if model_name is None:
        model_name = CLAUDE_LARGE_MODEL if use_large_model else CLAUDE_SMALL_MODEL
    
    return ChatAnthropic(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )

def get_openai_llm(
    model_name=None, 
    temperature=DEFAULT_OPENAI_TEMPERATURE, 
    max_tokens=DEFAULT_OPENAI_MAX_TOKENS,
    timeout=DEFAULT_OPENAI_TIMEOUT,
    max_retries=DEFAULT_OPENAI_MAX_RETRIES,
    api_key=None,
    base_url=None,
    organization=None,
    use_large_model=False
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
        use_large_model (bool): Whether to use the large model variant
        
    Returns:
        ChatOpenAI: A configured ChatOpenAI instance
    """
    # If model_name is explicitly provided, use it
    # Otherwise, select based on use_large_model parameter
    if model_name is None:
        model_name = OPENAI_LARGE_MODEL if use_large_model else OPENAI_SMALL_MODEL
    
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

def get_gemini_llm(
    model_name=None, 
    temperature=DEFAULT_GEMINI_TEMPERATURE, 
    max_tokens=DEFAULT_GEMINI_MAX_TOKENS,
    timeout=DEFAULT_GEMINI_TIMEOUT,
    max_retries=DEFAULT_GEMINI_MAX_RETRIES,
    api_key=None,
    use_large_model=False
):
    """
    Creates and returns a configured ChatGoogleGenerativeAI instance with the specified parameters.
    
    Args:
        model_name (str): The name of the Gemini model to use
        temperature (float): The temperature parameter for generation (0-1)
        max_tokens (int): The maximum number of tokens to generate
        timeout (int): Timeout in seconds for the API call
        max_retries (int): Maximum number of retries for failed API calls
        api_key (str): Google API key (defaults to environment variable if None)
        use_large_model (bool): Whether to use the large model variant
        
    Returns:
        ChatGoogleGenerativeAI: A configured ChatGoogleGenerativeAI instance
    """
    # If model_name is explicitly provided, use it
    # Otherwise, select based on use_large_model parameter
    if model_name is None:
        model_name = GEMINI_LARGE_MODEL if use_large_model else GEMINI_SMALL_MODEL
    
    kwargs = {
        "model": model_name,
        "temperature": temperature,
        "max_output_tokens": max_tokens,  # Different parameter name for Gemini
        "max_retries": max_retries
    }
    
    # Add timeout if specified
    if timeout is not None:
        kwargs["request_timeout"] = timeout
    
    # Add API key if provided
    if api_key:
        kwargs["google_api_key"] = api_key
    
    return ChatGoogleGenerativeAI(**kwargs)

def get_provider_llm(use_large_model=False, temperature=0, max_tokens=8000):
    """
    Get the appropriate LLM based on the PROVIDER environment variable.
    A centralized function that can be used throughout the codebase.
    
    Note on usage pattern:
    For applications that make frequent LLM calls, it's recommended to initialize
    both small and large models at startup and use them appropriately:
    
    ```python
    # Initialize both models
    small_llm = get_provider_llm(use_large_model=False)
    large_llm = get_provider_llm(use_large_model=True)
    
    # Use small LLM for simple tasks
    simple_response = small_llm.invoke(simple_prompt)
    
    # Use large LLM for complex reasoning
    complex_response = large_llm.invoke(complex_prompt)
    ```
    
    Args:
        use_large_model (bool): Whether to use the large model variant. 
                               Use small models for routine tasks and large models
                               when complex reasoning is required, such as for final 
                               documentation output or complex chatbot responses.
        temperature (float): Temperature for generation (0-1)
        max_tokens (int): Maximum tokens to generate
        
    Returns:
        A configured LLM instance (ChatAnthropic, ChatOpenAI, or ChatGoogleGenerativeAI)
    """
    provider = os.getenv("PROVIDER", DEFAULT_LLM_PROVIDER).lower()
    
    return get_llm(
        provider=provider,
        temperature=temperature,
        max_tokens=max_tokens,
        use_large_model=use_large_model
    )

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

6. TOPIC
Properties:
- id: UUID (unique)
- name: String (topic name)
- summary: String (topic summary)
- is_subtopic: Boolean (whether this is a subtopic)
- parent_topic: String (parent topic name, if this is a subtopic)
- documentation_path: String (path to the documentation file in S3)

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

6. (TOPIC)-[:INCLUDES]->(MODULE)
Properties: None
Links a topic to modules/files that are part of this topic.

7. (TOPIC)-[:HAS_SUBTOPIC]->(TOPIC)
Properties: None
Links a parent topic to its subtopics.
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

2. MODULE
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

6. TOPIC
Properties:
- id: UUID (unique)
- name: String (topic name)
- summary: String (topic summary)
- is_subtopic: Boolean (whether this is a subtopic)
- parent_topic: String (parent topic name, if this is a subtopic)
- documentation_path: String (path to the documentation file in S3)

Relationships:

1. (REPOSITORY)-[:CONTAINS]->(MODULE)
Properties: None
Links the repository to all files in the codebase.

2. (MODULE)-[:CONTAINS]->(CLASS|FUNCTION)
Properties: None
Represents the classes and functions directly contained in the file.

3. (CLASS)-[:HAS_METHOD]->(METHOD)
Properties: None
Links methods to their parent class.

4. (MODULE)-[:EXPORTS]->(CLASS|FUNCTION)
Properties:
- export_type: String ('default', 'named', 'all')
Tracks exports of symbols from files.

5. (MODULE)-[:IMPORTS_FROM]->(MODULE)
Properties:
- symbols: List[String] (imported symbol names)
- original_path: String (original import path as written in code)
- resolved_path: String (resolved absolute path)
Represents import relationships between files.

6. (TOPIC)-[:INCLUDES]->(MODULE)
Properties: None
Links a topic to modules/files that are part of this topic.

7. (TOPIC)-[:HAS_SUBTOPIC]->(TOPIC)
Properties: None
Links a parent topic to its subtopics.
"""