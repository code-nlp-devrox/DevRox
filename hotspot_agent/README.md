# Hotspot Agent

A long-running LLM agent that indexes GitHub codebases, explores them systematically, and discovers coding patterns and rules for AI tools.

## Package Structure

```
hotspot_agent/
├── __init__.py           # Main package exports
├── core/                 # Shared components
│   ├── config.py         # Configuration management
│   ├── storage.py        # Supabase database client
│   ├── embeddings.py     # OpenAI embedding generation
│   └── types.py          # Shared data types (Chunk, SearchResult)
├── indexer/              # Codebase indexing
│   ├── github_fetcher.py # GitHub API client
│   ├── chunker.py        # Semantic code chunking
│   ├── indexer.py        # Main indexing workflow
│   └── search.py         # Search tools (semantic, keyword, grep)
├── agent/                # AI exploration agent
│   ├── memory.py         # Persistent agent memory
│   ├── tools.py          # Agent tools for exploration
│   ├── prompts.py        # LLM prompts and goal templates
│   └── agent.py          # Main agent loop (OBSERVE→THINK→ACT→LEARN)
├── mcp_server/           # MCP server for AI tool integration
│   ├── server.py         # MCP server implementation
│   └── __main__.py       # CLI entry point
└── cli/                  # Command-line interfaces
    ├── index_cli.py      # Repository indexing CLI
    └── agent_cli.py      # Agent execution CLI
```

## Core Components (`core/`)

### `config.py` - Configuration Management
- **`HotspotConfig`**: Dataclass holding all configuration (Supabase, GitHub, OpenAI, chunking settings)
- **`LANGUAGE_EXTENSIONS`**: Mapping of programming languages to file extensions
- **`SKIP_PATTERNS`**: Files/directories to skip during indexing (node_modules, .git, etc.)
- **`BINARY_EXTENSIONS`**: Binary file types to skip

### `storage.py` - Supabase Database Client
- **`SupabaseStorage`**: Handles all database operations
  - Projects: create, get, update status, delete
  - Code chunks: store with embeddings, retrieve by file
  - Rules: save discovered patterns, update status
  - Questions: save for human review, record answers
  - Agent memory: persist/load agent state

### `embeddings.py` - Embedding Generation
- **`EmbeddingGenerator`**: Generates embeddings using OpenAI's text-embedding-3-small
  - `embed_text()` / `embed_texts()`: Embed raw text
  - `embed_chunk()` / `embed_chunks()`: Embed code chunks with context
  - Async variants available for all methods
- **`embed_query()`**: Convenience function for embedding search queries

### `types.py` - Shared Data Types
- **`Chunk`**: Represents a code chunk (file_path, content, line_start, line_end, chunk_type, language)
- **`SearchResult`**: Represents a search result with score

## Indexer Components (`indexer/`)

### `github_fetcher.py` - GitHub Repository Fetching
- **`GitHubFetcher`**: Fetches repository contents via GitHub API
  - `fetch_files()`: Iterator yielding all code files
  - `fetch_file()`: Fetch a single file
  - Automatic filtering of binary files and skip patterns
- **`FileContent`**: Dataclass for fetched files (path, content, language, size)
- **`fetch_repo_async()`**: Async version for concurrent fetching

### `chunker.py` - Semantic Code Chunking
- **`CodeChunker`**: Chunks code with semantic awareness
  - Files ≤500 lines: stored whole
  - Larger files: chunked at semantic boundaries (class/function definitions)
  - 100-line overlap between chunks for context preservation
  - Language-specific patterns for Python, TypeScript, JavaScript, Go, Ruby, Java, Rust, C++, C#
- **`chunk_files()`**: Convenience function to chunk multiple files

### `indexer.py` - Main Indexing Workflow
- **`CodebaseIndexer`**: Orchestrates the complete indexing workflow
  1. Fetch repository files from GitHub
  2. Chunk files semantically
  3. Generate embeddings
  4. Store in Supabase
- **`IndexingResult`**: Result dataclass with status, file/chunk counts, duration
- **`index_repo()`**: Convenience function to index a repository

### `search.py` - Search Tools
- **`SearchTools`**: Provides multiple search methods
  - `semantic_search()`: Vector similarity search by meaning
  - `keyword_search()`: BM25 full-text search
  - `grep()`: Regex pattern matching
  - `read_file()`: Reconstruct file from chunks
  - `list_files()`: List indexed files
  - `get_file_tree()`: Get directory structure
  - `get_file_stats()`: Get codebase statistics

## Agent Components (`agent/`)

### `memory.py` - Agent Memory
- **`AgentMemory`**: Persistent working memory with Supabase
  - Tracks: goal, iteration, files explored, understanding, exploration queue
  - `save()` / `load()`: Persist/restore state for resumption
  - `add_action()`: Record actions and results
  - `update_understanding()`: Deep merge new insights
- **`AgentState`**: Current state for decision making
- **`Action`**: Represents an agent action (name, params, iteration)
- **`ToolResult`**: Result of tool execution (success, data, error)

### `tools.py` - Agent Tools
- **`AgentTools`**: All tools available to the agent
  - Search: `semantic_search`, `keyword_search`, `grep`
  - Read: `read_file`, `list_files`, `get_file_tree`
  - Save: `save_rule`, `save_question`
  - Control: `finish`
- **`schemas`**: Tool schemas for LLM function calling

### `prompts.py` - LLM Prompts
- **`PLANNING_SYSTEM_PROMPT`**: System prompt for action planning
- **`LEARNING_SYSTEM_PROMPT`**: System prompt for insight extraction
- **Goal templates**: `DOCUMENTATION_GOAL`, `RULE_DISCOVERY_GOAL`, `ARCHITECTURE_GOAL`, `SECURITY_REVIEW_GOAL`
- **`get_goal_template()`**: Get predefined goal by type

### `agent.py` - Main Agent
- **`HotspotAgent`**: Long-running LLM agent implementing OBSERVE→THINK→ACT→LEARN loop
  - `run()` / `run_sync()`: Execute exploration with timeout and iteration limits
  - Automatic state persistence for resumption
  - Uses Claude (Anthropic) for reasoning
- **`AgentResult`**: Result dataclass with status, rules found, files explored, duration
- **`create_agent()`**: Factory function
- **`run_agent()` / `run_agent_sync()`**: Convenience functions

## MCP Server (`mcp_server/`)

Model Context Protocol server for AI tool integration (Cursor, etc.).

### `server.py` - MCP Server Implementation
- **`HotspotMCPServer`**: MCP server with tools:
  - `get_rules`: Get discovered rules for the project
  - `get_context`: Get relevant context for a file
  - `get_questions`: Get pending questions
  - `answer_question`: Answer a question
  - `update_rule_status`: Approve/reject rules
  - `search_code`: Search the indexed codebase

## CLI (`cli/`)

### `index_cli.py` - Indexing CLI
```bash
python -m hotspot_agent.cli.index_cli owner/repo --user-id user123 [--branch main] [--reindex]
```

### `agent_cli.py` - Agent CLI
```bash
python -m hotspot_agent.cli.agent_cli <project-id> --goal-type rules [--max-iterations 50]
```

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Environment Variables
```bash
SUPABASE_URL=your-supabase-url
SUPABASE_SERVICE_KEY=your-service-key
OPENAI_API_KEY=your-openai-key
GITHUB_TOKEN=your-github-token  # Optional, can pass to functions
ANTHROPIC_API_KEY=your-anthropic-key  # For agent
```

### Index a Repository
```python
from hotspot_agent import CodebaseIndexer

indexer = CodebaseIndexer.from_env()
result = indexer.index_repository(
    user_id="user-123",
    repo="owner/repo",
    branch="main",
)
print(f"Indexed {result.total_files} files into {result.total_chunks} chunks")
print(f"Project ID: {result.project_id}")
```

### Run the Agent
```python
from hotspot_agent import run_agent_sync, get_goal_template

result = run_agent_sync(
    project_id="your-project-uuid",
    goal=get_goal_template("rules"),  # or custom goal string
    max_iterations=50,
    timeout_minutes=60,
)

print(f"Found {result.rules_found} rules")
print(f"Explored {result.files_explored} files")
print(f"Raised {result.questions_raised} questions")
```

### Search the Indexed Codebase
```python
from hotspot_agent import SearchTools

search = SearchTools(project_id="your-project-uuid")

# Semantic search (by meaning)
results = search.semantic_search("error handling patterns")

# Keyword search (exact terms)
results = search.keyword_search("async function")

# Regex search
results = search.grep(r"class \w+Controller")

# Read a file
content = search.read_file("src/main.py")
```

### Run MCP Server
```bash
python -m hotspot_agent.mcp_server --project-id your-project-uuid
```

## Data Flow

```
GitHub Repo → GitHubFetcher → CodeChunker → EmbeddingGenerator → SupabaseStorage
                                                                        ↓
                                                                  SearchTools
                                                                        ↓
                                                                  HotspotAgent
                                                                        ↓
                                                              Rules & Questions
                                                                        ↓
                                                                  MCP Server → AI Tools (Cursor)
```

## Key Design Decisions

1. **Semantic Chunking**: Code is chunked at logical boundaries (classes, functions) rather than arbitrary line counts, preserving context for better retrieval.

2. **Hybrid Search**: Combines vector similarity (semantic), BM25 (keyword), and regex (grep) for comprehensive code search.

3. **Persistent Memory**: Agent state is saved to Supabase, allowing long-running explorations to be paused and resumed.

4. **OBSERVE→THINK→ACT→LEARN Loop**: The agent uses a structured loop with separate planning and learning phases, enabling systematic exploration and incremental understanding.

5. **MCP Integration**: Rules and context are exposed via MCP protocol for seamless integration with AI coding tools like Cursor.
