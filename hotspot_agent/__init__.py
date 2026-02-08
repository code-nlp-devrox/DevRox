"""
Hotspot Agent - GitHub Codebase Indexing and AI-Powered Exploration

A continuous exploration agent that builds deep understanding of codebases through
iterative cluster exploration, identifying architectural components and hotspots.

Quick Start - Indexing:
    from hotspot_agent import CodebaseIndexer

    indexer = CodebaseIndexer.from_env()
    result = indexer.index_repository(
        user_id="user-123",
        repo="owner/repo",
    )

Quick Start - Agent:
    from hotspot_agent import ExplorationAgent, run_exploration

    # Run exploration on an indexed project
    result = run_exploration(project_id="your-project-uuid")

    print(f"Found {result.components_found} components")
    print(f"Active hotspots: {result.active_hotspots}")

CLI Usage:
    # Index a repository
    python -m hotspot_agent.cli.index_cli owner/repo --user-id user123

    # Run the exploration agent
    python -m hotspot_agent.cli.agent_cli <project-id>

MCP Server:
    # Run the MCP server for AI tool integration (Cursor, etc.)
    python -m hotspot_agent.mcp_server --project-id <uuid>

Package Structure:
    hotspot_agent/
    ├── core/           # Shared components (config, storage, embeddings, types)
    ├── indexer/        # Indexing (github, chunking, search)
    ├── agent/          # AI agent (exploration, memory, prompts)
    ├── mcp_server/     # MCP server for AI tools
    └── cli/            # Command-line interfaces
"""

# Core - Config and shared utilities
from hotspot_agent.core import (
    HotspotConfig,
    SupabaseStorage,
    EmbeddingGenerator,
    embed_query,
    Chunk,
    SearchResult,
)

# Indexing
from hotspot_agent.indexer import (
    CodebaseIndexer,
    IndexingResult,
    index_repo,
    CodeChunker,
    GitHubFetcher,
    FileContent,
    SearchTools,
)

# Agent - New classes
from hotspot_agent.agent import (
    # Main agent
    ExplorationAgent,
    ExplorationResult,
    ClusterExplorationState,
    run_exploration,
    # Memory
    MemoryManager,
    ExplorationMemory,
    # Exploration utilities
    ClusteringManager,
    FileTreeGenerator,
    ClusterContextBuilder,
    # Types
    Component,
    Hotspot,
    ArchitectureUnderstanding,
    ArchitectureDocument,
    # Tools
    AgentTools,
    # Prompts
    format_file_structure_prompt,
    format_synthesis_prompt,
)

# Agent - Backward compatibility aliases
from hotspot_agent.agent import (
    HotspotAgent,
    AgentResult,
    create_agent,
    run_agent,
    run_agent_sync,
    AgentMemory,
    AgentState,
    Action,
    ToolResult,
    get_goal_template,
)

# MCP Server (lazy import to avoid requiring mcp package for basic usage)
def get_mcp_server():
    """Get the MCP server module (lazy import)."""
    from hotspot_agent.mcp_server import HotspotMCPServer, create_server, run_server
    return HotspotMCPServer, create_server, run_server

__all__ = [
    # Core / Config
    "HotspotConfig",
    "SupabaseStorage",
    "EmbeddingGenerator",
    "embed_query",
    "Chunk",
    "SearchResult",
    # Indexing
    "CodebaseIndexer",
    "IndexingResult",
    "index_repo",
    "CodeChunker",
    "GitHubFetcher",
    "FileContent",
    "SearchTools",
    # Agent - New API
    "ExplorationAgent",
    "ExplorationResult",
    "ClusterExplorationState",
    "run_exploration",
    "MemoryManager",
    "ExplorationMemory",
    "ClusteringManager",
    "FileTreeGenerator",
    "ClusterContextBuilder",
    "Component",
    "Hotspot",
    "ArchitectureUnderstanding",
    "ArchitectureDocument",
    "AgentTools",
    "format_file_structure_prompt",
    "format_synthesis_prompt",
    # Agent - Backward compatibility
    "HotspotAgent",
    "AgentResult",
    "create_agent",
    "run_agent",
    "run_agent_sync",
    "AgentMemory",
    "AgentState",
    "Action",
    "ToolResult",
    "get_goal_template",
    # MCP Server
    "get_mcp_server",
]

__version__ = "0.2.0"
