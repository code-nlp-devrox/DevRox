"""
Hotspot Agent MCP Server

Model Context Protocol server that exposes discovered rules
and codebase understanding to AI coding tools like Cursor.

Usage:
    # Run the server
    python -m hotspot_agent.mcp_server

    # Or use the CLI
    hotspot-mcp-server --project-id <uuid>
"""

from hotspot_agent.mcp_server.server import (
    HotspotMCPServer,
    create_server,
    run_server,
)

__all__ = [
    "HotspotMCPServer",
    "create_server",
    "run_server",
]
