"""
Hotspot Agent MCP Server Implementation.

Provides tools for AI coding assistants to access:
- Discovered coding rules
- Codebase understanding/context
- Pending questions for review
"""

import fnmatch
import json
import logging
from typing import Any, Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from supabase import create_client, Client

from hotspot_agent.config import HotspotConfig

logger = logging.getLogger(__name__)


class HotspotMCPServer:
    """
    MCP Server for Hotspot Agent.

    Exposes discovered rules and codebase context to AI coding tools.
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        config: Optional[HotspotConfig] = None,
    ):
        """
        Initialize the MCP server.

        Args:
            project_id: Default project ID (can be overridden per-call)
            config: Hotspot configuration
        """
        self.default_project_id = project_id
        self.config = config or HotspotConfig.from_env()
        self._client: Optional[Client] = None

        # Create MCP server
        self.server = Server("hotspot-rules")

        # Register tools
        self._register_tools()

    @property
    def client(self) -> Client:
        """Lazy initialization of Supabase client."""
        if self._client is None:
            self._client = create_client(
                self.config.supabase_url,
                self.config.supabase_service_key,
            )
        return self._client

    def _register_tools(self) -> None:
        """Register all MCP tools."""

        @self.server.list_tools()
        async def list_tools() -> list[Tool]:
            """List available tools."""
            return [
                Tool(
                    name="get_rules",
                    description=(
                        "Get coding rules discovered by the Hotspot Agent. "
                        "These rules describe patterns, conventions, and constraints "
                        "that should be followed when working with this codebase. "
                        "Optionally filter by file path to get rules relevant to specific files."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "project_id": {
                                "type": "string",
                                "description": "Project UUID (uses default if not specified)",
                            },
                            "file_path": {
                                "type": "string",
                                "description": "Optional file path to filter rules by scope",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["confirmed", "draft", "all"],
                                "default": "confirmed",
                                "description": "Rule status filter (default: confirmed)",
                            },
                            "category": {
                                "type": "string",
                                "description": "Optional category filter (architecture, security, style, etc.)",
                            },
                        },
                    },
                ),
                Tool(
                    name="get_context",
                    description=(
                        "Get the codebase understanding built by the Hotspot Agent. "
                        "This includes architecture insights, key components, "
                        "patterns discovered, and other contextual information "
                        "that helps understand the codebase."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "project_id": {
                                "type": "string",
                                "description": "Project UUID (uses default if not specified)",
                            },
                        },
                    },
                ),
                Tool(
                    name="get_questions",
                    description=(
                        "Get questions raised by the Hotspot Agent that need human review. "
                        "These are ambiguous areas or decisions that require human input."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "project_id": {
                                "type": "string",
                                "description": "Project UUID (uses default if not specified)",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "answered", "all"],
                                "default": "pending",
                                "description": "Question status filter (default: pending)",
                            },
                            "priority": {
                                "type": "string",
                                "enum": ["high", "medium", "low", "all"],
                                "default": "all",
                                "description": "Priority filter",
                            },
                        },
                    },
                ),
                Tool(
                    name="answer_question",
                    description=(
                        "Answer a pending question from the Hotspot Agent. "
                        "This helps refine the agent's understanding of the codebase."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "question_id": {
                                "type": "string",
                                "description": "Question UUID to answer",
                            },
                            "answer": {
                                "type": "string",
                                "description": "The answer to the question",
                            },
                            "answered_by": {
                                "type": "string",
                                "default": "mcp-user",
                                "description": "Who is answering the question",
                            },
                        },
                        "required": ["question_id", "answer"],
                    },
                ),
                Tool(
                    name="update_rule_status",
                    description=(
                        "Update the status of a discovered rule. "
                        "Use this to confirm or reject rules after review."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "rule_id": {
                                "type": "string",
                                "description": "Rule UUID to update",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["confirmed", "rejected", "draft"],
                                "description": "New status for the rule",
                            },
                        },
                        "required": ["rule_id", "status"],
                    },
                ),
                Tool(
                    name="search_code",
                    description=(
                        "Search the indexed codebase. Supports semantic search "
                        "(by meaning), keyword search (exact terms), and grep (regex)."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "project_id": {
                                "type": "string",
                                "description": "Project UUID (uses default if not specified)",
                            },
                            "query": {
                                "type": "string",
                                "description": "Search query",
                            },
                            "search_type": {
                                "type": "string",
                                "enum": ["semantic", "keyword", "grep"],
                                "default": "semantic",
                                "description": "Type of search to perform",
                            },
                            "limit": {
                                "type": "integer",
                                "default": 10,
                                "description": "Maximum results to return",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ]

        @self.server.call_tool()
        async def call_tool(name: str, arguments: dict) -> list[TextContent]:
            """Handle tool calls."""
            try:
                if name == "get_rules":
                    result = await self._get_rules(
                        project_id=arguments.get("project_id"),
                        file_path=arguments.get("file_path"),
                        status=arguments.get("status", "confirmed"),
                        category=arguments.get("category"),
                    )
                elif name == "get_context":
                    result = await self._get_context(
                        project_id=arguments.get("project_id"),
                    )
                elif name == "get_questions":
                    result = await self._get_questions(
                        project_id=arguments.get("project_id"),
                        status=arguments.get("status", "pending"),
                        priority=arguments.get("priority", "all"),
                    )
                elif name == "answer_question":
                    result = await self._answer_question(
                        question_id=arguments["question_id"],
                        answer=arguments["answer"],
                        answered_by=arguments.get("answered_by", "mcp-user"),
                    )
                elif name == "update_rule_status":
                    result = await self._update_rule_status(
                        rule_id=arguments["rule_id"],
                        status=arguments["status"],
                    )
                elif name == "search_code":
                    result = await self._search_code(
                        project_id=arguments.get("project_id"),
                        query=arguments["query"],
                        search_type=arguments.get("search_type", "semantic"),
                        limit=arguments.get("limit", 10),
                    )
                else:
                    result = {"error": f"Unknown tool: {name}"}

                return [TextContent(
                    type="text",
                    text=json.dumps(result, indent=2),
                )]

            except Exception as e:
                logger.error(f"Tool {name} failed: {e}")
                return [TextContent(
                    type="text",
                    text=json.dumps({"error": str(e)}),
                )]

    def _get_project_id(self, project_id: Optional[str]) -> str:
        """Get project ID, using default if not specified."""
        pid = project_id or self.default_project_id
        if not pid:
            raise ValueError(
                "project_id required (none provided and no default set)"
            )
        return pid

    def _matches_scope(self, scope: str, file_path: str) -> bool:
        """
        Check if a file path matches a scope pattern.

        Args:
            scope: Scope pattern (e.g., 'global', 'src/**', '*.py')
            file_path: File path to check

        Returns:
            True if the file matches the scope
        """
        if scope == "global" or not scope:
            return True

        # Handle glob patterns
        return fnmatch.fnmatch(file_path, scope)

    async def _get_rules(
        self,
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
        status: str = "confirmed",
        category: Optional[str] = None,
    ) -> dict:
        """
        Get coding rules for the project.

        Args:
            project_id: Project UUID
            file_path: Optional file path to filter by scope
            status: Status filter (confirmed, draft, all)
            category: Optional category filter

        Returns:
            Dict with rules list
        """
        pid = self._get_project_id(project_id)

        query = self.client.table("rules").select("*").eq("project_id", pid)

        if status != "all":
            query = query.eq("status", status)

        if category:
            query = query.eq("category", category)

        result = query.order("confidence", desc=True).execute()
        rules = result.data

        # Filter by file path scope if specified
        if file_path:
            rules = [
                r for r in rules
                if self._matches_scope(r.get("scope", "global"), file_path)
            ]

        # Format for output
        formatted_rules = [
            {
                "id": r["id"],
                "title": r["title"],
                "rule": r["rule_text"],
                "confidence": r["confidence"],
                "scope": r.get("scope", "global"),
                "category": r.get("category"),
                "status": r["status"],
                "evidence_count": len(r.get("evidence", [])),
            }
            for r in rules
        ]

        return {
            "project_id": pid,
            "count": len(formatted_rules),
            "rules": formatted_rules,
        }

    async def _get_context(
        self,
        project_id: Optional[str] = None,
    ) -> dict:
        """
        Get codebase understanding/context.

        Args:
            project_id: Project UUID

        Returns:
            Dict with understanding and metadata
        """
        pid = self._get_project_id(project_id)

        result = self.client.table("agent_memory").select(
            "understanding", "iteration", "files_explored", "updated_at"
        ).eq("project_id", pid).single().execute()

        if not result.data:
            return {
                "project_id": pid,
                "understanding": {},
                "message": "No context available. Run the agent first.",
            }

        return {
            "project_id": pid,
            "understanding": result.data.get("understanding", {}),
            "metadata": {
                "iterations": result.data.get("iteration", 0),
                "files_explored": len(result.data.get("files_explored", [])),
                "last_updated": result.data.get("updated_at"),
            },
        }

    async def _get_questions(
        self,
        project_id: Optional[str] = None,
        status: str = "pending",
        priority: str = "all",
    ) -> dict:
        """
        Get questions for human review.

        Args:
            project_id: Project UUID
            status: Status filter
            priority: Priority filter

        Returns:
            Dict with questions list
        """
        pid = self._get_project_id(project_id)

        query = self.client.table("questions").select("*").eq("project_id", pid)

        if status != "all":
            query = query.eq("status", status)

        if priority != "all":
            query = query.eq("priority", priority)

        result = query.order("created_at", desc=True).execute()

        formatted_questions = [
            {
                "id": q["id"],
                "question": q["question"],
                "context": q.get("context"),
                "priority": q.get("priority", "medium"),
                "status": q["status"],
                "answer": q.get("answer"),
                "created_at": q.get("created_at"),
            }
            for q in result.data
        ]

        return {
            "project_id": pid,
            "count": len(formatted_questions),
            "questions": formatted_questions,
        }

    async def _answer_question(
        self,
        question_id: str,
        answer: str,
        answered_by: str = "mcp-user",
    ) -> dict:
        """
        Answer a pending question.

        Args:
            question_id: Question UUID
            answer: The answer
            answered_by: Who answered

        Returns:
            Updated question record
        """
        from datetime import datetime

        result = self.client.table("questions").update({
            "answer": answer,
            "answered_by": answered_by,
            "status": "answered",
            "answered_at": datetime.utcnow().isoformat(),
        }).eq("id", question_id).execute()

        if not result.data:
            return {"error": f"Question not found: {question_id}"}

        return {
            "success": True,
            "question_id": question_id,
            "message": "Question answered successfully",
        }

    async def _update_rule_status(
        self,
        rule_id: str,
        status: str,
    ) -> dict:
        """
        Update a rule's status.

        Args:
            rule_id: Rule UUID
            status: New status

        Returns:
            Updated rule record
        """
        from datetime import datetime

        result = self.client.table("rules").update({
            "status": status,
            "updated_at": datetime.utcnow().isoformat(),
        }).eq("id", rule_id).execute()

        if not result.data:
            return {"error": f"Rule not found: {rule_id}"}

        return {
            "success": True,
            "rule_id": rule_id,
            "new_status": status,
            "message": f"Rule status updated to '{status}'",
        }

    async def _search_code(
        self,
        project_id: Optional[str] = None,
        query: str = "",
        search_type: str = "semantic",
        limit: int = 10,
    ) -> dict:
        """
        Search the indexed codebase.

        Args:
            project_id: Project UUID
            query: Search query
            search_type: Type of search (semantic, keyword, grep)
            limit: Max results

        Returns:
            Search results
        """
        pid = self._get_project_id(project_id)

        if search_type == "semantic":
            from hotspot_agent.embeddings import embed_query
            embedding = embed_query(query, self.config)
            result = self.client.rpc("search_semantic", {
                "p_project_id": pid,
                "query_embedding": embedding,
                "match_count": limit,
            }).execute()
        elif search_type == "keyword":
            result = self.client.rpc("search_keyword", {
                "p_project_id": pid,
                "query": query,
                "match_count": limit,
            }).execute()
        elif search_type == "grep":
            result = self.client.rpc("search_grep", {
                "p_project_id": pid,
                "pattern": query,
                "file_pattern": "%",
                "match_count": limit,
                "p_offset": 0,
            }).execute()
        else:
            return {"error": f"Unknown search type: {search_type}"}

        formatted_results = [
            {
                "file_path": r["file_path"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "content": r["content"][:500] + "..." if len(r["content"]) > 500 else r["content"],
                "score": r.get("similarity") or r.get("rank"),
            }
            for r in result.data
        ]

        return {
            "project_id": pid,
            "query": query,
            "search_type": search_type,
            "count": len(formatted_results),
            "results": formatted_results,
        }

    async def run(self) -> None:
        """Run the MCP server using stdio transport."""
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                self.server.create_initialization_options(),
            )


def create_server(
    project_id: Optional[str] = None,
    config: Optional[HotspotConfig] = None,
) -> HotspotMCPServer:
    """
    Create a Hotspot MCP Server instance.

    Args:
        project_id: Default project ID
        config: Hotspot configuration

    Returns:
        Configured HotspotMCPServer
    """
    return HotspotMCPServer(project_id, config)


async def run_server(
    project_id: Optional[str] = None,
    config: Optional[HotspotConfig] = None,
) -> None:
    """
    Run the Hotspot MCP Server.

    Args:
        project_id: Default project ID
        config: Hotspot configuration
    """
    server = create_server(project_id, config)
    await server.run()
