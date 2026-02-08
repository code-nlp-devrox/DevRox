# Hotspot Agent MCP Server

Model Context Protocol (MCP) server that exposes discovered rules and codebase understanding to AI coding tools like Cursor.

## Overview

This MCP server provides tools for AI coding assistants to:
- **Get Rules**: Access coding patterns, conventions, and constraints discovered by the Hotspot Agent
- **Get Context**: Retrieve the codebase understanding built during exploration
- **Get Questions**: View questions that need human review
- **Search Code**: Search the indexed codebase

## Installation

```bash
# Install dependencies
pip install mcp supabase openai python-dotenv

# Or install the full hotspot_agent package
pip install -e .
```

## Configuration

### Environment Variables

Create a `.env` file or set these environment variables:

```env
SUPABASE_URL=https://xxxxx.supabase.co
SUPABASE_SERVICE_KEY=eyJ...
OPENAI_API_KEY=sk-...
HOTSPOT_PROJECT_ID=your-project-uuid  # Optional default
```

### Cursor Integration

Add this to your Cursor settings (`.cursor/mcp.json` or global settings):

```json
{
  "mcpServers": {
    "hotspot-rules": {
      "command": "python",
      "args": ["-m", "hotspot_agent.mcp_server", "--project-id", "YOUR_PROJECT_ID"],
      "env": {
        "SUPABASE_URL": "https://xxxxx.supabase.co",
        "SUPABASE_SERVICE_KEY": "your-service-key",
        "OPENAI_API_KEY": "your-openai-key"
      }
    }
  }
}
```

## Running the Server

```bash
# Run with default settings
python -m hotspot_agent.mcp_server

# Run with a specific project
python -m hotspot_agent.mcp_server --project-id abc-123

# Run with verbose logging
python -m hotspot_agent.mcp_server -v
```

## Available Tools

### get_rules

Get coding rules discovered by the Hotspot Agent.

**Parameters:**
- `project_id` (optional): Project UUID
- `file_path` (optional): Filter rules by file scope
- `status` (optional): Filter by status (confirmed, draft, all)
- `category` (optional): Filter by category (architecture, security, style, etc.)

**Example Response:**
```json
{
  "project_id": "abc-123",
  "count": 5,
  "rules": [
    {
      "id": "rule-uuid",
      "title": "Use async/await for API calls",
      "rule": "All API calls should use async/await pattern...",
      "confidence": 0.85,
      "scope": "src/api/**",
      "category": "style",
      "status": "confirmed",
      "evidence_count": 3
    }
  ]
}
```

### get_context

Get the codebase understanding built by the Hotspot Agent.

**Parameters:**
- `project_id` (optional): Project UUID

**Example Response:**
```json
{
  "project_id": "abc-123",
  "understanding": {
    "architecture": "Microservices with event-driven communication",
    "key_components": ["API Gateway", "User Service", "Auth Service"],
    "patterns": ["Repository pattern", "Factory pattern"]
  },
  "metadata": {
    "iterations": 50,
    "files_explored": 127,
    "last_updated": "2024-01-15T10:30:00Z"
  }
}
```

### get_questions

Get questions that need human review.

**Parameters:**
- `project_id` (optional): Project UUID
- `status` (optional): Filter by status (pending, answered, all)
- `priority` (optional): Filter by priority (high, medium, low, all)

### answer_question

Answer a pending question.

**Parameters:**
- `question_id` (required): Question UUID
- `answer` (required): The answer text
- `answered_by` (optional): Who is answering

### update_rule_status

Update the status of a discovered rule.

**Parameters:**
- `rule_id` (required): Rule UUID
- `status` (required): New status (confirmed, rejected, draft)

### search_code

Search the indexed codebase.

**Parameters:**
- `project_id` (optional): Project UUID
- `query` (required): Search query
- `search_type` (optional): semantic, keyword, or grep
- `limit` (optional): Maximum results (default: 10)

## Usage Example

When using Cursor with the Hotspot MCP server configured:

```
User: What coding rules should I follow for the API module?