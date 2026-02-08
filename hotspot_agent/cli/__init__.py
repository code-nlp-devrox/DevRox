"""
Hotspot Agent CLI

Command-line interfaces for:
- Indexing repositories
- Running the exploration agent
- Managing rules and questions
"""

from hotspot_agent.cli.index_cli import main as index_main
from hotspot_agent.cli.agent_cli import main as agent_main

__all__ = [
    "index_main",
    "agent_main",
]
