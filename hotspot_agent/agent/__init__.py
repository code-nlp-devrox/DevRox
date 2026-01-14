"""
Hotspot Agent - Continuous Codebase Exploration Agent

An LLM agent that explores codebases through iterative cluster exploration:
- Understands file structure first
- Uses hierarchical clustering to guide exploration
- Iterative wide (128k) / narrow (32k) reads within each cluster
- Builds component-based understanding
- Identifies and resolves hotspots (areas confusing for AI agents)
"""

# Main agent
from hotspot_agent.agent.agent import (
    ExplorationAgent,
    ExplorationResult,
    ClusterExplorationState,
    run_exploration,
)

# Memory
from hotspot_agent.agent.memory import (
    MemoryManager,
    ExplorationMemory,
    generate_id,
    ToolResult,  # For backward compatibility with tools.py
)

# Exploration utilities
from hotspot_agent.agent.exploration import (
    ClusteringManager,
    FileTreeGenerator,
    ClusterContextBuilder,
)

# Types
from hotspot_agent.agent.types import (
    Component,
    Hotspot,
    ArchitectureUnderstanding,
    ExplorationStep,
    ClusterExplorationResult,
    ArchitectureDocument,
)

# Prompts
from hotspot_agent.agent.prompts import (
    format_file_structure_prompt,
    format_select_initial_files_prompt,
    format_wide_read_prompt,
    format_reflection_prompt,
    format_narrow_read_prompt,
    format_synthesis_prompt,
    parse_json_response,
)

# Console (unchanged)
from hotspot_agent.agent.console import AgentConsole

# Rules (unchanged)
from hotspot_agent.agent.rules import (
    RuleValidator,
    RuleCandidate,
    RuleCategory,
    Evidence,
)

# Tools (unchanged)
from hotspot_agent.agent.tools import AgentTools

# Backward compatibility aliases
HotspotAgent = ExplorationAgent
AgentResult = ExplorationResult

# Backward compatibility - stub functions
def create_agent(*args, **kwargs):
    """Deprecated: Use ExplorationAgent directly."""
    raise NotImplementedError(
        "create_agent is deprecated. Use ExplorationAgent(project_id) instead."
    )

def run_agent(*args, **kwargs):
    """Deprecated: Use run_exploration instead."""
    raise NotImplementedError(
        "run_agent is deprecated. Use run_exploration(project_id) instead."
    )

def run_agent_sync(*args, **kwargs):
    """Deprecated: Use run_exploration instead."""
    raise NotImplementedError(
        "run_agent_sync is deprecated. Use run_exploration(project_id) instead."
    )

# Backward compatibility - stub classes
class AgentMemory:
    """Deprecated: Use MemoryManager instead."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "AgentMemory is deprecated. Use MemoryManager instead."
        )

class AgentState:
    """Deprecated: Use ExplorationMemory instead."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "AgentState is deprecated. Use ExplorationMemory instead."
        )

class Action:
    """Deprecated: No direct replacement."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Action is deprecated.")

# ToolResult is now imported from memory.py (kept for tools.py compatibility)

# Backward compatibility - stub exploration classes
class ExplorationManager:
    """Deprecated: Use ClusteringManager instead."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "ExplorationManager is deprecated. Use ClusteringManager instead."
        )

class ExplorationPhase:
    """Deprecated: No direct replacement."""
    pass

class ExplorationState:
    """Deprecated: Use ClusterExplorationState instead."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "ExplorationState is deprecated. Use ClusterExplorationState instead."
        )

# Backward compatibility - prompts
def get_goal_template(*args, **kwargs):
    """Deprecated: Use specific format_* functions instead."""
    raise NotImplementedError(
        "get_goal_template is deprecated. Use format_*_prompt functions instead."
    )

def format_planning_prompt(*args, **kwargs):
    """Deprecated: Use format_*_prompt functions instead."""
    raise NotImplementedError("format_planning_prompt is deprecated.")

def format_learning_prompt(*args, **kwargs):
    """Deprecated: Use format_synthesis_prompt instead."""
    raise NotImplementedError(
        "format_learning_prompt is deprecated. Use format_synthesis_prompt instead."
    )

PLANNING_SYSTEM_PROMPT = ""
LEARNING_SYSTEM_PROMPT = ""

__all__ = [
    # Main agent
    "ExplorationAgent",
    "ExplorationResult",
    "ClusterExplorationState",
    "run_exploration",
    # Memory
    "MemoryManager",
    "ExplorationMemory",
    "generate_id",
    # Exploration utilities
    "ClusteringManager",
    "FileTreeGenerator",
    "ClusterContextBuilder",
    # Types
    "Component",
    "Hotspot",
    "ArchitectureUnderstanding",
    "ExplorationStep",
    "ClusterExplorationResult",
    "ArchitectureDocument",
    # Prompts
    "format_file_structure_prompt",
    "format_select_initial_files_prompt",
    "format_wide_read_prompt",
    "format_reflection_prompt",
    "format_narrow_read_prompt",
    "format_synthesis_prompt",
    "parse_json_response",
    # Console
    "AgentConsole",
    # Rules
    "RuleValidator",
    "RuleCandidate",
    "RuleCategory",
    "Evidence",
    # Tools
    "AgentTools",
    # Backward compatibility
    "HotspotAgent",
    "AgentResult",
    "create_agent",
    "run_agent",
    "run_agent_sync",
    "AgentMemory",
    "AgentState",
    "Action",
    "ToolResult",
    "ExplorationManager",
    "ExplorationPhase",
    "ExplorationState",
    "get_goal_template",
    "format_planning_prompt",
    "format_learning_prompt",
    "PLANNING_SYSTEM_PROMPT",
    "LEARNING_SYSTEM_PROMPT",
]
