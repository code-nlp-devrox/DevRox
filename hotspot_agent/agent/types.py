"""
Data types for Continuous Codebase Exploration.

Based on EXPLORATION_WORKFLOW_DESIGN.md
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Literal


@dataclass
class Component:
    """
    A logical architectural component discovered through exploration.
    Components grow as the agent explores more clusters.
    """
    id: str
    name: str
    description: str
    responsibility: str  # Single sentence

    # Files (can grow as more clusters are explored)
    files: list[str] = field(default_factory=list)
    key_files: list[str] = field(default_factory=list)  # Most important files

    # Source tracking
    source_clusters: list[str] = field(default_factory=list)  # Which clusters contributed files

    # Relationships (discovered during exploration)
    depends_on: list[str] = field(default_factory=list)  # Component IDs this depends on
    depended_by: list[str] = field(default_factory=list)  # Component IDs that depend on this

    # Understanding
    patterns: list[str] = field(default_factory=list)  # Design patterns used
    interfaces: list[str] = field(default_factory=list)  # Public APIs/entry points
    rules: list[str] = field(default_factory=list)  # Important rules for modifying this component

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "responsibility": self.responsibility,
            "files": self.files,
            "key_files": self.key_files,
            "source_clusters": self.source_clusters,
            "depends_on": self.depends_on,
            "depended_by": self.depended_by,
            "patterns": self.patterns,
            "interfaces": self.interfaces,
            "rules": self.rules,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Component":
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            responsibility=data.get("responsibility", ""),
            files=data.get("files", []),
            key_files=data.get("key_files", []),
            source_clusters=data.get("source_clusters", []),
            depends_on=data.get("depends_on", []),
            depended_by=data.get("depended_by", []),
            patterns=data.get("patterns", []),
            interfaces=data.get("interfaces", []),
            rules=data.get("rules", []),
        )


@dataclass
class Hotspot:
    """
    An area of confusion that would trip up an AI coding agent.

    Hotspots are identified during exploration and can be RESOLVED
    when further exploration provides clarification. Resolved hotspots
    are removed from the hotspot list and their learnings are added
    to agent memory.
    """
    id: str
    description: str  # What is confusing
    location: str  # File path or component
    why_confusing: str  # Why this would confuse an AI agent

    # Context
    related_files: list[str] = field(default_factory=list)
    related_components: list[str] = field(default_factory=list)

    # Resolution tracking
    status: Literal["active", "resolved"] = "active"
    resolution: Optional[str] = None  # How it was clarified (if resolved)
    resolved_by_cluster: Optional[str] = None  # Which cluster exploration resolved it

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "description": self.description,
            "location": self.location,
            "why_confusing": self.why_confusing,
            "related_files": self.related_files,
            "related_components": self.related_components,
            "status": self.status,
            "resolution": self.resolution,
            "resolved_by_cluster": self.resolved_by_cluster,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Hotspot":
        return cls(
            id=data.get("id", ""),
            description=data.get("description", ""),
            location=data.get("location", ""),
            why_confusing=data.get("why_confusing", ""),
            related_files=data.get("related_files", []),
            related_components=data.get("related_components", []),
            status=data.get("status", "active"),
            resolution=data.get("resolution"),
            resolved_by_cluster=data.get("resolved_by_cluster"),
        )


@dataclass
class ArchitectureUnderstanding:
    """
    The agent's evolving understanding of the codebase architecture.
    Built progressively as clusters are explored.
    """
    # Components discovered
    components: list[Component] = field(default_factory=list)

    # High-level insights
    architecture_pattern: Optional[str] = None  # e.g., "microservices", "monolith", "layered"
    main_entry_points: list[str] = field(default_factory=list)
    data_flow_description: str = ""

    # Hotspots
    active_hotspots: list[Hotspot] = field(default_factory=list)
    resolved_hotspots: list[Hotspot] = field(default_factory=list)  # Kept for learning

    # Exploration state
    explored_clusters: list[str] = field(default_factory=list)
    unexplored_clusters: list[str] = field(default_factory=list)

    # Key learnings (from resolved hotspots and exploration)
    learnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "components": [c.to_dict() for c in self.components],
            "architecture_pattern": self.architecture_pattern,
            "main_entry_points": self.main_entry_points,
            "data_flow_description": self.data_flow_description,
            "active_hotspots": [h.to_dict() for h in self.active_hotspots],
            "resolved_hotspots": [h.to_dict() for h in self.resolved_hotspots],
            "explored_clusters": self.explored_clusters,
            "unexplored_clusters": self.unexplored_clusters,
            "learnings": self.learnings,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ArchitectureUnderstanding":
        return cls(
            components=[Component.from_dict(c) for c in data.get("components", [])],
            architecture_pattern=data.get("architecture_pattern"),
            main_entry_points=data.get("main_entry_points", []),
            data_flow_description=data.get("data_flow_description", ""),
            active_hotspots=[Hotspot.from_dict(h) for h in data.get("active_hotspots", [])],
            resolved_hotspots=[Hotspot.from_dict(h) for h in data.get("resolved_hotspots", [])],
            explored_clusters=data.get("explored_clusters", []),
            unexplored_clusters=data.get("unexplored_clusters", []),
            learnings=data.get("learnings", []),
        )


@dataclass
class ExplorationStep:
    """Record of a single exploration action."""
    timestamp: datetime
    cluster_id: str
    files_read: list[str]

    # What was learned
    components_created: list[str] = field(default_factory=list)  # Component IDs
    components_updated: list[str] = field(default_factory=list)  # Component IDs (files added)
    hotspots_identified: list[str] = field(default_factory=list)  # Hotspot IDs
    hotspots_resolved: list[str] = field(default_factory=list)  # Hotspot IDs
    learnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "cluster_id": self.cluster_id,
            "files_read": self.files_read,
            "components_created": self.components_created,
            "components_updated": self.components_updated,
            "hotspots_identified": self.hotspots_identified,
            "hotspots_resolved": self.hotspots_resolved,
            "learnings": self.learnings,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExplorationStep":
        timestamp = data.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        elif timestamp is None:
            timestamp = datetime.utcnow()

        return cls(
            timestamp=timestamp,
            cluster_id=data.get("cluster_id", ""),
            files_read=data.get("files_read", []),
            components_created=data.get("components_created", []),
            components_updated=data.get("components_updated", []),
            hotspots_identified=data.get("hotspots_identified", []),
            hotspots_resolved=data.get("hotspots_resolved", []),
            learnings=data.get("learnings", []),
        )


@dataclass
class ClusterExplorationResult:
    """Result from exploring a single cluster."""
    cluster_id: str
    cluster_understanding: str

    # Component updates
    component_updates: list[dict] = field(default_factory=list)

    # Hotspots
    new_hotspots: list[dict] = field(default_factory=list)
    resolved_hotspots: list[dict] = field(default_factory=list)

    # Architecture insights
    architecture_insights: dict = field(default_factory=dict)


@dataclass
class ArchitectureDocument:
    """Final output of exploration."""

    # Overview
    codebase_name: str
    architecture_pattern: str
    overview: str

    # Components
    components: list[Component] = field(default_factory=list)
    component_relationships: list[dict] = field(default_factory=list)  # {from, to, relationship_type}

    # Hotspots for AI agents
    active_hotspots: list[Hotspot] = field(default_factory=list)  # Still confusing
    resolved_hotspots: list[Hotspot] = field(default_factory=list)  # With learnings

    # Key insights
    entry_points: list[str] = field(default_factory=list)
    data_flow: str = ""
    key_patterns: list[str] = field(default_factory=list)
    critical_rules: list[str] = field(default_factory=list)

    # Learnings (from resolved hotspots)
    learnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "codebase_name": self.codebase_name,
            "architecture_pattern": self.architecture_pattern,
            "overview": self.overview,
            "components": [c.to_dict() for c in self.components],
            "component_relationships": self.component_relationships,
            "active_hotspots": [h.to_dict() for h in self.active_hotspots],
            "resolved_hotspots": [h.to_dict() for h in self.resolved_hotspots],
            "entry_points": self.entry_points,
            "data_flow": self.data_flow,
            "key_patterns": self.key_patterns,
            "critical_rules": self.critical_rules,
            "learnings": self.learnings,
        }
