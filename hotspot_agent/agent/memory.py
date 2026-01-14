"""
Exploration Memory for Continuous Codebase Exploration.

Based on EXPLORATION_WORKFLOW_DESIGN.md

Manages persistent memory in Supabase that accumulates across
the entire exploration session.
"""

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from supabase import create_client, Client

from hotspot_agent.core.config import HotspotConfig
from hotspot_agent.agent.types import (
    Component,
    Hotspot,
    ArchitectureUnderstanding,
    ExplorationStep,
)

logger = logging.getLogger(__name__)


# Backward compatibility - ToolResult is used by tools.py
@dataclass
class ToolResult:
    """Result of a tool execution (used by AgentTools)."""
    success: bool
    data: Optional[dict] = None
    error: Optional[str] = None


def generate_id() -> str:
    """Generate a unique ID."""
    return str(uuid.uuid4())[:8]


@dataclass
class ExplorationMemory:
    """
    Persistent memory stored in Supabase.
    Accumulates across the entire exploration session.
    """
    codebase_id: str
    last_updated: Optional[datetime] = None

    # Initial context
    file_structure: str = ""  # Directory tree
    file_count: int = 0
    file_types: dict[str, int] = field(default_factory=dict)  # .py: 45, .ts: 30, etc.

    # Clustering
    clusters: dict[str, list[str]] = field(default_factory=dict)  # cluster_id -> file paths
    cluster_hierarchy: dict[str, list[str]] = field(default_factory=dict)  # parent -> children clusters

    # Progressive understanding
    architecture: ArchitectureUnderstanding = field(default_factory=ArchitectureUnderstanding)

    # Exploration history
    exploration_log: list[ExplorationStep] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "codebase_id": self.codebase_id,
            "last_updated": self.last_updated.isoformat() if self.last_updated else None,
            "file_structure": self.file_structure,
            "file_count": self.file_count,
            "file_types": self.file_types,
            "clusters": self.clusters,
            "cluster_hierarchy": self.cluster_hierarchy,
            "architecture": self.architecture.to_dict(),
            "exploration_log": [step.to_dict() for step in self.exploration_log],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExplorationMemory":
        last_updated = data.get("last_updated")
        if isinstance(last_updated, str):
            last_updated = datetime.fromisoformat(last_updated.replace("Z", "+00:00"))

        return cls(
            codebase_id=data.get("codebase_id", ""),
            last_updated=last_updated,
            file_structure=data.get("file_structure", ""),
            file_count=data.get("file_count", 0),
            file_types=data.get("file_types", {}),
            clusters=data.get("clusters", {}),
            cluster_hierarchy=data.get("cluster_hierarchy", {}),
            architecture=ArchitectureUnderstanding.from_dict(data.get("architecture", {})),
            exploration_log=[
                ExplorationStep.from_dict(step) for step in data.get("exploration_log", [])
            ],
        )


class MemoryManager:
    """
    Manages exploration memory with Supabase persistence.
    """

    def __init__(
        self,
        codebase_id: str,
        config: Optional[HotspotConfig] = None,
    ):
        self.codebase_id = codebase_id
        self.config = config or HotspotConfig.from_env()
        self._client: Optional[Client] = None
        self.memory: Optional[ExplorationMemory] = None

    @property
    def client(self) -> Client:
        """Lazy initialization of Supabase client."""
        if self._client is None:
            self._client = create_client(
                self.config.supabase_url,
                self.config.supabase_service_key,
            )
        return self._client

    def load_or_create(self) -> ExplorationMemory:
        """Load existing memory or create new one."""
        loaded = self.load()
        if loaded:
            self.memory = loaded
        else:
            self.memory = ExplorationMemory(codebase_id=self.codebase_id)
        return self.memory

    def load(self) -> Optional[ExplorationMemory]:
        """Load exploration memory from Supabase."""
        try:
            result = self.client.table("exploration_memory").select("*").eq(
                "codebase_id", self.codebase_id
            ).execute()

            if result.data:
                data = result.data[0]
                memory = ExplorationMemory.from_dict(data)
                logger.info(
                    f"Memory loaded: {len(memory.architecture.components)} components, "
                    f"{len(memory.architecture.explored_clusters)} clusters explored"
                )
                return memory

        except Exception as e:
            logger.debug(f"No existing memory or error loading: {e}")

        return None

    def save(self) -> None:
        """Save exploration memory to Supabase."""
        if self.memory is None:
            return

        self.memory.last_updated = datetime.utcnow()
        data = self.memory.to_dict()

        try:
            self.client.table("exploration_memory").upsert(
                data, on_conflict="codebase_id"
            ).execute()
            logger.debug(
                f"Memory saved: {len(self.memory.architecture.components)} components, "
                f"{len(self.memory.architecture.explored_clusters)} clusters explored"
            )
        except Exception as e:
            logger.error(f"Failed to save memory: {e}")

    def reset(self) -> ExplorationMemory:
        """Reset memory to initial state."""
        self.memory = ExplorationMemory(codebase_id=self.codebase_id)
        return self.memory

    # =========================================================================
    # FILE STRUCTURE
    # =========================================================================

    def set_file_structure(self, tree: str, file_count: int, file_types: dict[str, int]) -> None:
        """Set the codebase file structure."""
        if self.memory is None:
            return
        self.memory.file_structure = tree
        self.memory.file_count = file_count
        self.memory.file_types = file_types

    def set_initial_understanding(
        self,
        pattern: Optional[str],
        entry_points: list[str],
        directory_insights: dict[str, str],
    ) -> None:
        """Set initial architecture understanding from file structure analysis."""
        if self.memory is None:
            return
        self.memory.architecture.architecture_pattern = pattern
        self.memory.architecture.main_entry_points = entry_points

    # =========================================================================
    # CLUSTERING
    # =========================================================================

    def set_clusters(
        self,
        clusters: dict[str, list[str]],
        hierarchy: dict[str, list[str]] = None,
    ) -> None:
        """Set the hierarchical clusters."""
        if self.memory is None:
            return
        self.memory.clusters = clusters
        self.memory.cluster_hierarchy = hierarchy or {}
        self.memory.architecture.unexplored_clusters = list(clusters.keys())
        self.memory.architecture.explored_clusters = []

    def get_next_cluster(self) -> Optional[str]:
        """Get the next cluster to explore."""
        if self.memory is None:
            return None
        unexplored = self.memory.architecture.unexplored_clusters
        if unexplored:
            return unexplored[0]
        return None

    def mark_cluster_explored(self, cluster_id: str) -> None:
        """Mark a cluster as explored."""
        if self.memory is None:
            return
        if cluster_id in self.memory.architecture.unexplored_clusters:
            self.memory.architecture.unexplored_clusters.remove(cluster_id)
        if cluster_id not in self.memory.architecture.explored_clusters:
            self.memory.architecture.explored_clusters.append(cluster_id)

    def get_cluster_files(self, cluster_id: str) -> list[str]:
        """Get files in a cluster."""
        if self.memory is None:
            return []
        return self.memory.clusters.get(cluster_id, [])

    def set_cluster_exploration_order(self, ordered_clusters: list[str]) -> None:
        """Set the prioritized order for cluster exploration."""
        if self.memory is None:
            return
        # Filter to only include clusters that exist and aren't explored
        valid_clusters = [
            c for c in ordered_clusters
            if c in self.memory.clusters
            and c not in self.memory.architecture.explored_clusters
        ]
        self.memory.architecture.unexplored_clusters = valid_clusters
        logger.info(f"Set exploration order: {valid_clusters}")

    def mark_cluster_skipped(self, cluster_id: str) -> None:
        """Mark a cluster as skipped (won't be explored)."""
        if self.memory is None:
            return
        # Remove from unexplored
        if cluster_id in self.memory.architecture.unexplored_clusters:
            self.memory.architecture.unexplored_clusters.remove(cluster_id)
        # Don't add to explored - skipped clusters are just removed

    # =========================================================================
    # COMPONENT MANAGEMENT
    # =========================================================================

    def create_component(
        self,
        name: str,
        description: str,
        responsibility: str,
        files: list[str],
        key_files: list[str],
        source_cluster: str,
        patterns: list[str] = None,
        interfaces: list[str] = None,
        rules: list[str] = None,
    ) -> str:
        """Create a new component. Returns component ID."""
        if self.memory is None:
            return ""

        component_id = generate_id()
        component = Component(
            id=component_id,
            name=name,
            description=description,
            responsibility=responsibility,
            files=files,
            key_files=key_files,
            source_clusters=[source_cluster],
            patterns=patterns or [],
            interfaces=interfaces or [],
            rules=rules or [],
        )
        self.memory.architecture.components.append(component)
        logger.info(f"Component created: {name} ({component_id})")
        return component_id

    def add_files_to_component(
        self,
        component_id: str,
        files: list[str],
        key_files: list[str] = None,
        source_cluster: str = None,
        description_update: str = None,
    ) -> None:
        """Add files from a new cluster to an existing component."""
        if self.memory is None:
            return

        component = self.get_component_by_id(component_id)
        if component is None:
            logger.warning(f"Component not found: {component_id}")
            return

        # Add new files
        for file_path in files:
            if file_path not in component.files:
                component.files.append(file_path)

        # Update key files if any
        if key_files:
            for key_file in key_files:
                if key_file not in component.key_files:
                    component.key_files.append(key_file)

        # Track which cluster contributed
        if source_cluster and source_cluster not in component.source_clusters:
            component.source_clusters.append(source_cluster)

        # Update description if it's become clearer
        if description_update:
            component.description = description_update

        logger.debug(f"Files added to component {component.name}: {len(files)} files")

    def get_component_by_id(self, component_id: str) -> Optional[Component]:
        """Get a component by ID."""
        if self.memory is None:
            return None
        for comp in self.memory.architecture.components:
            if comp.id == component_id:
                return comp
        return None

    def get_component_by_name(self, name: str) -> Optional[Component]:
        """Get a component by name."""
        if self.memory is None:
            return None
        name_lower = name.lower()
        for comp in self.memory.architecture.components:
            if comp.name.lower() == name_lower:
                return comp
        return None

    def get_all_components(self) -> list[Component]:
        """Get all components."""
        if self.memory is None:
            return []
        return self.memory.architecture.components

    def add_component_dependency(self, from_id: str, to_id: str) -> None:
        """Add a dependency relationship between components."""
        if self.memory is None:
            return

        from_comp = self.get_component_by_id(from_id)
        to_comp = self.get_component_by_id(to_id)

        if from_comp and to_comp:
            if to_id not in from_comp.depends_on:
                from_comp.depends_on.append(to_id)
            if from_id not in to_comp.depended_by:
                to_comp.depended_by.append(from_id)

    # =========================================================================
    # HOTSPOT MANAGEMENT
    # =========================================================================

    def add_hotspot(
        self,
        description: str,
        location: str,
        why_confusing: str,
        related_files: list[str] = None,
        related_components: list[str] = None,
    ) -> str:
        """Add a new hotspot. Returns hotspot ID."""
        if self.memory is None:
            return ""

        # Check for duplicates
        for existing in self.memory.architecture.active_hotspots:
            if existing.description.lower() == description.lower():
                return existing.id

        hotspot_id = generate_id()
        hotspot = Hotspot(
            id=hotspot_id,
            description=description,
            location=location,
            why_confusing=why_confusing,
            related_files=related_files or [],
            related_components=related_components or [],
            status="active",
        )
        self.memory.architecture.active_hotspots.append(hotspot)
        logger.info(f"Hotspot added: {description[:50]}...")
        return hotspot_id

    def resolve_hotspot(
        self,
        hotspot_id: str,
        resolution: str,
        resolved_by_cluster: str,
    ) -> None:
        """Resolve a hotspot when exploration provides clarification."""
        if self.memory is None:
            return

        # Find the hotspot
        hotspot = None
        for h in self.memory.architecture.active_hotspots:
            if h.id == hotspot_id:
                hotspot = h
                break

        if hotspot is None:
            logger.warning(f"Hotspot not found: {hotspot_id}")
            return

        # Update hotspot
        hotspot.status = "resolved"
        hotspot.resolution = resolution
        hotspot.resolved_by_cluster = resolved_by_cluster

        # Move to resolved list
        self.memory.architecture.active_hotspots.remove(hotspot)
        self.memory.architecture.resolved_hotspots.append(hotspot)

        # Add learning to memory
        learning = f"RESOLVED: {hotspot.description} - {resolution}"
        self.memory.architecture.learnings.append(learning)
        logger.info(f"Hotspot resolved: {hotspot.description[:50]}...")

    def get_active_hotspots(self) -> list[Hotspot]:
        """Get all active hotspots."""
        if self.memory is None:
            return []
        return self.memory.architecture.active_hotspots

    def get_hotspot_by_id(self, hotspot_id: str) -> Optional[Hotspot]:
        """Get a hotspot by ID (searches both active and resolved)."""
        if self.memory is None:
            return None
        for h in self.memory.architecture.active_hotspots:
            if h.id == hotspot_id:
                return h
        for h in self.memory.architecture.resolved_hotspots:
            if h.id == hotspot_id:
                return h
        return None

    # =========================================================================
    # EXPLORATION LOG
    # =========================================================================

    def record_exploration_step(
        self,
        cluster_id: str,
        files_read: list[str],
        components_created: list[str] = None,
        components_updated: list[str] = None,
        hotspots_identified: list[str] = None,
        hotspots_resolved: list[str] = None,
        learnings: list[str] = None,
    ) -> None:
        """Record an exploration step."""
        if self.memory is None:
            return

        step = ExplorationStep(
            timestamp=datetime.utcnow(),
            cluster_id=cluster_id,
            files_read=files_read,
            components_created=components_created or [],
            components_updated=components_updated or [],
            hotspots_identified=hotspots_identified or [],
            hotspots_resolved=hotspots_resolved or [],
            learnings=learnings or [],
        )
        self.memory.exploration_log.append(step)

    def add_learning(self, learning: str) -> None:
        """Add a learning to the architecture understanding."""
        if self.memory is None:
            return
        if learning not in self.memory.architecture.learnings:
            self.memory.architecture.learnings.append(learning)

    # =========================================================================
    # SUMMARY METHODS
    # =========================================================================

    def get_architecture_summary(self) -> str:
        """Get a summary of current architecture understanding."""
        if self.memory is None:
            return "(no memory)"

        arch = self.memory.architecture
        comp_count = len(arch.components)
        active_hotspots = len(arch.active_hotspots)
        resolved_hotspots = len(arch.resolved_hotspots)
        explored = len(arch.explored_clusters)
        unexplored = len(arch.unexplored_clusters)

        summary = f"""Architecture Pattern: {arch.architecture_pattern or 'Unknown'}
Components: {comp_count}
Active Hotspots: {active_hotspots}
Resolved Hotspots: {resolved_hotspots}
Clusters Explored: {explored}/{explored + unexplored}
"""

        if arch.components:
            summary += "\nComponents:\n"
            for comp in arch.components:
                file_count = len(comp.files)
                summary += f"  - {comp.name}: {comp.responsibility} ({file_count} files)\n"

        if arch.learnings:
            summary += f"\nLearnings ({len(arch.learnings)}):\n"
            for learning in arch.learnings[-5:]:
                summary += f"  - {learning[:100]}\n"

        return summary

    def get_components_for_prompt(self) -> list[dict]:
        """Get components formatted for LLM prompt."""
        if self.memory is None:
            return []

        return [
            {
                "id": comp.id,
                "name": comp.name,
                "description": comp.description,
                "responsibility": comp.responsibility,
                "files": comp.files,
            }
            for comp in self.memory.architecture.components
        ]

    def get_active_hotspots_for_prompt(self) -> list[dict]:
        """Get active hotspots formatted for LLM prompt."""
        if self.memory is None:
            return []

        return [
            {
                "id": h.id,
                "description": h.description,
                "why_confusing": h.why_confusing,
                "related_files": h.related_files,
            }
            for h in self.memory.architecture.active_hotspots
        ]

    def is_exploration_complete(self) -> bool:
        """Check if all clusters have been explored."""
        if self.memory is None:
            return True
        return len(self.memory.architecture.unexplored_clusters) == 0

    def get_exploration_progress(self) -> dict:
        """Get exploration progress stats."""
        if self.memory is None:
            return {}

        arch = self.memory.architecture
        total_clusters = len(arch.explored_clusters) + len(arch.unexplored_clusters)

        return {
            "clusters_explored": len(arch.explored_clusters),
            "clusters_remaining": len(arch.unexplored_clusters),
            "total_clusters": total_clusters,
            "components_discovered": len(arch.components),
            "active_hotspots": len(arch.active_hotspots),
            "resolved_hotspots": len(arch.resolved_hotspots),
            "learnings": len(arch.learnings),
        }
