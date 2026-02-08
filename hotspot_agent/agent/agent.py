"""
Continuous Codebase Exploration Agent.

Based on EXPLORATION_WORKFLOW_DESIGN.md

The agent explores a codebase progressively:
1. Understand file structure
2. Generate hierarchical clusters
3. Explore each cluster with iterative wide/narrow reads
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Callable

import anthropic

from hotspot_agent.core.config import HotspotConfig
from hotspot_agent.agent.memory import MemoryManager
from hotspot_agent.agent.exploration import (
    ClusteringManager,
    FileTreeGenerator,
    ClusterContextBuilder,
)
from hotspot_agent.agent.prompts import (
    format_file_structure_prompt,
    format_prioritize_clusters_prompt,
    format_select_initial_files_prompt,
    format_wide_read_prompt,
    format_reflection_prompt,
    format_narrow_read_prompt,
    format_synthesis_prompt,
    parse_json_response,
)
from hotspot_agent.agent.types import ArchitectureDocument

logger = logging.getLogger(__name__)


@dataclass
class ExplorationResult:
    """Result of an exploration run."""
    project_id: str
    status: str  # 'complete' | 'timeout' | 'error'
    clusters_explored: int
    total_clusters: int
    components_found: int
    active_hotspots: int
    resolved_hotspots: int
    learnings: int
    duration_seconds: float
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "project_id": self.project_id,
            "status": self.status,
            "clusters_explored": self.clusters_explored,
            "total_clusters": self.total_clusters,
            "components_found": self.components_found,
            "active_hotspots": self.active_hotspots,
            "resolved_hotspots": self.resolved_hotspots,
            "learnings": self.learnings,
            "duration_seconds": self.duration_seconds,
            "error_message": self.error_message,
        }


@dataclass
class ClusterExplorationState:
    """State accumulated during iterative cluster exploration."""
    cluster_id: str
    files_read: list[str] = field(default_factory=list)
    learnings: str = ""
    key_insights: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    hotspots_found: list[dict] = field(default_factory=list)
    hotspots_resolved: list[dict] = field(default_factory=list)
    patterns_observed: list[str] = field(default_factory=list)
    related_components: list[str] = field(default_factory=list)


class ExplorationAgent:
    """
    The exploration agent that continuously explores a codebase,
    building understanding cluster by cluster with iterative reads.
    """

    # Maximum iterations for narrow reads to prevent infinite loops
    MAX_NARROW_READ_ITERATIONS = 5

    def __init__(
        self,
        project_id: str,
        codebase_id: Optional[str] = None,
        config: Optional[HotspotConfig] = None,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ):
        """
        Initialize the exploration agent.

        Args:
            project_id: Project UUID in Supabase
            codebase_id: ID for memory persistence (defaults to project_id)
            config: Hotspot configuration
            progress_callback: Optional callback for progress updates
        """
        self.project_id = project_id
        self.codebase_id = codebase_id or project_id
        self.config = config or HotspotConfig.from_env()
        self.progress_callback = progress_callback

        # Initialize managers
        self.memory = MemoryManager(self.codebase_id, self.config)
        self.clustering = ClusteringManager(self.project_id, self.config)
        self.tree_generator = FileTreeGenerator(self.project_id, self.config)
        self.context_builder = ClusterContextBuilder(self.project_id, self.config)

        # Cache all files list
        self._all_files: Optional[list[str]] = None

        # Initialize LLM client
        self._llm_client: Optional[anthropic.Anthropic] = None

    @property
    def llm(self) -> anthropic.Anthropic:
        """Lazy initialization of Anthropic client."""
        if self._llm_client is None:
            self._llm_client = anthropic.Anthropic(
                api_key=self.config.anthropic_api_key,
            )
        return self._llm_client

    @property
    def all_files(self) -> list[str]:
        """Get all files in the codebase (cached)."""
        if self._all_files is None:
            self._all_files = self.tree_generator.get_all_files()
        return self._all_files

    def _report_progress(self, status: str, details: dict = None) -> None:
        """Report progress to callback if set."""
        if self.progress_callback:
            self.progress_callback({
                "status": status,
                "progress": self.memory.get_exploration_progress(),
                **(details or {}),
            })

    def _call_llm(self, prompt: str, max_tokens: int = 4000) -> str:
        """Call LLM and return response text."""
        response = self.llm.messages.create(
            model=self.config.llm_model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def explore(
        self,
        reset: bool = False,
        timeout_minutes: int = 60,
        max_clusters: Optional[int] = None,
    ) -> tuple[ArchitectureDocument, ExplorationResult]:
        """
        Main exploration loop.

        1. Understand file structure (if not done)
        2. Get hierarchical clusters (if not done)
        3. Explore each cluster with iterative reads

        Args:
            reset: If True, start fresh exploration
            timeout_minutes: Maximum runtime in minutes
            max_clusters: Maximum clusters to explore (None = all)

        Returns:
            Tuple of (ArchitectureDocument, ExplorationResult)
        """
        start_time = time.time()
        timeout_seconds = timeout_minutes * 60
        clusters_explored_this_run = 0

        logger.info(f"Starting exploration for project {self.project_id}")
        if max_clusters:
            logger.info(f"Max clusters for this run: {max_clusters}")

        # Load or create memory
        if reset:
            self.memory.reset()
        else:
            self.memory.load_or_create()

        self._report_progress("started")

        try:
            # Step 1: Understand file structure
            if not self.memory.memory.file_structure:
                self._understand_file_structure()
                self.memory.save()

            # Step 2: Generate clusters
            if not self.memory.memory.clusters:
                self._generate_clusters()
                self.memory.save()

            # Step 3: Explore clusters one by one
            while not self.memory.is_exploration_complete():
                # Check max_clusters limit
                if max_clusters and clusters_explored_this_run >= max_clusters:
                    logger.info(f"Reached max_clusters limit ({max_clusters})")
                    self.memory.save()
                    return self._generate_output(start_time, "partial")

                # Check timeout
                elapsed = time.time() - start_time
                if elapsed > timeout_seconds:
                    logger.info("Timeout reached")
                    self.memory.save()
                    return self._generate_output(start_time, "timeout")

                cluster_id = self.memory.get_next_cluster()
                if cluster_id:
                    self._explore_cluster_iterative(cluster_id)
                    self.memory.save()
                    clusters_explored_this_run += 1

            self._report_progress("completed")
            return self._generate_output(start_time, "complete")

        except Exception as e:
            logger.error(f"Exploration error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.memory.save()
            return self._generate_output(start_time, "error", str(e))

    def _understand_file_structure(self) -> None:
        """
        Step 1: Understand the overall file structure.
        This gives the agent a map before diving in.
        """
        logger.info("Step 1: Understanding file structure")
        self._report_progress("understanding_file_structure")

        # Generate directory tree
        file_tree = self.tree_generator.generate_tree_string(max_depth=5)
        file_types = self.tree_generator.count_file_types()
        file_count = sum(file_types.values())

        self.memory.set_file_structure(file_tree, file_count, file_types)

        # Ask LLM for initial impressions
        prompt = format_file_structure_prompt(file_tree, file_types)
        content = self._call_llm(prompt, max_tokens=2000)

        try:
            result = parse_json_response(content)

            self.memory.set_initial_understanding(
                pattern=result.get("pattern"),
                entry_points=result.get("entry_points", []),
                directory_insights=result.get("directory_insights", {}),
            )

            # Add observations as learnings
            for obs in result.get("observations", []):
                self.memory.add_learning(f"Initial observation: {obs}")

            logger.info(
                f"File structure understood: {file_count} files, "
                f"pattern: {result.get('pattern')}"
            )

        except ValueError as e:
            logger.warning(f"Failed to parse file structure response: {e}")

    def _generate_clusters(self) -> None:
        """
        Step 2: Generate hierarchical clusters from file embeddings.
        """
        logger.info("Step 2: Generating clusters")
        self._report_progress("generating_clusters")

        clusters, hierarchy = self.clustering.generate_clusters()

        self.memory.set_clusters(clusters, hierarchy)

        logger.info(
            f"Generated {len(clusters)} clusters, "
            f"{len(self.memory.memory.architecture.unexplored_clusters)} to explore"
        )

        # Prioritize clusters using LLM
        self._prioritize_clusters()

    def _prioritize_clusters(self) -> None:
        """
        Step 2b: Use LLM to prioritize clusters and skip unimportant ones.

        Clusters with only config files (requirements.txt, etc.) will be skipped.
        """
        logger.info("Prioritizing clusters with LLM")
        self._report_progress("prioritizing_clusters")

        clusters = self.memory.memory.clusters

        prompt = format_prioritize_clusters_prompt(
            file_structure=self.memory.memory.file_structure,
            clusters=clusters,
            architecture_so_far=self.memory.get_architecture_summary(),
        )

        content = self._call_llm(prompt, max_tokens=2000)

        try:
            result = parse_json_response(content)

            # Get exploration order and skip list
            exploration_order = result.get("exploration_order", [])
            clusters_to_skip = result.get("clusters_to_skip", [])
            prioritized = result.get("prioritized_clusters", [])

            # Log the prioritization
            for p in prioritized:
                logger.info(
                    f"Cluster {p['cluster_id']}: {p['priority']} - {p['reason'][:50]}..."
                )

            # Update memory with prioritized order
            if exploration_order:
                self.memory.set_cluster_exploration_order(exploration_order)

            # Mark skipped clusters as explored (so they're not visited)
            for cluster_id in clusters_to_skip:
                logger.info(f"Skipping cluster {cluster_id}")
                self.memory.mark_cluster_skipped(cluster_id)

            logger.info(
                f"Prioritization complete: {len(exploration_order)} to explore, "
                f"{len(clusters_to_skip)} skipped"
            )

        except Exception as e:
            logger.warning(f"Failed to prioritize clusters: {e}. Using default order.")

    def _explore_cluster_iterative(self, cluster_id: str) -> None:
        """
        Step 3: Explore a cluster with iterative wide/narrow reads.

        Flow:
        1. SELECT_INITIAL_FILES: Choose 2-4 files to read first
        2. WIDE_READ: Read with 128k context
        3. REFLECTION: Reflect, decide if more files needed
        4. NARROW_READ: Read specific files (32k) - can be outside cluster
        5. Loop 3-4 until exploration_complete
        6. SYNTHESIS: Create component/hotspot updates
        """
        logger.info(f"Exploring cluster (iterative): {cluster_id}")
        self._report_progress("exploring_cluster", {"cluster_id": cluster_id})

        cluster_files = self.memory.get_cluster_files(cluster_id)

        if not cluster_files:
            logger.warning(f"Cluster {cluster_id} has no files")
            self.memory.mark_cluster_explored(cluster_id)
            return

        # Initialize exploration state
        state = ClusterExplorationState(cluster_id=cluster_id)

        # === PHASE 1: SELECT INITIAL FILES ===
        initial_files = self._select_initial_files(cluster_id, cluster_files)
        logger.info(f"Selected initial files: {initial_files}")

        # === PHASE 2: WIDE READ (128k context) ===
        self._wide_read(state, initial_files)
        logger.info(f"Wide read complete. Questions: {len(state.open_questions)}")

        # === PHASE 3-4: REFLECTION + NARROW READ LOOP ===
        iteration = 0
        while iteration < self.MAX_NARROW_READ_ITERATIONS:
            iteration += 1

            # Reflect on what we've learned
            reflection = self._reflect(state, cluster_files)

            if reflection.get("exploration_complete", False):
                logger.info(f"Exploration complete after {iteration} iterations")
                break

            # Get files to read next
            files_to_read = reflection.get("files_to_read", [])
            if not files_to_read:
                logger.info("No more files to read, ending exploration")
                break

            # Filter to files that exist and haven't been read
            files_to_read = [
                f for f in files_to_read
                if f in self.all_files and f not in state.files_read
            ]

            if not files_to_read:
                logger.info("No valid new files to read")
                break

            # Update questions
            state.open_questions = reflection.get("remaining_questions", [])

            # Add key insights
            for insight in reflection.get("key_insights", []):
                if insight not in state.key_insights:
                    state.key_insights.append(insight)

            # === NARROW READ (32k context) ===
            self._narrow_read(state, files_to_read)
            logger.info(f"Narrow read iteration {iteration}: read {len(files_to_read)} files")

        # === PHASE 5: SYNTHESIS ===
        self._synthesize(state)

        # Mark cluster as explored
        self.memory.mark_cluster_explored(cluster_id)

        logger.info(
            f"Cluster {cluster_id} exploration complete: "
            f"{len(state.files_read)} files read, "
            f"{len(state.hotspots_found)} hotspots found"
        )

    def _select_initial_files(
        self,
        cluster_id: str,
        cluster_files: list[str],
    ) -> list[str]:
        """Select 2-4 files to read first from the cluster."""
        prompt = format_select_initial_files_prompt(
            cluster_id=cluster_id,
            cluster_files=cluster_files,
            file_structure=self.memory.memory.file_structure,
            existing_components=self.memory.get_components_for_prompt(),
        )

        content = self._call_llm(prompt, max_tokens=1000)

        try:
            result = parse_json_response(content)
            selected = result.get("selected_files", [])

            # Validate files exist in cluster
            valid_files = [f for f in selected if f in cluster_files]

            # If no valid files, fall back to first 2-3 files
            if not valid_files:
                valid_files = cluster_files[:min(3, len(cluster_files))]

            return valid_files

        except ValueError as e:
            logger.warning(f"Failed to parse initial file selection: {e}")
            # Fall back to first 2-3 files
            return cluster_files[:min(3, len(cluster_files))]

    def _wide_read(
        self,
        state: ClusterExplorationState,
        files_to_read: list[str],
    ) -> None:
        """Read files with wide context (128k)."""
        # Read file contents (allow more content for wide read)
        file_contents = self.context_builder.read_files(
            files_to_read,
            max_chars_per_file=30000,  # 30k per file
            max_total_chars=100000,    # 100k total
        )

        state.files_read.extend(files_to_read)

        prompt = format_wide_read_prompt(
            cluster_id=state.cluster_id,
            file_contents=file_contents,
            existing_components=self.memory.get_components_for_prompt(),
            active_hotspots=self.memory.get_active_hotspots_for_prompt(),
            architecture_so_far=self.memory.get_architecture_summary(),
        )

        content = self._call_llm(prompt, max_tokens=4000)

        try:
            result = parse_json_response(content)

            # Update state
            state.learnings = result.get("understanding", "")
            state.open_questions = result.get("questions", [])
            state.patterns_observed.extend(result.get("patterns_observed", []))
            state.related_components = result.get("related_to_components", [])

            # Add potential hotspots
            for hs in result.get("potential_hotspots", []):
                if hs not in state.hotspots_found:
                    state.hotspots_found.append(hs)

            # Add purpose as key insight
            purpose = result.get("purpose")
            if purpose:
                state.key_insights.append(f"Purpose: {purpose}")

        except ValueError as e:
            logger.warning(f"Failed to parse wide read response: {e}")

    def _reflect(
        self,
        state: ClusterExplorationState,
        cluster_files: list[str],
    ) -> dict:
        """Reflect on learnings and decide what to read next."""
        # Remaining files in cluster
        remaining_cluster_files = [
            f for f in cluster_files if f not in state.files_read
        ]

        prompt = format_reflection_prompt(
            cluster_id=state.cluster_id,
            learnings_so_far=state.learnings,
            files_read=state.files_read,
            remaining_cluster_files=remaining_cluster_files,
            all_files=self.all_files,
            open_questions=state.open_questions,
        )

        content = self._call_llm(prompt, max_tokens=2000)

        try:
            return parse_json_response(content)
        except ValueError as e:
            logger.warning(f"Failed to parse reflection response: {e}")
            return {"exploration_complete": True}

    def _narrow_read(
        self,
        state: ClusterExplorationState,
        files_to_read: list[str],
    ) -> None:
        """Read specific files with narrow context (32k)."""
        # Read file contents (more limited for narrow read)
        file_contents = self.context_builder.read_files(
            files_to_read,
            max_chars_per_file=10000,  # 10k per file
            max_total_chars=30000,     # 30k total
        )

        state.files_read.extend(files_to_read)

        prompt = format_narrow_read_prompt(
            cluster_id=state.cluster_id,
            file_contents=file_contents,
            questions=state.open_questions,
            learnings_so_far=state.learnings,
        )

        content = self._call_llm(prompt, max_tokens=3000)

        try:
            result = parse_json_response(content)

            # Update learnings
            new_understanding = result.get("new_understanding", "")
            if new_understanding:
                state.learnings = f"{state.learnings}\n\n{new_understanding}"

            # Update questions
            state.open_questions = result.get("new_questions", [])

            # Add hotspots
            for hs in result.get("hotspots_found", []):
                if hs not in state.hotspots_found:
                    state.hotspots_found.append(hs)

            # Track resolved hotspots
            for resolved in result.get("hotspots_resolved", []):
                if resolved not in state.hotspots_resolved:
                    state.hotspots_resolved.append(resolved)

        except ValueError as e:
            logger.warning(f"Failed to parse narrow read response: {e}")

    def _synthesize(self, state: ClusterExplorationState) -> None:
        """Synthesize all learnings into component/hotspot updates."""
        prompt = format_synthesis_prompt(
            cluster_id=state.cluster_id,
            all_files_read=state.files_read,
            complete_understanding=state.learnings,
            key_insights=state.key_insights,
            hotspots_found=state.hotspots_found,
            hotspots_resolved=state.hotspots_resolved,
            existing_components=self.memory.get_components_for_prompt(),
            active_hotspots=self.memory.get_active_hotspots_for_prompt(),
        )

        content = self._call_llm(prompt, max_tokens=4000)

        try:
            result = parse_json_response(content)
            self._process_synthesis_result(state.cluster_id, state.files_read, result)
        except ValueError as e:
            logger.warning(f"Failed to parse synthesis response: {e}")

    def _process_synthesis_result(
        self,
        cluster_id: str,
        files_read: list[str],
        result: dict,
    ) -> None:
        """Process the synthesis result and update memory."""
        components_created = []
        components_updated = []
        hotspots_identified = []
        hotspots_resolved = []
        learnings = []

        # Process component updates
        for update in result.get("component_updates", []):
            action = update.get("action")

            if action == "create":
                comp_id = self.memory.create_component(
                    name=update.get("name", "Unknown"),
                    description=update.get("description", ""),
                    responsibility=update.get("responsibility", ""),
                    files=update.get("files", []),
                    key_files=update.get("key_files", []),
                    source_cluster=cluster_id,
                    patterns=update.get("patterns", []),
                    interfaces=update.get("interfaces", []),
                    rules=update.get("rules", []),
                )
                components_created.append(comp_id)

            elif action == "add_files":
                comp_id = update.get("component_id")
                if comp_id:
                    self.memory.add_files_to_component(
                        component_id=comp_id,
                        files=update.get("files", []),
                        key_files=update.get("key_files", []),
                        source_cluster=cluster_id,
                        description_update=update.get("description_update"),
                    )
                    components_updated.append(comp_id)

        # Process new hotspots
        for hotspot in result.get("new_hotspots", []):
            hs_id = self.memory.add_hotspot(
                description=hotspot.get("description", ""),
                location=hotspot.get("location", ""),
                why_confusing=hotspot.get("why_confusing", ""),
                related_files=hotspot.get("related_files", []),
            )
            if hs_id:
                hotspots_identified.append(hs_id)

        # Process resolved hotspots
        for resolved in result.get("resolved_hotspots", []):
            hs_id = resolved.get("hotspot_id")
            if hs_id:
                self.memory.resolve_hotspot(
                    hotspot_id=hs_id,
                    resolution=resolved.get("resolution", ""),
                    resolved_by_cluster=cluster_id,
                )
                hotspots_resolved.append(hs_id)

        # Process architecture insights
        insights = result.get("architecture_insights", {})

        # Handle dependencies
        for dep in insights.get("new_dependencies", []):
            from_comp = dep.get("from")
            to_comp = dep.get("to")
            if from_comp and to_comp:
                self.memory.add_component_dependency(from_comp, to_comp)

        # Add observations as learnings
        for observation in insights.get("pattern_observations", []):
            self.memory.add_learning(f"Pattern: {observation}")
            learnings.append(observation)

        if insights.get("data_flow"):
            self.memory.add_learning(f"Data flow: {insights['data_flow']}")
            learnings.append(insights["data_flow"])

        # Record exploration step
        self.memory.record_exploration_step(
            cluster_id=cluster_id,
            files_read=files_read,
            components_created=components_created,
            components_updated=components_updated,
            hotspots_identified=hotspots_identified,
            hotspots_resolved=hotspots_resolved,
            learnings=learnings,
        )

        logger.info(
            f"Cluster {cluster_id}: "
            f"{len(components_created)} components created, "
            f"{len(components_updated)} updated, "
            f"{len(hotspots_identified)} hotspots found, "
            f"{len(hotspots_resolved)} resolved"
        )

    def _generate_output(
        self,
        start_time: float,
        status: str,
        error_message: str = None,
    ) -> tuple[ArchitectureDocument, ExplorationResult]:
        """Generate final output from exploration."""
        arch = self.memory.memory.architecture

        # Collect component relationships
        relationships = []
        for comp in arch.components:
            for dep_id in comp.depends_on:
                relationships.append({
                    "from": comp.id,
                    "to": dep_id,
                    "relationship_type": "depends_on",
                })

        # Collect all rules from components
        all_rules = []
        for comp in arch.components:
            all_rules.extend(comp.rules)

        # Collect all patterns
        all_patterns = []
        for comp in arch.components:
            all_patterns.extend(comp.patterns)

        architecture_doc = ArchitectureDocument(
            codebase_name=self.codebase_id,
            architecture_pattern=arch.architecture_pattern or "Unknown",
            overview=arch.data_flow_description or "See components for details.",
            components=arch.components,
            component_relationships=relationships,
            active_hotspots=arch.active_hotspots,
            resolved_hotspots=arch.resolved_hotspots,
            entry_points=arch.main_entry_points,
            data_flow=arch.data_flow_description,
            key_patterns=list(set(all_patterns)),
            critical_rules=list(set(all_rules)),
            learnings=arch.learnings,
        )

        # Generate result
        progress = self.memory.get_exploration_progress()
        result = ExplorationResult(
            project_id=self.project_id,
            status=status,
            clusters_explored=progress.get("clusters_explored", 0),
            total_clusters=progress.get("total_clusters", 0),
            components_found=progress.get("components_discovered", 0),
            active_hotspots=progress.get("active_hotspots", 0),
            resolved_hotspots=progress.get("resolved_hotspots", 0),
            learnings=progress.get("learnings", 0),
            duration_seconds=time.time() - start_time,
            error_message=error_message,
        )

        return architecture_doc, result

    def get_progress(self) -> dict:
        """Get current exploration progress."""
        return self.memory.get_exploration_progress()

    def get_architecture_summary(self) -> str:
        """Get current architecture understanding summary."""
        return self.memory.get_architecture_summary()


def run_exploration(
    project_id: str,
    reset: bool = False,
    timeout_minutes: int = 60,
    max_clusters: Optional[int] = None,
    verbose: bool = False,
    config: Optional[HotspotConfig] = None,
    progress_callback: Optional[Callable[[dict], None]] = None,
) -> ExplorationResult:
    """
    Run codebase exploration.

    Args:
        project_id: Project UUID
        reset: If True, start fresh exploration
        timeout_minutes: Maximum runtime in minutes
        max_clusters: Maximum clusters to explore (None = all)
        verbose: If True, enable verbose logging
        config: Optional configuration
        progress_callback: Optional progress callback

    Returns:
        ExplorationResult with exploration statistics
    """
    if verbose:
        logging.basicConfig(level=logging.INFO)
        logger.setLevel(logging.INFO)

    agent = ExplorationAgent(
        project_id=project_id,
        config=config,
        progress_callback=progress_callback,
    )

    _, result = agent.explore(
        reset=reset,
        timeout_minutes=timeout_minutes,
        max_clusters=max_clusters,
    )

    return result
