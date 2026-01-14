# Continuous Codebase Exploration Workflow

## Overview

This document describes an agentic exploration workflow that progressively discovers and documents a codebase's architecture through continuous, iterative exploration. The agent builds understanding incrementally by exploring clusters one at a time, dynamically forming components, and identifying hotspots (areas of confusion for AI agents) as it goes.

**Key Principles:**
- **Single continuous exploration** - No rigid phases, just iterative deepening
- **File structure first** - Start by understanding the codebase layout
- **Clustering as guide** - Hierarchical clusters provide exploration order, not component definitions
- **Dynamic component formation** - Components emerge and grow as clusters are explored
- **Hotspot identification and resolution** - Track confusing areas, resolve them as understanding grows

---

## Exploration Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        CONTINUOUS EXPLORATION                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  1. UNDERSTAND FILE STRUCTURE                                           │
│     └── Directory tree, file types, overall layout                      │
│                                                                         │
│  2. GET HIERARCHICAL CLUSTERS                                           │
│     └── Embedding-based clustering as exploration guide                 │
│                                                                         │
│  3. FOR EACH CLUSTER (Iterative Exploration):                           │
│     │                                                                   │
│     │  ┌─────────────────────────────────────────────────────────────┐  │
│     │  │  a. SELECT_INITIAL_FILES                                    │  │
│     │  │     └── Choose 2-4 meaningful files to start                │  │
│     │  │                                                             │  │
│     │  │  b. WIDE_READ (128k context)                                │  │
│     │  │     └── Read selected files, understand purpose & patterns  │  │
│     │  │                                                             │  │
│     │  │  c. REFLECTION + NARROW_READ LOOP (max 5 iterations)        │  │
│     │  │     ├── Reflect on what was learned and gaps                │  │
│     │  │     ├── Request specific files (can be OUTSIDE cluster)     │  │
│     │  │     └── Read with 32k context to fill gaps                  │  │
│     │  │                                                             │  │
│     │  │  d. SYNTHESIS                                               │  │
│     │  │     ├── Create/update components                            │  │
│     │  │     ├── Identify new hotspots                               │  │
│     │  │     ├── Resolve earlier hotspots if clarified               │  │
│     │  │     └── Update architecture understanding                   │  │
│     │  └─────────────────────────────────────────────────────────────┘  │
│                                                                         │
│  4. AS EXPLORATION CONTINUES:                                           │
│     ├── Refine component boundaries                                     │
│     ├── Resolve hotspots when clarifying info found                     │
│     ├── Same file can belong to multiple components                     │
│     └── Build complete architecture map                                 │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Data Structures

### Component

```python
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
    files: List[str]
    key_files: List[str]  # Most important files

    # Source tracking
    source_clusters: List[str]  # Which clusters contributed files

    # Relationships (discovered during exploration)
    depends_on: List[str]  # Component IDs this depends on
    depended_by: List[str]  # Component IDs that depend on this

    # Understanding
    patterns: List[str]  # Design patterns used
    interfaces: List[str]  # Public APIs/entry points
    rules: List[str]  # Important rules for modifying this component
```

### Hotspot

```python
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
    related_files: List[str]
    related_components: List[str]

    # Resolution tracking
    status: Literal["active", "resolved"]
    resolution: Optional[str]  # How it was clarified (if resolved)
    resolved_by_cluster: Optional[str]  # Which cluster exploration resolved it
```

### Architecture Understanding

```python
@dataclass
class ArchitectureUnderstanding:
    """
    The agent's evolving understanding of the codebase architecture.
    Built progressively as clusters are explored.
    """
    # Components discovered
    components: List[Component]

    # High-level insights
    architecture_pattern: Optional[str]  # e.g., "microservices", "monolith", "layered"
    main_entry_points: List[str]
    data_flow_description: str

    # Hotspots
    active_hotspots: List[Hotspot]
    resolved_hotspots: List[Hotspot]  # Kept for learning

    # Exploration state
    explored_clusters: List[str]
    unexplored_clusters: List[str]

    # Key learnings (from resolved hotspots and exploration)
    learnings: List[str]
```

### Cluster Exploration State

```python
@dataclass
class ClusterExplorationState:
    """
    Tracks state during iterative exploration of a single cluster.
    Used internally by the agent during the exploration loop.
    """
    cluster_id: str
    cluster_files: List[str]

    # Files read during this exploration (can include files outside cluster)
    files_read: List[str] = field(default_factory=list)

    # Accumulated understanding
    learnings: List[str] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)  # Open questions

    # Discoveries during exploration
    potential_hotspots: List[dict] = field(default_factory=list)
    resolved_hotspots: List[dict] = field(default_factory=list)

    # Iteration tracking
    iteration: int = 0
    exploration_complete: bool = False
    confidence: str = "low"  # low, medium, high
```

### Exploration Memory

```python
@dataclass
class ExplorationMemory:
    """
    Persistent memory stored in Supabase.
    Accumulates across the entire exploration session.
    """
    codebase_id: str
    last_updated: datetime

    # Initial context
    file_structure: str  # Directory tree
    file_count: int
    file_types: Dict[str, int]  # .py: 45, .ts: 30, etc.

    # Clustering
    clusters: Dict[str, List[str]]  # cluster_id -> file paths
    cluster_hierarchy: Dict[str, List[str]]  # parent -> children clusters

    # Progressive understanding
    architecture: ArchitectureUnderstanding

    # Exploration history
    exploration_log: List[ExplorationStep]

@dataclass
class ExplorationStep:
    """Record of a single exploration action."""
    timestamp: datetime
    cluster_id: str
    files_read: List[str]

    # What was learned
    components_created: List[str]  # Component IDs
    components_updated: List[str]  # Component IDs (files added)
    hotspots_identified: List[str]  # Hotspot IDs
    hotspots_resolved: List[str]  # Hotspot IDs
    learnings: List[str]
```

---

## Exploration Agent

### Main Agent Class

```python
class ExplorationAgent:
    """
    The exploration agent that continuously explores a codebase,
    building understanding cluster by cluster.
    """

    def __init__(self, supabase_client, llm_client, codebase_id: str):
        self.supabase = supabase_client
        self.llm = llm_client
        self.codebase_id = codebase_id
        self.memory = self._load_or_create_memory()

    async def explore(self) -> ExplorationMemory:
        """
        Main exploration loop.

        1. Understand file structure (if not done)
        2. Get hierarchical clusters (if not done)
        3. Explore each cluster, building understanding
        """

        # Step 1: Understand file structure
        if not self.memory.file_structure:
            await self._understand_file_structure()

        # Step 2: Get hierarchical clusters
        if not self.memory.clusters:
            await self._generate_clusters()

        # Step 3: Explore clusters one by one
        while self.memory.architecture.unexplored_clusters:
            cluster_id = self._choose_next_cluster()
            await self._explore_cluster(cluster_id)
            self._save_memory()

        return self.memory
```

### Step 1: Understand File Structure

```python
async def _understand_file_structure(self):
    """
    First step: understand the overall file structure.
    This gives the agent a map before diving in.
    """
    # Generate directory tree
    self.memory.file_structure = self._generate_directory_tree()

    # Count files by type
    self.memory.file_types = self._count_file_types()
    self.memory.file_count = sum(self.memory.file_types.values())

    # Ask LLM for initial impressions
    response = await self.llm.invoke(
        prompt=FILE_STRUCTURE_PROMPT.format(
            directory_tree=self.memory.file_structure,
            file_types=self.memory.file_types
        )
    )

    # Store initial architecture hypothesis
    initial_understanding = self._parse_initial_understanding(response)
    self.memory.architecture.architecture_pattern = initial_understanding.get("pattern")
    self.memory.architecture.main_entry_points = initial_understanding.get("entry_points", [])
```

### Step 2: Generate Hierarchical Clusters

```python
async def _generate_clusters(self):
    """
    Generate hierarchical clusters from file embeddings.
    Clusters guide exploration order but don't define components.
    """
    # Retrieve embeddings from Supabase
    embeddings = self._get_file_embeddings()

    # Reduce dimensionality
    reduced = self._pca_reduce(embeddings, n_components=50)

    # Hierarchical clustering based on codebase size
    if self.memory.file_count < 50:
        n_clusters = 5
        depth = 1
    elif self.memory.file_count < 200:
        n_clusters = 10
        depth = 2
    elif self.memory.file_count < 500:
        n_clusters = 15
        depth = 2
    else:
        n_clusters = 20
        depth = 3

    # Generate clusters
    clusters, hierarchy = self._hierarchical_cluster(reduced, n_clusters, depth)

    self.memory.clusters = clusters
    self.memory.cluster_hierarchy = hierarchy
    self.memory.architecture.unexplored_clusters = list(clusters.keys())
```

### Step 3: Iterative Cluster Exploration

The agent explores each cluster through an iterative process that allows it to build deep understanding:

```python
MAX_NARROW_READ_ITERATIONS = 5

async def _explore_cluster_iterative(self, cluster_id: str):
    """
    Explore a cluster using iterative wide/narrow reads.

    Process:
    1. SELECT_INITIAL_FILES: Choose 2-4 meaningful files to start
    2. WIDE_READ (128k): Read with full context, understand patterns
    3. REFLECTION + NARROW_READ loop: Fill gaps, can read files OUTSIDE cluster
    4. SYNTHESIS: Create/update components, identify/resolve hotspots
    """
    cluster_files = self.memory.clusters[cluster_id]

    # Initialize exploration state
    state = ClusterExplorationState(
        cluster_id=cluster_id,
        cluster_files=cluster_files
    )

    # Step 1: SELECT_INITIAL_FILES
    initial_files = await self._select_initial_files(cluster_id, cluster_files)

    # Step 2: WIDE_READ (128k context)
    await self._wide_read(state, initial_files)

    # Step 3-4: REFLECTION + NARROW_READ loop
    while state.iteration < MAX_NARROW_READ_ITERATIONS:
        # Reflect on learnings and decide what to read next
        reflection = await self._reflect(state, cluster_files)

        if reflection.get("exploration_complete", False):
            state.exploration_complete = True
            state.confidence = reflection.get("confidence", "medium")
            break

        # Get files to read (can be OUTSIDE cluster)
        files_to_read = reflection.get("files_to_read", [])
        if not files_to_read:
            break

        # NARROW_READ (32k context)
        await self._narrow_read(state, files_to_read)
        state.iteration += 1

    # Step 5: SYNTHESIS
    result = await self._synthesize(state)

    # Apply results to memory
    self._apply_exploration_result(cluster_id, result)
```

#### Step 3a: Select Initial Files

```python
async def _select_initial_files(
    self, cluster_id: str, cluster_files: List[str]
) -> List[str]:
    """
    Ask LLM to select 2-4 meaningful files to start exploration.

    Considers:
    - Entry points (main.py, index.ts, __init__.py)
    - Files with descriptive names
    - Files that appear central to the cluster
    """
    response = await self.llm.invoke(
        prompt=SELECT_INITIAL_FILES_PROMPT.format(
            cluster_id=cluster_id,
            cluster_files=cluster_files,
            file_structure=self.memory.file_structure[:2000],
            existing_components=self._format_components()
        )
    )

    result = parse_json_response(response)
    return result.get("selected_files", cluster_files[:3])
```

#### Step 3b: Wide Read (128k Context)

```python
async def _wide_read(
    self, state: ClusterExplorationState, files: List[str]
) -> None:
    """
    Read files with full 128k context for initial understanding.

    Captures:
    - Purpose and patterns
    - Potential hotspots
    - Questions that need answering
    - Imports and dependencies
    """
    # Read file contents (allow up to 30k per file)
    file_contents = self._read_files(files, max_per_file=30000)
    state.files_read.extend(files)

    response = await self.llm.invoke(
        prompt=WIDE_READ_PROMPT.format(
            cluster_id=state.cluster_id,
            file_contents=file_contents,
            existing_components=self._format_components(),
            active_hotspots=self._format_hotspots(),
            architecture_so_far=self._summarize_architecture()
        ),
        context_window="128k"
    )

    result = parse_json_response(response)

    # Accumulate learnings
    state.learnings.append(result.get("understanding", ""))
    state.questions.extend(result.get("questions", []))
    state.potential_hotspots.extend(result.get("potential_hotspots", []))
```

#### Step 3c: Reflection

```python
async def _reflect(
    self, state: ClusterExplorationState, cluster_files: List[str]
) -> dict:
    """
    Reflect on learnings and decide what to read next.

    Can request files:
    - From remaining cluster files
    - From OUTSIDE the cluster (imports, dependencies)
    """
    remaining_files = [f for f in cluster_files if f not in state.files_read]

    response = await self.llm.invoke(
        prompt=REFLECTION_PROMPT.format(
            cluster_id=state.cluster_id,
            learnings_so_far="\n".join(state.learnings),
            files_read=state.files_read,
            remaining_cluster_files=remaining_files,
            all_files=self._get_all_files()[:100],  # Limit for context
            open_questions=state.questions
        )
    )

    return parse_json_response(response)
```

#### Step 3d: Narrow Read (32k Context)

```python
async def _narrow_read(
    self, state: ClusterExplorationState, files: List[str]
) -> None:
    """
    Read specific files with 32k context to fill gaps.

    Files can be OUTSIDE the current cluster if they are:
    - Imports referenced in cluster files
    - Dependencies needed to understand behavior
    - Related files that clarify hotspots
    """
    # Read file contents (allow up to 10k per file)
    file_contents = self._read_files(files, max_per_file=10000)
    state.files_read.extend(files)

    response = await self.llm.invoke(
        prompt=NARROW_READ_PROMPT.format(
            cluster_id=state.cluster_id,
            file_contents=file_contents,
            questions=state.questions,
            learnings_so_far="\n".join(state.learnings)
        ),
        context_window="32k"
    )

    result = parse_json_response(response)

    # Update state with new learnings
    state.learnings.append(result.get("new_understanding", ""))
    state.questions = result.get("new_questions", [])  # Replace with remaining
    state.potential_hotspots.extend(result.get("hotspots_found", []))
    state.resolved_hotspots.extend(result.get("hotspots_resolved", []))
```

#### Step 3e: Synthesis

```python
async def _synthesize(self, state: ClusterExplorationState) -> ClusterExplorationResult:
    """
    Synthesize all learnings into component and architecture updates.

    Produces:
    - Component creates/updates
    - New hotspots
    - Resolved hotspots
    - Architecture insights
    """
    response = await self.llm.invoke(
        prompt=SYNTHESIS_PROMPT.format(
            cluster_id=state.cluster_id,
            all_files_read=state.files_read,
            complete_understanding="\n".join(state.learnings),
            key_insights=state.learnings[-3:] if state.learnings else [],
            hotspots_found=state.potential_hotspots,
            hotspots_resolved=state.resolved_hotspots,
            existing_components=self._format_components(),
            active_hotspots=self._format_hotspots()
        )
    )

    result = parse_json_response(response)

    return ClusterExplorationResult(
        cluster_id=state.cluster_id,
        cluster_understanding=result.get("cluster_understanding", ""),
        component_updates=result.get("component_updates", []),
        new_hotspots=result.get("new_hotspots", []),
        resolved_hotspots=result.get("resolved_hotspots", []),
        architecture_insights=result.get("architecture_insights", {})
    )
```

### Applying Exploration Results

```python
def _apply_exploration_result(self, cluster_id: str, result: ClusterExplorationResult):
    """Apply the exploration results to memory."""

    # Update components
    for comp_update in result.component_updates:
        if comp_update.get("action") == "create":
            self._create_component(comp_update, cluster_id)
        elif comp_update.get("action") == "add_files":
            self._add_files_to_component(comp_update, cluster_id)

    # Handle hotspots
    for hotspot in result.new_hotspots:
        self._add_hotspot(hotspot)

    for resolved in result.resolved_hotspots:
        self._resolve_hotspot(resolved, cluster_id)

    # Update architecture understanding
    self._update_architecture(result.architecture_insights)

    # Record exploration step
    self._record_exploration_step(cluster_id, result)

    # Mark cluster as explored
    self.memory.architecture.explored_clusters.append(cluster_id)
    self.memory.architecture.unexplored_clusters.remove(cluster_id)
```

---

## Component Management

**Important**: A file can belong to multiple components. Components represent logical responsibilities, and a single file may contribute to multiple responsibilities (e.g., a utility file used by several components, or a file that bridges two systems).

### Creating vs Adding to Components

```python
def _create_component(self, update: ComponentUpdate):
    """Create a new component from cluster exploration."""
    component = Component(
        id=generate_id(),
        name=update.name,
        description=update.description,
        responsibility=update.responsibility,
        files=update.files,
        key_files=update.key_files,
        source_clusters=[update.source_cluster],
        depends_on=[],
        depended_by=[],
        patterns=update.patterns,
        interfaces=update.interfaces,
        rules=update.rules
    )
    self.memory.architecture.components.append(component)

def _add_files_to_component(self, update: ComponentUpdate):
    """
    Add files from a new cluster to an existing component.

    This happens when the agent discovers that files in the current
    cluster belong to a component it already identified from a
    previous cluster.
    """
    component = self._get_component(update.component_id)

    # Add new files
    for file_path in update.files:
        if file_path not in component.files:
            component.files.append(file_path)

    # Update key files if any
    for key_file in update.key_files:
        if key_file not in component.key_files:
            component.key_files.append(key_file)

    # Track which cluster contributed
    if update.source_cluster not in component.source_clusters:
        component.source_clusters.append(update.source_cluster)

    # Update description if it's become clearer
    if update.description_update:
        component.description = update.description_update
```

---

## Hotspot Management

### Hotspot Lifecycle

```python
def _add_hotspot(self, hotspot_data: dict):
    """
    Add a new hotspot identified during exploration.

    Hotspots are areas that would confuse an AI coding agent:
    - Implicit conventions not documented
    - Non-obvious dependencies
    - Magic values or patterns
    - Inconsistent naming
    - Complex initialization sequences
    """
    hotspot = Hotspot(
        id=generate_id(),
        description=hotspot_data["description"],
        location=hotspot_data["location"],
        why_confusing=hotspot_data["why_confusing"],
        related_files=hotspot_data["related_files"],
        related_components=hotspot_data.get("related_components", []),
        status="active",
        resolution=None,
        resolved_by_cluster=None
    )
    self.memory.architecture.active_hotspots.append(hotspot)

def _resolve_hotspot(self, resolution_data: dict):
    """
    Resolve a hotspot when exploration provides clarification.

    The hotspot is moved from active to resolved, and the
    learning is captured in agent memory.
    """
    hotspot_id = resolution_data["hotspot_id"]
    hotspot = self._get_hotspot(hotspot_id)

    # Update hotspot
    hotspot.status = "resolved"
    hotspot.resolution = resolution_data["resolution"]
    hotspot.resolved_by_cluster = resolution_data["cluster_id"]

    # Move to resolved list
    self.memory.architecture.active_hotspots.remove(hotspot)
    self.memory.architecture.resolved_hotspots.append(hotspot)

    # Add learning to memory
    learning = f"RESOLVED: {hotspot.description} - {hotspot.resolution}"
    self.memory.architecture.learnings.append(learning)
```

---

## Exploration Prompts

### File Structure Prompt

```python
FILE_STRUCTURE_PROMPT = """
You are analyzing a codebase to understand its structure before deep exploration.

## Directory Structure
{directory_tree}

## File Type Distribution
{file_types}

## Your Task

Based on the file structure alone, provide initial observations:

1. **Architecture Pattern**: What type of architecture does this appear to be?
   (e.g., monolith, microservices, layered, MVC, etc.)

2. **Main Entry Points**: What files appear to be entry points?
   (e.g., main.py, index.ts, app.py, server.js)

3. **Key Directories**: What do the main directories seem to contain?

4. **Initial Observations**: Any patterns or organization you notice?

## Output Format

Return ONLY a valid JSON object (no markdown, no extra text):
{
  "pattern": "layered",
  "entry_points": ["src/main.py", "src/api/index.py"],
  "directory_insights": {
    "src/api": "API endpoints",
    "src/models": "Data models",
    "src/utils": "Utility functions"
  },
  "observations": ["Follows standard Python project structure", "..."]
}
"""
```

### Select Initial Files Prompt

```python
SELECT_INITIAL_FILES_PROMPT = """
You are starting to explore a cluster of related files.

## Current Cluster: {cluster_id}

## Files in This Cluster
{cluster_files}

## File Structure (for reference)
{file_structure}

## Existing Components (from previous exploration)
{existing_components}

## Your Task

Select 2-4 files to read first. Choose files that will give you the best initial understanding of what this cluster does.

Consider:
- Entry points (main.py, index.ts, __init__.py, etc.)
- Files with descriptive names that suggest core functionality
- Files that appear to be central to this cluster

## Output Format

Return ONLY a valid JSON object:
{
  "selected_files": ["path/to/file1.py", "path/to/file2.py"],
  "reasoning": "Brief explanation of why these files were selected"
}
"""
```

### Wide Read Prompt (128k Context)

```python
WIDE_READ_PROMPT = """
You are reading files to understand a cluster of related code.

## Current Cluster: {cluster_id}

## Files You Requested
{file_contents}

## Existing Components (from previous exploration)
{existing_components}

## Active Hotspots (areas of confusion that might be clarified)
{active_hotspots}

## Architecture Understanding So Far
{architecture_so_far}

## Your Task

Read and understand these files. Focus on:
1. What is the purpose of this code?
2. How does it fit with existing components?
3. What patterns or conventions does it use?
4. Are there any confusing areas (potential hotspots)?

## Output Format

Return ONLY a valid JSON object:
{
  "understanding": "What you learned from reading these files",
  "purpose": "The main purpose/responsibility of this code",
  "patterns_observed": ["Pattern 1", "Pattern 2"],
  "potential_hotspots": [
    {
      "description": "What is confusing",
      "location": "file_path.py",
      "why_confusing": "Why an AI would struggle with this"
    }
  ],
  "questions": ["Question 1 that needs answering", "Question 2"],
  "related_to_components": ["component-id-1"],
  "imports_or_dependencies": ["List of imports/files this code depends on"]
}
"""
```

### Reflection Prompt

```python
REFLECTION_PROMPT = """
You have been exploring a cluster of code. Reflect on what you've learned and decide what to read next.

## Current Cluster: {cluster_id}

## What You've Learned So Far
{learnings_so_far}

## Files Already Read
{files_read}

## Remaining Cluster Files (not yet read)
{remaining_cluster_files}

## All Files in Codebase (for reference)
{all_files}

## Open Questions
{open_questions}

## Your Task

Decide if you need to read more files to complete your understanding.

You can request files from:
- Remaining files in this cluster
- Files OUTSIDE this cluster if they are imports/dependencies you need to understand
- The same file can belong to multiple components

If your understanding is complete, set "exploration_complete" to true.

## Output Format

Return ONLY a valid JSON object:
{
  "exploration_complete": false,
  "confidence": "low|medium|high",
  "files_to_read": ["path/to/file1.py", "path/to/file2.py"],
  "reason_for_files": "Why these specific files will help",
  "remaining_questions": ["Questions still unanswered"],
  "key_insights": ["Important things learned so far"]
}
"""
```

### Narrow Read Prompt (32k Context)

```python
NARROW_READ_PROMPT = """
You are reading specific files to answer questions and complete your understanding.

## Current Cluster: {cluster_id}

## Files You Requested
{file_contents}

## Questions You're Trying to Answer
{questions}

## What You've Learned So Far
{learnings_so_far}

## Your Task

Read these files to answer your open questions and deepen understanding.

## Output Format

Return ONLY a valid JSON object:
{
  "answers": {
    "Question 1": "Answer based on what you read",
    "Question 2": "Answer or 'Still unclear'"
  },
  "new_understanding": "What you learned from these files",
  "new_questions": ["Any new questions that arose"],
  "hotspots_found": [
    {
      "description": "What is confusing",
      "location": "file_path.py",
      "why_confusing": "Why an AI would struggle"
    }
  ],
  "hotspots_resolved": [
    {
      "hotspot_id": "hs-123",
      "resolution": "How this clarifies the confusion"
    }
  ]
}
"""
```

### Synthesis Prompt

```python
SYNTHESIS_PROMPT = """
You have finished exploring a cluster. Synthesize your learnings into component and architecture updates.

## Current Cluster: {cluster_id}

## All Files Read During This Exploration
{all_files_read}

## Complete Understanding
{complete_understanding}

## Key Insights
{key_insights}

## Hotspots Found
{hotspots_found}

## Hotspots Resolved
{hotspots_resolved}

## Existing Components
{existing_components}

## Active Hotspots (might be resolved by this exploration)
{active_hotspots}

## Your Task

Create or update components based on your exploration. Remember:
- A file can belong to multiple components
- Components should represent logical architectural units
- Only create a new component if it has a distinct responsibility

## Output Format

Return ONLY a valid JSON object:
{
  "cluster_understanding": "Summary of what this cluster does",

  "component_updates": [
    {
      "action": "create",
      "name": "Component Name",
      "description": "What it does",
      "responsibility": "Single sentence responsibility",
      "files": ["file1.py", "file2.py"],
      "key_files": ["main_file.py"],
      "patterns": ["Factory pattern"],
      "interfaces": ["public_function()"],
      "rules": ["Always call init() first"]
    },
    {
      "action": "add_files",
      "component_id": "existing-component-id",
      "files": ["new_file.py"],
      "key_files": [],
      "description_update": null
    }
  ],

  "new_hotspots": [
    {
      "description": "What is confusing",
      "location": "file_path.py",
      "why_confusing": "Why an AI would struggle with this",
      "related_files": ["file1.py", "file2.py"]
    }
  ],

  "resolved_hotspots": [
    {
      "hotspot_id": "hs-123",
      "resolution": "How this cluster clarifies the confusion"
    }
  ],

  "architecture_insights": {
    "new_dependencies": [{"from": "comp-a", "to": "comp-b"}],
    "pattern_observations": ["Uses dependency injection"],
    "data_flow": "Description of how data flows through these files"
  }
}
"""
```

---

## Memory Manager

```python
class MemoryManager:
    """
    Manages persistent memory in Supabase.
    """

    def __init__(self, supabase_client, codebase_id: str):
        self.client = supabase_client
        self.codebase_id = codebase_id

    def load(self) -> Optional[ExplorationMemory]:
        """Load existing exploration memory."""
        result = self.client.table("exploration_memory").select("*").eq(
            "codebase_id", self.codebase_id
        ).execute()

        if result.data:
            return self._deserialize(result.data[0])
        return None

    def save(self, memory: ExplorationMemory):
        """Save exploration memory."""
        data = self._serialize(memory)
        self.client.table("exploration_memory").upsert(data).execute()

    def _serialize(self, memory: ExplorationMemory) -> dict:
        """Convert memory to JSON for storage."""
        return {
            "codebase_id": memory.codebase_id,
            "last_updated": memory.last_updated.isoformat(),
            "file_structure": memory.file_structure,
            "file_count": memory.file_count,
            "file_types": memory.file_types,
            "clusters": memory.clusters,
            "cluster_hierarchy": memory.cluster_hierarchy,
            "architecture": self._serialize_architecture(memory.architecture),
            "exploration_log": [
                self._serialize_step(step) for step in memory.exploration_log
            ]
        }

    def _deserialize(self, data: dict) -> ExplorationMemory:
        """Convert JSON back to memory object."""
        # Implementation details...
        pass
```

---

## Supabase Schema

```sql
-- Exploration memory table
CREATE TABLE exploration_memory (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    codebase_id TEXT NOT NULL UNIQUE,
    last_updated TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    -- Initial context
    file_structure TEXT,
    file_count INTEGER,
    file_types JSONB,

    -- Clustering
    clusters JSONB,  -- {cluster_id: [file_paths]}
    cluster_hierarchy JSONB,  -- {parent: [children]}

    -- Architecture understanding
    architecture JSONB,  -- Full ArchitectureUnderstanding

    -- Exploration history
    exploration_log JSONB,  -- List of ExplorationStep

    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Index for fast lookup
CREATE INDEX idx_exploration_memory_codebase ON exploration_memory(codebase_id);

-- File embeddings table (already exists, for reference)
CREATE TABLE file_embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    codebase_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    embedding VECTOR(1536),
    content_hash TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    UNIQUE(codebase_id, file_path)
);
```

---

## Output: Final Architecture Document

After exploration completes, the agent produces:

```python
@dataclass
class ArchitectureDocument:
    """Final output of exploration."""

    # Overview
    codebase_name: str
    architecture_pattern: str
    overview: str

    # Components
    components: List[Component]
    component_relationships: List[dict]  # {from, to, relationship_type}

    # Hotspots for AI agents
    active_hotspots: List[Hotspot]  # Still confusing
    resolved_hotspots: List[Hotspot]  # With learnings

    # Key insights
    entry_points: List[str]
    data_flow: str
    key_patterns: List[str]
    critical_rules: List[str]

    # Learnings (from resolved hotspots)
    learnings: List[str]
```

---

## Success Criteria

1. **Component Coverage**: All files assigned to components
2. **Hotspot Identification**: Confusing areas documented with explanations
3. **Hotspot Resolution**: Hotspots resolved when clarifying info found
4. **Architecture Clarity**: Clear description of overall architecture
5. **AI Usability**: An AI coding agent can use this to navigate the codebase effectively
