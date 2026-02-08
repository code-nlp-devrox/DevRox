"""
LLM Prompts for Continuous Codebase Exploration.

Based on EXPLORATION_WORKFLOW_DESIGN.md

Iterative cluster exploration:
1. SELECT_INITIAL_FILES: Choose which files to read first from cluster
2. WIDE_READ: Read files with 128k context, understand them
3. REFLECTION: Reflect on learnings, identify gaps, request more files
4. NARROW_READ: Read specific files (32k) to fill gaps
5. SYNTHESIS: Combine all learnings into component/hotspot updates
"""

import json


# =============================================================================
# FILE STRUCTURE PROMPT
# =============================================================================

FILE_STRUCTURE_PROMPT = """You are analyzing a codebase to understand its structure before deep exploration.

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
{{
  "pattern": "layered",
  "entry_points": ["src/main.py", "src/api/index.py"],
  "directory_insights": {{
    "src/api": "API endpoints",
    "src/models": "Data models",
    "src/utils": "Utility functions"
  }},
  "observations": ["Follows standard Python project structure", "..."]
}}
"""


# =============================================================================
# CLUSTER PRIORITIZATION PROMPT
# =============================================================================

PRIORITIZE_CLUSTERS_PROMPT = """You are analyzing clusters of files to decide which are worth exploring for understanding the codebase architecture.

## Codebase Overview
{file_structure}

## Architecture Understanding So Far
{architecture_so_far}

## Clusters to Prioritize
{clusters}

## Your Task

Analyze each cluster and decide:
1. **Priority**: high, medium, low, or skip
2. **Reason**: Why this priority?

Guidelines for prioritization:
- **HIGH**: Core business logic, main workflows, entry points, key services
- **MEDIUM**: Supporting utilities, helpers, secondary features
- **LOW**: Tests, examples, scripts (might explore if time permits)
- **SKIP**: Configuration files only (requirements.txt, package.json), generated files, lock files, pure documentation clusters

IMPORTANT: Clusters with only config/dependency files (requirements.txt, package.json, etc.) should be marked as "skip" - they don't help understand architecture.

## Output Format

Return ONLY a valid JSON object:
{{
  "prioritized_clusters": [
    {{
      "cluster_id": "cluster_0",
      "priority": "high",
      "reason": "Contains main workflow files and entry points"
    }},
    {{
      "cluster_id": "cluster_3",
      "priority": "skip",
      "reason": "Only contains requirements.txt and config files"
    }}
  ],
  "exploration_order": ["cluster_0", "cluster_2", "cluster_1"],
  "clusters_to_skip": ["cluster_3", "cluster_4"]
}}
"""


# =============================================================================
# ITERATIVE CLUSTER EXPLORATION PROMPTS
# =============================================================================

SELECT_INITIAL_FILES_PROMPT = """You are starting to explore a cluster of related files.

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
{{
  "selected_files": ["path/to/file1.py", "path/to/file2.py"],
  "reasoning": "Brief explanation of why these files were selected"
}}
"""


WIDE_READ_PROMPT = """You are reading files to understand a cluster of related code.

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
{{
  "understanding": "What you learned from reading these files",
  "purpose": "The main purpose/responsibility of this code",
  "patterns_observed": ["Pattern 1", "Pattern 2"],
  "potential_hotspots": [
    {{
      "description": "What is confusing",
      "location": "file_path.py",
      "why_confusing": "Why an AI would struggle with this"
    }}
  ],
  "questions": ["Question 1 that needs answering", "Question 2"],
  "related_to_components": ["component-id-1"],
  "imports_or_dependencies": ["List of imports/files this code depends on"]
}}
"""


REFLECTION_PROMPT = """You have been exploring a cluster of code. Reflect on what you've learned and decide what to read next.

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
{{
  "exploration_complete": false,
  "confidence": "low|medium|high",
  "files_to_read": ["path/to/file1.py", "path/to/file2.py"],
  "reason_for_files": "Why these specific files will help",
  "remaining_questions": ["Questions still unanswered"],
  "key_insights": ["Important things learned so far"]
}}
"""


NARROW_READ_PROMPT = """You are reading specific files to answer questions and complete your understanding.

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
{{
  "answers": {{
    "Question 1": "Answer based on what you read",
    "Question 2": "Answer or 'Still unclear'"
  }},
  "new_understanding": "What you learned from these files",
  "new_questions": ["Any new questions that arose"],
  "hotspots_found": [
    {{
      "description": "What is confusing",
      "location": "file_path.py",
      "why_confusing": "Why an AI would struggle"
    }}
  ],
  "hotspots_resolved": [
    {{
      "hotspot_id": "hs-123",
      "resolution": "How this clarifies the confusion"
    }}
  ]
}}
"""


SYNTHESIS_PROMPT = """You have finished exploring a cluster. Synthesize your learnings into component and architecture updates.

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
{{
  "cluster_understanding": "Summary of what this cluster does",

  "component_updates": [
    {{
      "action": "create",
      "name": "Component Name",
      "description": "What it does",
      "responsibility": "Single sentence responsibility",
      "files": ["file1.py", "file2.py"],
      "key_files": ["main_file.py"],
      "patterns": ["Factory pattern"],
      "interfaces": ["public_function()"],
      "rules": ["Always call init() first"]
    }},
    {{
      "action": "add_files",
      "component_id": "existing-component-id",
      "files": ["new_file.py"],
      "key_files": [],
      "description_update": null
    }}
  ],

  "new_hotspots": [
    {{
      "description": "What is confusing",
      "location": "file_path.py",
      "why_confusing": "Why an AI would struggle with this",
      "related_files": ["file1.py", "file2.py"]
    }}
  ],

  "resolved_hotspots": [
    {{
      "hotspot_id": "hs-123",
      "resolution": "How this cluster clarifies the confusion"
    }}
  ],

  "architecture_insights": {{
    "new_dependencies": [{{"from": "comp-a", "to": "comp-b"}}],
    "pattern_observations": ["Uses dependency injection"],
    "data_flow": "Description of how data flows through these files"
  }}
}}
"""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def format_file_structure_prompt(
    directory_tree: str,
    file_types: dict[str, int],
) -> str:
    """Format the file structure prompt."""
    file_types_str = "\n".join(
        f"  {ext}: {count} files"
        for ext, count in sorted(file_types.items(), key=lambda x: -x[1])
    )

    return FILE_STRUCTURE_PROMPT.format(
        directory_tree=directory_tree,
        file_types=file_types_str,
    )


def format_prioritize_clusters_prompt(
    file_structure: str,
    clusters: dict[str, list[str]],
    architecture_so_far: str,
) -> str:
    """Format the cluster prioritization prompt."""
    # Format clusters with their files
    clusters_str = ""
    for cluster_id, files in sorted(clusters.items()):
        clusters_str += f"\n### {cluster_id} ({len(files)} files)\n"
        for f in files[:20]:  # Limit to 20 files per cluster for context
            clusters_str += f"  - {f}\n"
        if len(files) > 20:
            clusters_str += f"  ... and {len(files) - 20} more files\n"

    return PRIORITIZE_CLUSTERS_PROMPT.format(
        file_structure=file_structure[:3000] if len(file_structure) > 3000 else file_structure,
        clusters=clusters_str,
        architecture_so_far=architecture_so_far if architecture_so_far else "(no exploration yet)",
    )


def format_select_initial_files_prompt(
    cluster_id: str,
    cluster_files: list[str],
    file_structure: str,
    existing_components: list[dict],
) -> str:
    """Format the initial file selection prompt."""
    files_str = "\n".join(f"  - {f}" for f in cluster_files)

    if existing_components:
        components_str = json.dumps(existing_components, indent=2)
    else:
        components_str = "(no components discovered yet)"

    return SELECT_INITIAL_FILES_PROMPT.format(
        cluster_id=cluster_id,
        cluster_files=files_str,
        file_structure=file_structure[:2000] if len(file_structure) > 2000 else file_structure,
        existing_components=components_str,
    )


def format_wide_read_prompt(
    cluster_id: str,
    file_contents: dict[str, str],
    existing_components: list[dict],
    active_hotspots: list[dict],
    architecture_so_far: str,
) -> str:
    """Format the wide read prompt (128k context)."""
    # Format file contents - allow more content for wide read
    files_str = ""
    for file_path, content in file_contents.items():
        # Allow up to 30k per file for wide read
        if len(content) > 30000:
            content = content[:30000] + "\n... (truncated)"
        files_str += f"\n### {file_path}\n```\n{content}\n```\n"

    if existing_components:
        components_str = json.dumps(existing_components, indent=2)
    else:
        components_str = "(no components discovered yet)"

    if active_hotspots:
        hotspots_str = json.dumps(active_hotspots, indent=2)
    else:
        hotspots_str = "(no active hotspots)"

    return WIDE_READ_PROMPT.format(
        cluster_id=cluster_id,
        file_contents=files_str,
        existing_components=components_str,
        active_hotspots=hotspots_str,
        architecture_so_far=architecture_so_far,
    )


def format_reflection_prompt(
    cluster_id: str,
    learnings_so_far: str,
    files_read: list[str],
    remaining_cluster_files: list[str],
    all_files: list[str],
    open_questions: list[str],
) -> str:
    """Format the reflection prompt."""
    files_read_str = "\n".join(f"  - {f}" for f in files_read)
    remaining_str = "\n".join(f"  - {f}" for f in remaining_cluster_files) if remaining_cluster_files else "(none)"

    # Limit all_files to avoid context overflow
    if len(all_files) > 100:
        all_files_str = "\n".join(f"  - {f}" for f in all_files[:100])
        all_files_str += f"\n  ... and {len(all_files) - 100} more files"
    else:
        all_files_str = "\n".join(f"  - {f}" for f in all_files)

    questions_str = "\n".join(f"  - {q}" for q in open_questions) if open_questions else "(none)"

    return REFLECTION_PROMPT.format(
        cluster_id=cluster_id,
        learnings_so_far=learnings_so_far,
        files_read=files_read_str,
        remaining_cluster_files=remaining_str,
        all_files=all_files_str,
        open_questions=questions_str,
    )


def format_narrow_read_prompt(
    cluster_id: str,
    file_contents: dict[str, str],
    questions: list[str],
    learnings_so_far: str,
) -> str:
    """Format the narrow read prompt (32k context)."""
    # Format file contents - more limited for narrow read
    files_str = ""
    for file_path, content in file_contents.items():
        # Allow up to 10k per file for narrow read
        if len(content) > 10000:
            content = content[:10000] + "\n... (truncated)"
        files_str += f"\n### {file_path}\n```\n{content}\n```\n"

    questions_str = "\n".join(f"  - {q}" for q in questions) if questions else "(none)"

    return NARROW_READ_PROMPT.format(
        cluster_id=cluster_id,
        file_contents=files_str,
        questions=questions_str,
        learnings_so_far=learnings_so_far,
    )


def format_synthesis_prompt(
    cluster_id: str,
    all_files_read: list[str],
    complete_understanding: str,
    key_insights: list[str],
    hotspots_found: list[dict],
    hotspots_resolved: list[dict],
    existing_components: list[dict],
    active_hotspots: list[dict],
) -> str:
    """Format the synthesis prompt."""
    files_str = "\n".join(f"  - {f}" for f in all_files_read)
    insights_str = "\n".join(f"  - {i}" for i in key_insights) if key_insights else "(none)"

    hotspots_found_str = json.dumps(hotspots_found, indent=2) if hotspots_found else "[]"
    hotspots_resolved_str = json.dumps(hotspots_resolved, indent=2) if hotspots_resolved else "[]"

    if existing_components:
        components_str = json.dumps(existing_components, indent=2)
    else:
        components_str = "(no components discovered yet)"

    if active_hotspots:
        active_hotspots_str = json.dumps(active_hotspots, indent=2)
    else:
        active_hotspots_str = "(no active hotspots)"

    return SYNTHESIS_PROMPT.format(
        cluster_id=cluster_id,
        all_files_read=files_str,
        complete_understanding=complete_understanding,
        key_insights=insights_str,
        hotspots_found=hotspots_found_str,
        hotspots_resolved=hotspots_resolved_str,
        existing_components=components_str,
        active_hotspots=active_hotspots_str,
    )


def parse_json_response(content: str) -> dict:
    """Parse JSON from LLM response, handling common issues."""
    import re

    # Strip markdown code blocks if present
    content = content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines)

    # Try to find JSON
    start = content.find("{")
    end = content.rfind("}") + 1
    if start >= 0 and end > start:
        json_str = content[start:end]

        # Try direct parse first
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Clean up common JSON issues from LLM output
        # Remove trailing commas before closing brackets
        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON: {e}")

    raise ValueError("No JSON object found in response")
