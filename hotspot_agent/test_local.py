#!/usr/bin/env python3
"""
Local testing script for Hotspot Agent.

Usage:
    python test_local.py --repo owner/repo --user-id your-user-id

This will:
1. Index the repository
2. Run some test searches
3. Optionally run the agent
4. Save output to hotspot_agent/test_output_<timestamp>.txt
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from datetime import datetime
from io import StringIO

# Add hotspot_agent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

# Load .env from hotspot_agent directory
load_dotenv(Path(__file__).parent / ".env")

# Suppress noisy HTTP logs from httpx and other libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("supabase").setLevel(logging.WARNING)

# Try to import rich for pretty output
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.tree import Tree
    from rich.text import Text
    from rich.style import Style
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Note: Install 'rich' for better output: pip install rich")

# Create console for rich output
console = Console() if RICH_AVAILABLE else None


class OutputCapture:
    """Captures output to both console and a string buffer for file saving."""

    def __init__(self):
        self.buffer = StringIO()
        self.original_stdout = sys.stdout

    def write(self, text):
        self.original_stdout.write(text)
        self.buffer.write(text)

    def flush(self):
        self.original_stdout.flush()

    def get_output(self) -> str:
        return self.buffer.getvalue()

    def save_to_file(self, filepath: Path):
        with open(filepath, "w") as f:
            f.write(self.get_output())
        print(f"\nOutput saved to: {filepath}")


# Global output capturer
output_capture = None


def print_header(title: str):
    """Print a section header."""
    if RICH_AVAILABLE:
        console.print()
        console.print(Panel(title, style="bold cyan", box=box.DOUBLE))
    else:
        print(f"\n{'='*60}")
        print(title)
        print(f"{'='*60}")


def print_subheader(title: str):
    """Print a subsection header."""
    if RICH_AVAILABLE:
        console.print(f"\n[bold yellow]{title}[/bold yellow]")
        console.print("-" * 50)
    else:
        print(f"\n{title}")
        print("-" * 50)


def check_env_vars():
    """Check that required environment variables are set."""
    required = {
        "SUPABASE_URL": os.getenv("SUPABASE_URL"),
        "SUPABASE_SERVICE_KEY": os.getenv("SUPABASE_SERVICE_KEY"),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "GITHUB_TOKEN": os.getenv("GITHUB_TOKEN"),
    }

    missing = [k for k, v in required.items() if not v]

    if missing:
        print("Missing environment variables:")
        for var in missing:
            print(f"  - {var}")
        print("\nPlease set these in hotspot_agent/.env")
        return False

    if RICH_AVAILABLE:
        table = Table(title="Environment Variables", box=box.ROUNDED)
        table.add_column("Variable", style="cyan")
        table.add_column("Status", style="green")
        for key, value in required.items():
            masked = value[:8] + "..." if value else "NOT SET"
            table.add_row(key, masked)
        console.print(table)
    else:
        print("Environment variables:")
        for key, value in required.items():
            masked = value[:8] + "..." if value else "NOT SET"
            print(f"  {key}: {masked}")

    return True


def test_indexing(repo: str, user_id: str, branch: str = "main"):
    """Test indexing a repository."""
    print_header(f"INDEXING: {repo}")

    from hotspot_agent import CodebaseIndexer

    indexer = CodebaseIndexer.from_env()
    result = indexer.index_repository(
        user_id=user_id,
        repo=repo,
        branch=branch,
        reindex=True,  # Always reindex for testing
    )

    if RICH_AVAILABLE:
        table = Table(title="Indexing Result", box=box.ROUNDED)
        table.add_column("Field", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Status", result.status)
        table.add_row("Project ID", result.project_id or "N/A")
        table.add_row("Files", str(result.total_files))
        table.add_row("Chunks", str(result.total_chunks))
        table.add_row("Duration", f"{result.duration_seconds:.1f}s")
        if result.error_message:
            table.add_row("Error", result.error_message)
        console.print(table)
    else:
        print(f"\nResult:")
        print(f"  Status: {result.status}")
        print(f"  Project ID: {result.project_id}")
        print(f"  Files: {result.total_files}")
        print(f"  Chunks: {result.total_chunks}")
        print(f"  Duration: {result.duration_seconds:.1f}s")
        if result.error_message:
            print(f"  Error: {result.error_message}")

    return result.project_id if result.status in ("success", "exists") else None


def test_search(project_id: str):
    """Test search functionality."""
    print_header("TESTING SEARCH")

    from hotspot_agent import SearchTools

    search = SearchTools(project_id)

    # Test semantic search
    print_subheader("1. Semantic Search: 'knowledge graph generation workflow'")
    try:
        results = search.semantic_search("knowledge graph generation workflow", limit=3)
        for i, r in enumerate(results, 1):
            print(f"   {i}. {r.file_path} (lines {r.line_start}-{r.line_end}, score: {r.score:.3f})")
    except Exception as e:
        print(f"   [SKIPPED] Error: {e}")

    # Test keyword search
    print_subheader("2. Keyword Search: 'neo4j'")
    try:
        results = search.keyword_search("neo4j", limit=3)
        for i, r in enumerate(results, 1):
            print(f"   {i}. {r.file_path} (lines {r.line_start}-{r.line_end})")
    except Exception as e:
        print(f"   [SKIPPED] Error: {e}")

    # Test grep
    print_subheader("3. Grep Search: 'class \\w+:'")
    try:
        results = search.grep(r"class \w+:", limit=3)
        for i, r in enumerate(results, 1):
            print(f"   {i}. {r.file_path} (lines {r.line_start}-{r.line_end})")
    except Exception as e:
        print(f"   [SKIPPED] Error: {e}")

    # Test file listing
    print_subheader("4. File List (codegraph/)")
    try:
        files = search.list_files(directory="codegraph/")
        print(f"   Total files in codegraph/: {len(files)}")
        for f in files[:5]:
            print(f"   - {f['file_path']} ({f['language']}, {f['chunk_count']} chunks)")
        if len(files) > 5:
            print(f"   ... and {len(files) - 5} more")
    except Exception as e:
        print(f"   [SKIPPED] Error: {e}")


def print_exploration_results(arch_doc, memory):
    """Print the complete exploration results with rich formatting."""

    # Architecture Overview
    print_header("CODEBASE ARCHITECTURE")

    if RICH_AVAILABLE:
        # Overview panel
        overview_text = f"""[bold]Pattern:[/bold] {arch_doc.architecture_pattern}
[bold]Entry Points:[/bold] {', '.join(arch_doc.entry_points[:5]) if arch_doc.entry_points else 'None identified'}
[bold]Key Patterns:[/bold] {', '.join(arch_doc.key_patterns[:5]) if arch_doc.key_patterns else 'None identified'}"""
        console.print(Panel(overview_text, title="Overview", border_style="cyan"))
    else:
        print(f"\nArchitecture Pattern: {arch_doc.architecture_pattern}")
        print(f"Entry Points: {', '.join(arch_doc.entry_points[:5]) if arch_doc.entry_points else 'None identified'}")
        print(f"Key Patterns: {', '.join(arch_doc.key_patterns[:5]) if arch_doc.key_patterns else 'None identified'}")

    # Components
    print_subheader(f"COMPONENTS ({len(arch_doc.components)} discovered)")

    for comp in arch_doc.components:
        if RICH_AVAILABLE:
            # Component panel
            comp_text = f"""[bold cyan]Responsibility:[/bold cyan] {comp.responsibility}

[bold]Description:[/bold]
{comp.description}

[bold]Key Files:[/bold] {', '.join(comp.key_files) if comp.key_files else 'None specified'}
[bold]Total Files:[/bold] {len(comp.files)}

[bold]Patterns:[/bold] {', '.join(comp.patterns) if comp.patterns else 'None'}
[bold]Interfaces:[/bold] {', '.join(comp.interfaces[:3]) if comp.interfaces else 'None'}
[bold]Rules:[/bold] {', '.join(comp.rules[:3]) if comp.rules else 'None'}"""

            console.print(Panel(comp_text, title=f"[bold green]{comp.name}[/bold green] ({comp.id})", border_style="green"))

            # File list for this component
            if comp.files:
                file_tree = Tree(f"[dim]Files ({len(comp.files)})[/dim]")
                for f in comp.files[:10]:
                    file_tree.add(f"[dim]{f}[/dim]")
                if len(comp.files) > 10:
                    file_tree.add(f"[dim]... and {len(comp.files) - 10} more[/dim]")
                console.print(file_tree)
        else:
            print(f"\n  [{comp.id}] {comp.name}")
            print(f"      Responsibility: {comp.responsibility}")
            print(f"      Description: {comp.description[:200]}...")
            print(f"      Key Files: {', '.join(comp.key_files) if comp.key_files else 'None'}")
            print(f"      Total Files: {len(comp.files)}")
            print(f"      Patterns: {', '.join(comp.patterns) if comp.patterns else 'None'}")
            if comp.files:
                print(f"      Files:")
                for f in comp.files[:5]:
                    print(f"        - {f}")
                if len(comp.files) > 5:
                    print(f"        ... and {len(comp.files) - 5} more")

    # Active Hotspots
    print_subheader(f"ACTIVE HOTSPOTS ({len(arch_doc.active_hotspots)} identified)")

    if not arch_doc.active_hotspots:
        print("  No active hotspots - the codebase is well understood!")
    else:
        for hotspot in arch_doc.active_hotspots:
            if RICH_AVAILABLE:
                hs_text = f"""[bold red]Location:[/bold red] {hotspot.location}

[bold]Why Confusing:[/bold]
{hotspot.why_confusing}

[bold]Related Files:[/bold]
{chr(10).join('  - ' + f for f in hotspot.related_files) if hotspot.related_files else '  None specified'}"""

                console.print(Panel(hs_text, title=f"[bold yellow]{hotspot.description}[/bold yellow] ({hotspot.id})", border_style="red"))
            else:
                print(f"\n  [{hotspot.id}] {hotspot.description}")
                print(f"      Location: {hotspot.location}")
                print(f"      Why Confusing: {hotspot.why_confusing}")
                if hotspot.related_files:
                    print(f"      Related Files:")
                    for f in hotspot.related_files[:5]:
                        print(f"        - {f}")

    # Resolved Hotspots
    if arch_doc.resolved_hotspots:
        print_subheader(f"RESOLVED HOTSPOTS ({len(arch_doc.resolved_hotspots)} resolved)")

        for hotspot in arch_doc.resolved_hotspots:
            if RICH_AVAILABLE:
                hs_text = f"""[bold]Location:[/bold] {hotspot.location}

[bold]Why It Was Confusing:[/bold]
{hotspot.why_confusing}

[bold green]Resolution:[/bold green]
{hotspot.resolution}

[dim]Resolved by cluster: {hotspot.resolved_by_cluster}[/dim]"""

                console.print(Panel(hs_text, title=f"[bold green]{hotspot.description}[/bold green]", border_style="green"))
            else:
                print(f"\n  [{hotspot.id}] {hotspot.description}")
                print(f"      Location: {hotspot.location}")
                print(f"      Resolution: {hotspot.resolution}")

    # Learnings
    if arch_doc.learnings:
        print_subheader(f"KEY LEARNINGS ({len(arch_doc.learnings)} insights)")

        if RICH_AVAILABLE:
            learning_tree = Tree("[bold]Accumulated Knowledge[/bold]")
            for i, learning in enumerate(arch_doc.learnings, 1):
                learning_tree.add(f"[dim]{i}.[/dim] {learning[:150]}{'...' if len(learning) > 150 else ''}")
            console.print(learning_tree)
        else:
            for i, learning in enumerate(arch_doc.learnings, 1):
                print(f"  {i}. {learning[:150]}{'...' if len(learning) > 150 else ''}")

    # Clusters explored
    if memory and memory.memory:
        arch = memory.memory.architecture
        print_subheader(f"EXPLORATION COVERAGE")

        if RICH_AVAILABLE:
            coverage_table = Table(box=box.ROUNDED)
            coverage_table.add_column("Metric", style="cyan")
            coverage_table.add_column("Value", style="green")
            coverage_table.add_row("Clusters Explored", str(len(arch.explored_clusters)))
            coverage_table.add_row("Clusters Remaining", str(len(arch.unexplored_clusters)))
            coverage_table.add_row("Total Files", str(memory.memory.file_count))
            coverage_table.add_row("Components", str(len(arch.components)))
            coverage_table.add_row("Active Hotspots", str(len(arch.active_hotspots)))
            coverage_table.add_row("Resolved Hotspots", str(len(arch.resolved_hotspots)))
            coverage_table.add_row("Learnings", str(len(arch.learnings)))
            console.print(coverage_table)

            # Show explored clusters
            if arch.explored_clusters:
                console.print("\n[bold]Explored Clusters:[/bold]")
                for cluster_id in arch.explored_clusters:
                    files = memory.get_cluster_files(cluster_id)
                    console.print(f"  [green]{cluster_id}[/green]: {len(files)} files")
        else:
            print(f"  Clusters Explored: {len(arch.explored_clusters)}")
            print(f"  Clusters Remaining: {len(arch.unexplored_clusters)}")
            print(f"  Total Files: {memory.memory.file_count}")


def test_agent(project_id: str, max_clusters: int = None, goal_type: str = "rules"):
    """Test the exploration agent."""
    print_header("TESTING EXPLORATION AGENT")

    # Check for Anthropic key
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("\nSkipping agent test - ANTHROPIC_API_KEY not set")
        return

    from hotspot_agent.agent import ExplorationAgent, run_exploration
    from hotspot_agent.agent.memory import MemoryManager
    from hotspot_agent.core.config import HotspotConfig

    if RICH_AVAILABLE:
        console.print(f"[bold]Project ID:[/bold] {project_id}")
        console.print(f"[bold]Max clusters:[/bold] {max_clusters or 'all'}")
        console.print()
    else:
        print(f"\nProject ID: {project_id}")
        print(f"Max clusters to explore: {max_clusters or 'all'}")
        print()

    # Set up custom logging for the agent (using our logger, not httpx)
    agent_logger = logging.getLogger("hotspot_agent.agent.agent")
    agent_logger.setLevel(logging.INFO)

    # Create a custom handler for rich output
    class RichLogHandler(logging.Handler):
        def emit(self, record):
            try:
                msg = self.format(record)
                if RICH_AVAILABLE:
                    # Color-code based on log level and content
                    if "Exploring cluster" in msg:
                        console.print(f"[bold blue]{msg}[/bold blue]")
                    elif "Component created" in msg:
                        console.print(f"[green]{msg}[/green]")
                    elif "Hotspot" in msg:
                        console.print(f"[yellow]{msg}[/yellow]")
                    elif "Cluster" in msg and "complete" in msg:
                        console.print(f"[bold green]{msg}[/bold green]")
                    elif "Prioritizing" in msg or "Skipping" in msg:
                        console.print(f"[cyan]{msg}[/cyan]")
                    elif "error" in msg.lower() or "failed" in msg.lower():
                        console.print(f"[red]{msg}[/red]")
                    else:
                        console.print(f"[dim]{msg}[/dim]")
                else:
                    print(msg)
            except Exception:
                self.handleError(record)

    # Remove default handlers and add rich handler
    agent_logger.handlers = []
    agent_logger.addHandler(RichLogHandler())
    agent_logger.propagate = False

    # Also configure the memory logger
    memory_logger = logging.getLogger("hotspot_agent.agent.memory")
    memory_logger.setLevel(logging.INFO)
    memory_logger.handlers = []
    memory_logger.addHandler(RichLogHandler())
    memory_logger.propagate = False

    # Configure the exploration logger
    exploration_logger = logging.getLogger("hotspot_agent.agent.exploration")
    exploration_logger.setLevel(logging.INFO)
    exploration_logger.handlers = []
    exploration_logger.addHandler(RichLogHandler())
    exploration_logger.propagate = False

    # Create agent directly to access the architecture document
    config = HotspotConfig.from_env()
    agent = ExplorationAgent(
        project_id=project_id,
        config=config,
    )

    # Run exploration
    arch_doc, result = agent.explore(
        max_clusters=max_clusters,
        timeout_minutes=60,
    )

    # Print summary stats
    print_header("EXPLORATION SUMMARY")

    if RICH_AVAILABLE:
        summary_table = Table(title="Exploration Results", box=box.DOUBLE)
        summary_table.add_column("Metric", style="cyan", justify="left")
        summary_table.add_column("Value", style="green", justify="right")

        summary_table.add_row("Status", result.status.upper())
        summary_table.add_row("Clusters Explored", f"{result.clusters_explored}/{result.total_clusters}")
        summary_table.add_row("Components Found", str(result.components_found))
        summary_table.add_row("Active Hotspots", str(result.active_hotspots))
        summary_table.add_row("Resolved Hotspots", str(result.resolved_hotspots))
        summary_table.add_row("Learnings", str(result.learnings))
        summary_table.add_row("Duration", f"{result.duration_seconds:.1f}s")

        console.print(summary_table)
    else:
        print(f"\nStatus: {result.status}")
        print(f"Clusters explored: {result.clusters_explored}/{result.total_clusters}")
        print(f"Components found: {result.components_found}")
        print(f"Active hotspots: {result.active_hotspots}")
        print(f"Resolved hotspots: {result.resolved_hotspots}")
        print(f"Learnings: {result.learnings}")
        print(f"Duration: {result.duration_seconds:.1f}s")

    if result.error_message:
        print(f"\nError: {result.error_message}")

    # Print complete exploration results
    print_exploration_results(arch_doc, agent.memory)


def main():
    global output_capture

    parser = argparse.ArgumentParser(description="Test Hotspot Agent locally")
    parser.add_argument("--repo", required=True, help="GitHub repo (owner/repo)")
    parser.add_argument("--user-id", required=True, help="User ID for indexing")
    parser.add_argument("--branch", default="main", help="Branch to index")
    parser.add_argument("--skip-index", action="store_true", help="Skip indexing, use existing project")
    parser.add_argument("--project-id", help="Existing project ID (with --skip-index)")
    parser.add_argument("--run-agent", action="store_true", help="Also run the agent")
    parser.add_argument("--max-clusters", type=int, default=None, help="Max clusters to explore (default: all)")
    parser.add_argument("--goal-type", default="rules", choices=["rules", "documentation", "architecture", "security"], help="Agent goal type")
    parser.add_argument("--output", "-o", help="Output file path (default: auto-generated with timestamp)")

    args = parser.parse_args()

    # Set up output capture
    output_capture = OutputCapture()
    sys.stdout = output_capture

    # Determine output file path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    repo_name = args.repo.replace("/", "_")
    default_output = Path(__file__).parent / f"test_output_{repo_name}_{timestamp}.txt"
    output_file = Path(args.output) if args.output else default_output

    print_header("HOTSPOT AGENT LOCAL TEST")

    if RICH_AVAILABLE:
        info_table = Table(box=box.ROUNDED)
        info_table.add_column("Field", style="cyan")
        info_table.add_column("Value", style="green")
        info_table.add_row("Timestamp", datetime.now().isoformat())
        info_table.add_row("Repository", args.repo)
        info_table.add_row("Output file", str(output_file))
        console.print(info_table)
    else:
        print(f"Timestamp: {datetime.now().isoformat()}")
        print(f"Repository: {args.repo}")
        print(f"Output file: {output_file}")

    # Check environment
    if not check_env_vars():
        output_capture.save_to_file(output_file)
        sys.exit(1)

    # Index repository
    if args.skip_index:
        if not args.project_id:
            print("\nError: --project-id required with --skip-index")
            output_capture.save_to_file(output_file)
            sys.exit(1)
        project_id = args.project_id
    else:
        project_id = test_indexing(args.repo, args.user_id, args.branch)
        if not project_id:
            print("\nIndexing failed!")
            output_capture.save_to_file(output_file)
            sys.exit(1)

    # Test search
    test_search(project_id)

    # Test agent
    if args.run_agent:
        test_agent(project_id, args.max_clusters, args.goal_type)

    print_header("TEST COMPLETE")

    if RICH_AVAILABLE:
        console.print(f"\n[bold]Project ID:[/bold] {project_id}")
        console.print("\n[bold]To run the agent manually:[/bold]")
        console.print(f"  [cyan]python -m hotspot_agent.cli.agent_cli {project_id} --goal-type rules[/cyan]")
        console.print("\n[bold]To run the MCP server:[/bold]")
        console.print(f"  [cyan]python -m hotspot_agent.mcp_server --project-id {project_id}[/cyan]")
    else:
        print(f"\nProject ID: {project_id}")
        print("\nTo run the agent manually:")
        print(f"  python -m hotspot_agent.cli.agent_cli {project_id} --goal-type rules")
        print("\nTo run the MCP server:")
        print(f"  python -m hotspot_agent.mcp_server --project-id {project_id}")

    # Save output to file
    output_capture.save_to_file(output_file)


if __name__ == "__main__":
    main()
