"""
Rich Console Output for Hotspot Agent.

Provides real-time progress display with:
- Phase tracking
- Action execution status
- Rule discovery notifications
- Final summary
"""

import time
from typing import Optional, TYPE_CHECKING

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

if TYPE_CHECKING:
    from hotspot_agent.agent.agent import AgentResult


class AgentConsole:
    """
    Rich console output for agent progress.

    Falls back to basic print statements if rich is not available.
    """

    def __init__(self, verbose: bool = False):
        """
        Initialize console.

        Args:
            verbose: Whether to show detailed output
        """
        self.verbose = verbose
        self.start_time = time.time()

        # State tracking
        self.current_phase = "overview"
        self.current_action = ""
        self.iteration = 0
        self.files_explored = 0
        self.rules_found = 0
        self.questions_raised = 0

        # Rich console if available
        if RICH_AVAILABLE:
            self.console = Console()
        else:
            self.console = None

    def _print(self, message: str, style: str = "") -> None:
        """Print message with optional style."""
        if self.console and RICH_AVAILABLE:
            self.console.print(message, style=style)
        else:
            print(message)

    def print_header(self, goal: str) -> None:
        """Print agent start header."""
        if RICH_AVAILABLE and self.console:
            self.console.print()
            self.console.rule("[bold blue]Hotspot Agent Starting[/bold blue]")
            self.console.print(f"[cyan]Goal:[/cyan] {goal[:100]}...")
            self.console.print()
        else:
            print("\n" + "=" * 60)
            print("HOTSPOT AGENT STARTING")
            print("=" * 60)
            print(f"Goal: {goal[:100]}...")
            print()

    def print_phase_change(self, old_phase: str, new_phase: str) -> None:
        """Print phase transition."""
        if RICH_AVAILABLE and self.console:
            self.console.print()
            self.console.rule(f"[bold green]Phase Change: {old_phase.upper()} -> {new_phase.upper()}[/bold green]")
            self.console.print()
        else:
            print()
            print(f"{'=' * 20} PHASE: {new_phase.upper()} {'=' * 20}")
            print()

        self.current_phase = new_phase

    def print_action(self, action_name: str, params: dict, success: bool, duration_ms: float = 0) -> None:
        """Print action execution result."""
        # Format parameters (truncate long values)
        param_items = []
        for k, v in list(params.items())[:3]:
            v_str = str(v)[:30]
            if len(str(v)) > 30:
                v_str += "..."
            param_items.append(f"{k}={v_str}")
        param_str = ", ".join(param_items)

        if RICH_AVAILABLE and self.console:
            status = "[green]OK[/green]" if success else "[red]FAIL[/red]"
            duration_str = f" [{duration_ms:.0f}ms]" if duration_ms > 0 else ""
            self.console.print(f"  {status} [cyan]{action_name}[/cyan]({param_str}){duration_str}")
        else:
            status = "OK" if success else "FAIL"
            print(f"  [{status}] {action_name}({param_str})")

    def print_thinking(self) -> None:
        """Print thinking indicator."""
        if self.verbose:
            if RICH_AVAILABLE and self.console:
                self.console.print("  [dim]Thinking...[/dim]")
            else:
                print("  Thinking...")

    def print_learning(self) -> None:
        """Print learning indicator."""
        if self.verbose:
            if RICH_AVAILABLE and self.console:
                self.console.print("  [dim]Learning from result...[/dim]")
            else:
                print("  Learning from result...")

    def print_action_decision(self, action_name: str, params: dict, reasoning: str = "") -> None:
        """Print what action the agent decided to take."""
        if self.verbose:
            # Format key params
            param_summary = ", ".join(f"{k}={str(v)[:25]}" for k, v in list(params.items())[:2])
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold cyan]DECIDED:[/bold cyan] {action_name}({param_summary})")
                if reasoning:
                    self.console.print(f"    [dim]{reasoning[:100]}[/dim]")
            else:
                print(f"  DECIDED: {action_name}({param_summary})")
                if reasoning:
                    print(f"    {reasoning[:100]}")

    def print_findings_extracted(self, findings: list[str], file_path: str = "") -> None:
        """Print key findings extracted from a file."""
        if self.verbose and findings:
            source = f" from {file_path}" if file_path else ""
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold magenta]FINDINGS{source}:[/bold magenta]")
                for finding in findings[:5]:  # Show max 5
                    self.console.print(f"    - {finding[:80]}")
            else:
                print(f"  FINDINGS{source}:")
                for finding in findings[:5]:
                    print(f"    - {finding[:80]}")

    def print_patterns_tracked(self, patterns: list[dict]) -> None:
        """Print patterns being tracked with evidence counts."""
        if self.verbose and patterns:
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold yellow]PATTERNS TRACKING:[/bold yellow]")
                for p in patterns[:5]:  # Show top 5
                    self.console.print(
                        f"    - {p['pattern']}: {p['evidence_count']} evidence in {len(p['files'])} files"
                    )
            else:
                print("  PATTERNS TRACKING:")
                for p in patterns[:5]:
                    print(f"    - {p['pattern']}: {p['evidence_count']} evidence in {len(p['files'])} files")

    def print_queue_update(self, added_items: list[str], total_queue_size: int) -> None:
        """Print items added to exploration queue."""
        if self.verbose and added_items:
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold blue]QUEUE +{len(added_items)}[/bold blue] (total: {total_queue_size})")
                for item in added_items[:3]:  # Show max 3
                    self.console.print(f"    + {item[:60]}")
                if len(added_items) > 3:
                    self.console.print(f"    ... and {len(added_items) - 3} more")
            else:
                print(f"  QUEUE +{len(added_items)} (total: {total_queue_size})")
                for item in added_items[:3]:
                    print(f"    + {item[:60]}")

    def print_memory_summary(self, iteration: int, files_count: int, findings_count: int, patterns_count: int) -> None:
        """Print memory state summary."""
        if self.verbose:
            if RICH_AVAILABLE and self.console:
                self.console.print(
                    f"  [dim]Memory: iter={iteration}, files={files_count}, "
                    f"findings={findings_count}, patterns={patterns_count}[/dim]"
                )
            else:
                print(f"  Memory: iter={iteration}, files={files_count}, findings={findings_count}, patterns={patterns_count}")

    def print_full_memory_state(self, memory) -> None:
        """Print complete memory state for debugging (hierarchical view)."""
        if self.verbose:
            print("\n" + "=" * 60)
            print("MEMORY STATE DUMP")
            print("=" * 60)
            print(f"Iteration: {memory.iteration}")
            print(f"Files explored: {len(memory.files_explored)}")

            # Count totals
            total_subs = 0
            total_hotspots = 0
            for comp in memory.components.values():
                total_hotspots += len(comp.get("hotspots", []))
                for sub in comp.get("sub_components", {}).values():
                    total_subs += 1
                    total_hotspots += len(sub.get("hotspots", []))

            print(f"\n--- COMPONENT HIERARCHY ({len(memory.components)} components, {total_subs} sub-components) ---")
            if memory.components:
                for name, comp in list(memory.components.items())[:10]:
                    status = comp.get("status", "?")
                    desc = comp.get("description", "")[:40]
                    hs_count = len(comp.get("hotspots", []))
                    file_count = len(comp.get("files", []))
                    status_icon = {"discovered": "⬜", "mapping": "🔄", "mapped": "📦", "explored": "✅"}.get(status, "?")
                    print(f"  {status_icon} {name}: {desc} [{file_count} files, {hs_count} hotspots]")

                    # Show sub-components
                    for sub_name, sub in comp.get("sub_components", {}).items():
                        sub_status = sub.get("status", "?")
                        sub_desc = sub.get("description", "")[:30]
                        sub_hs = len(sub.get("hotspots", []))
                        sub_files = len(sub.get("files", []))
                        sub_icon = {"discovered": "⬜", "exploring": "🔄", "explored": "✅"}.get(sub_status, "?")
                        print(f"    {sub_icon} {sub_name}: {sub_desc} [{sub_files} files, {sub_hs} hotspots]")
            else:
                print("  (none yet - discover from file tree)")

            print(f"\n--- TOTAL HOTSPOTS ({total_hotspots}) ---")
            all_hotspots = memory.get_all_hotspots()
            for hs in all_hotspots[:5]:
                imp = hs.get("importance", "?")
                comp = hs.get("component", "?")
                desc = hs.get("description", "")[:50]
                print(f"  [{imp.upper()}] {comp}: {desc}")

            print(f"\n--- ARCHITECTURE NOTES ({len(memory.architecture_notes)}) ---")
            for note in memory.architecture_notes[-5:]:
                print(f"  - {note[:70]}")

            print(f"\n--- KEY TERMS ({len(memory.key_terms)}) ---")
            if memory.key_terms:
                print(f"  {', '.join(memory.key_terms[-15:])}")

            print(f"\n--- EXPLORATION QUEUE ({len(memory.queue)} items) ---")
            for item in memory.queue[:5]:
                print(f"  - {item[:60]}")

            print("=" * 60 + "\n")

    def print_llm_thinking(self, phase: str, action_name: str, reasoning: str = "") -> None:
        """Print LLM thinking/reasoning for transparency."""
        if self.verbose:
            print(f"\n  [LLM THINKING - Phase: {phase.upper()}]")
            print(f"  Selected action: {action_name}")
            if reasoning:
                # Truncate very long reasoning
                if len(reasoning) > 500:
                    reasoning = reasoning[:500] + "..."
                print(f"  Reasoning: {reasoning}")

    def print_learning_insights(self, insights: dict) -> None:
        """Print what the LLM learned from the action."""
        if self.verbose:
            print("\n  [LEARNING INSIGHTS]")

            if insights.get("new_understanding"):
                print("  New understanding:")
                for k, v in list(insights["new_understanding"].items())[:5]:
                    print(f"    - {k}: {str(v)[:60]}")

            if insights.get("key_findings"):
                print(f"  Key findings ({len(insights['key_findings'])}):")
                for f in insights["key_findings"][:5]:
                    print(f"    - {f[:70]}")

            if insights.get("patterns_found"):
                print(f"  Patterns found ({len(insights['patterns_found'])}):")
                for p in insights["patterns_found"][:5]:
                    if isinstance(p, dict):
                        print(f"    - {p.get('pattern', 'unknown')}")

            if insights.get("explore_next"):
                print(f"  Suggested next ({len(insights['explore_next'])}):")
                for e in insights["explore_next"][:5]:
                    print(f"    - {e[:60]}")

            if insights.get("key_terms_discovered"):
                print(f"  Key terms discovered ({len(insights['key_terms_discovered'])}):")
                print(f"    {', '.join(insights['key_terms_discovered'][:10])}")

    def print_key_terms_discovered(self, terms: list[str]) -> None:
        """Print key terms discovered for codebase-specific search queries."""
        if self.verbose and terms:
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold green]KEY TERMS:[/bold green] {', '.join(terms[:8])}")
                if len(terms) > 8:
                    self.console.print(f"    ... and {len(terms) - 8} more")
            else:
                print(f"  KEY TERMS: {', '.join(terms[:8])}")
                if len(terms) > 8:
                    print(f"    ... and {len(terms) - 8} more")

    def print_components_discovered(self, components: list[dict]) -> None:
        """Print components that were discovered."""
        if self.verbose and components:
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold cyan]COMPONENTS DISCOVERED ({len(components)}):[/bold cyan]")
                for comp in components[:5]:
                    name = comp.get("name", "unknown")
                    path = comp.get("path", "")
                    desc = comp.get("description", "")[:50]
                    self.console.print(f"    [cyan]{name}[/cyan] ({path}): {desc}")
            else:
                print(f"  COMPONENTS DISCOVERED ({len(components)}):")
                for comp in components[:5]:
                    name = comp.get("name", "unknown")
                    path = comp.get("path", "")
                    desc = comp.get("description", "")[:50]
                    print(f"    {name} ({path}): {desc}")

    def print_component_updates(self, updates: dict[str, dict]) -> None:
        """Print component updates."""
        if self.verbose and updates:
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold blue]COMPONENT UPDATES ({len(updates)}):[/bold blue]")
                for name, data in list(updates.items())[:3]:
                    key_files = data.get("key_files", [])
                    understanding = data.get("understanding", "")[:50]
                    self.console.print(f"    [blue]{name}:[/blue] {len(key_files)} key files")
                    if understanding:
                        self.console.print(f"      → {understanding}")
            else:
                print(f"  COMPONENT UPDATES ({len(updates)}):")
                for name, data in list(updates.items())[:3]:
                    key_files = data.get("key_files", [])
                    print(f"    {name}: {len(key_files)} key files")

    def print_hotspots_found(self, hotspots: list[dict]) -> None:
        """Print hotspots (AI confusion points) found."""
        if self.verbose and hotspots:
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold red]HOTSPOTS FOUND ({len(hotspots)}):[/bold red]")
                for hs in hotspots[:3]:
                    importance = hs.get("importance", "medium")
                    component = hs.get("component", "unknown")
                    desc = hs.get("description", "")[:50]
                    color = {"high": "red", "medium": "yellow", "low": "dim"}.get(importance, "yellow")
                    self.console.print(f"    [{color}][{importance.upper()}][/{color}] {component}: {desc}")
            else:
                print(f"  HOTSPOTS FOUND ({len(hotspots)}):")
                for hs in hotspots[:3]:
                    importance = hs.get("importance", "medium")
                    component = hs.get("component", "unknown")
                    desc = hs.get("description", "")[:50]
                    print(f"    [{importance.upper()}] {component}: {desc}")

    def print_architecture_notes(self, notes: list[str]) -> None:
        """Print architecture notes discovered."""
        if self.verbose and notes:
            if RICH_AVAILABLE and self.console:
                self.console.print(f"  [bold blue]ARCHITECTURE NOTES:[/bold blue]")
                for note in notes[:3]:
                    self.console.print(f"    - {note[:70]}")
            else:
                print(f"  ARCHITECTURE NOTES:")
                for note in notes[:3]:
                    print(f"    - {note[:70]}")

    def print_rule_discovered(self, title: str, confidence: float, action: str) -> None:
        """
        Print rule discovery notification.

        Args:
            title: Rule title
            confidence: Confidence score
            action: What happened (save_rule, save_question, discard)
        """
        if RICH_AVAILABLE and self.console:
            if action == "save_rule":
                self.console.print(f"  [bold green]RULE[/bold green] [{confidence:.2f}] {title}")
                self.rules_found += 1
            elif action == "save_question":
                self.console.print(f"  [bold yellow]QUESTION[/bold yellow] [{confidence:.2f}] {title}")
                self.questions_raised += 1
            elif action == "needs_evidence":
                self.console.print(f"  [dim]Needs more evidence[/dim] [{confidence:.2f}] {title}")
            else:
                if self.verbose:
                    self.console.print(f"  [dim]Discarded[/dim] [{confidence:.2f}] {title}")
        else:
            if action == "save_rule":
                print(f"  [RULE] ({confidence:.2f}) {title}")
                self.rules_found += 1
            elif action == "save_question":
                print(f"  [QUESTION] ({confidence:.2f}) {title}")
                self.questions_raised += 1

    def print_progress(self, iteration: int, files: int, phase: str) -> None:
        """Print progress update (every N iterations)."""
        elapsed = time.time() - self.start_time
        self.iteration = iteration
        self.files_explored = files
        self.current_phase = phase

        if RICH_AVAILABLE and self.console:
            self.console.print(
                f"  [dim]Progress: iteration {iteration}, {files} files, "
                f"phase={phase}, {elapsed:.0f}s elapsed[/dim]"
            )
        else:
            print(f"  Progress: iteration {iteration}, {files} files, phase={phase}, {elapsed:.0f}s elapsed")

    def print_error(self, message: str) -> None:
        """Print error message."""
        if RICH_AVAILABLE and self.console:
            self.console.print(f"[bold red]Error:[/bold red] {message}")
        else:
            print(f"ERROR: {message}")

    def print_warning(self, message: str) -> None:
        """Print warning message."""
        if RICH_AVAILABLE and self.console:
            self.console.print(f"[yellow]Warning:[/yellow] {message}")
        else:
            print(f"WARNING: {message}")

    def print_info(self, message: str) -> None:
        """Print info message."""
        if RICH_AVAILABLE and self.console:
            self.console.print(f"  [cyan]Info:[/cyan] {message}")
        else:
            print(f"  INFO: {message}")

    def print_summary(self, result: "AgentResult") -> None:
        """Print final summary."""
        if RICH_AVAILABLE and self.console:
            self.console.print()
            self.console.rule("[bold green]Exploration Complete[/bold green]")
            self.console.print()

            # Summary table
            table = Table(title="Summary", box=box.ROUNDED)
            table.add_column("Metric", style="cyan")
            table.add_column("Value", justify="right")

            table.add_row("Status", self._status_style(result.status))
            table.add_row("Total Iterations", str(result.iterations))
            table.add_row("Files Explored", str(result.files_explored))
            table.add_row("Rules Discovered", f"[green]{result.rules_found}[/green]")
            table.add_row("Questions Raised", f"[yellow]{result.questions_raised}[/yellow]")
            table.add_row("Duration", f"{result.duration_seconds:.1f}s")

            self.console.print(table)

            # Key findings
            if result.final_understanding:
                self.console.print()
                self.console.print("[bold]Key Understanding:[/bold]")
                for key, value in list(result.final_understanding.items())[:5]:
                    if key not in ("goal", "exploration_state"):
                        value_str = str(value)[:100]
                        if len(str(value)) > 100:
                            value_str += "..."
                        self.console.print(f"  [cyan]{key}:[/cyan] {value_str}")

            # Error if any
            if result.error_message:
                self.console.print()
                self.console.print(f"[bold red]Error:[/bold red] {result.error_message}")

            self.console.print()
        else:
            print()
            print("=" * 60)
            print("EXPLORATION COMPLETE")
            print("=" * 60)
            print(f"Status: {result.status}")
            print(f"Iterations: {result.iterations}")
            print(f"Files Explored: {result.files_explored}")
            print(f"Rules Found: {result.rules_found}")
            print(f"Questions Raised: {result.questions_raised}")
            print(f"Duration: {result.duration_seconds:.1f}s")
            if result.error_message:
                print(f"Error: {result.error_message}")
            print()

    def _status_style(self, status: str) -> str:
        """Get styled status string."""
        if not RICH_AVAILABLE:
            return status

        styles = {
            "complete": "[bold green]complete[/bold green]",
            "timeout": "[yellow]timeout[/yellow]",
            "max_iterations": "[yellow]max_iterations[/yellow]",
            "error": "[bold red]error[/bold red]",
        }
        return styles.get(status, status)

    def update(
        self,
        phase: Optional[str] = None,
        iteration: Optional[int] = None,
        files: Optional[int] = None,
        rules: Optional[int] = None,
        questions: Optional[int] = None,
    ) -> None:
        """Update internal state (for tracking without printing)."""
        if phase is not None:
            old_phase = self.current_phase
            if phase != old_phase:
                self.print_phase_change(old_phase, phase)
            self.current_phase = phase
        if iteration is not None:
            self.iteration = iteration
        if files is not None:
            self.files_explored = files
        if rules is not None:
            self.rules_found = rules
        if questions is not None:
            self.questions_raised = questions


class SimpleConsole(AgentConsole):
    """Minimal console output without rich formatting."""

    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        self.console = None  # Force non-rich mode
