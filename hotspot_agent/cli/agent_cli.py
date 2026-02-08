"""
CLI for running the Hotspot exploration agent.

Usage:
    python -m hotspot_agent.cli.agent_cli <project-id> --goal "Find coding patterns"
"""

import argparse
import logging
import sys

from hotspot_agent.agent import (
    HotspotAgent,
    AgentResult,
    run_agent_sync,
    get_goal_template,
)


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run the Hotspot exploration agent on an indexed project"
    )
    parser.add_argument(
        "project_id",
        help="Project UUID (from indexing)",
    )
    parser.add_argument(
        "--goal",
        help="Custom exploration goal (or use --goal-type for predefined goals)",
    )
    parser.add_argument(
        "--goal-type",
        choices=["documentation", "rules", "architecture", "security"],
        help="Use a predefined goal template",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=50,
        help="Maximum iterations (default: 50)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Timeout in minutes (default: 60)",
    )
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-20250514",
        help="Claude model to use",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from saved state",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger(__name__)

    # Determine goal
    if args.goal:
        goal = args.goal
    elif args.goal_type:
        goal = get_goal_template(args.goal_type)
    else:
        parser.error("Either --goal or --goal-type is required")
        return

    logger.info(f"Running agent on project: {args.project_id}")
    logger.info(f"Goal: {goal[:100]}...")

    try:
        result: AgentResult = run_agent_sync(
            project_id=args.project_id,
            goal=goal,
            max_iterations=args.max_iterations,
            timeout_minutes=args.timeout,
            model=args.model,
        )

        print(f"\nAgent completed with status: {result.status}")
        print(f"  Iterations: {result.iterations}")
        print(f"  Files explored: {result.files_explored}")
        print(f"  Rules discovered: {result.rules_found}")
        print(f"  Questions raised: {result.questions_raised}")
        print(f"  Duration: {result.duration_seconds:.1f}s")

        if result.error_message:
            print(f"\nError: {result.error_message}")

        if result.status == "complete" and result.final_understanding:
            print(f"\nFinal understanding keys: {list(result.final_understanding.keys())}")

    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Agent failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
