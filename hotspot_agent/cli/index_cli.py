"""
CLI for indexing GitHub repositories.

Usage:
    python -m hotspot_agent.cli.index_cli owner/repo --user-id user123
"""

import argparse
import logging
import sys

from hotspot_agent.indexer import CodebaseIndexer, IndexingResult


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
        description="Index a GitHub repository for Hotspot Agent"
    )
    parser.add_argument(
        "repo",
        help="Repository in format 'owner/repo'",
    )
    parser.add_argument(
        "--user-id",
        required=True,
        help="User identifier for this indexing operation",
    )
    parser.add_argument(
        "--branch",
        default="main",
        help="Branch to index (default: main)",
    )
    parser.add_argument(
        "--token",
        help="GitHub token (uses GITHUB_TOKEN env var if not provided)",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Re-index even if already indexed",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger(__name__)
    logger.info(f"Indexing repository: {args.repo}")

    try:
        indexer = CodebaseIndexer.from_env()
        result: IndexingResult = indexer.index_repository(
            user_id=args.user_id,
            repo=args.repo,
            branch=args.branch,
            github_token=args.token,
            reindex=args.reindex,
        )

        if result.status == "success":
            print(f"\nIndexing complete!")
            print(f"  Project ID: {result.project_id}")
            print(f"  Files indexed: {result.total_files}")
            print(f"  Chunks created: {result.total_chunks}")
            print(f"  Duration: {result.duration_seconds:.1f}s")
        elif result.status == "exists":
            print(f"\nRepository already indexed (use --reindex to re-index)")
            print(f"  Project ID: {result.project_id}")
            print(f"  Files: {result.total_files}")
            print(f"  Chunks: {result.total_chunks}")
        else:
            print(f"\nIndexing failed: {result.error_message}")
            sys.exit(1)

    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Indexing failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
