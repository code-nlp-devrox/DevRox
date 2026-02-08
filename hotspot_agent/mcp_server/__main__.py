#!/usr/bin/env python3
"""
Run the Hotspot Agent MCP Server.

Usage:
    python -m hotspot_agent.mcp_server
    python -m hotspot_agent.mcp_server --project-id <uuid>
"""

import argparse
import asyncio
import logging
import os
import sys

from dotenv import load_dotenv


def main():
    # Load environment variables
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run the Hotspot Agent MCP Server"
    )
    parser.add_argument(
        "--project-id",
        help="Default project UUID",
        default=os.getenv("HOTSPOT_PROJECT_ID"),
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stderr,  # MCP uses stdout for communication
    )

    logger = logging.getLogger(__name__)
    logger.info("Starting Hotspot Agent MCP Server")

    if args.project_id:
        logger.info(f"Default project ID: {args.project_id}")

    # Import here to avoid import errors if deps missing
    from hotspot_agent.mcp_server import run_server

    # Run the server
    try:
        asyncio.run(run_server(project_id=args.project_id))
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
