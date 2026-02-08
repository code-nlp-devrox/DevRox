#!/usr/bin/env python3
"""run_hi_docs_summary.py

Run the **high-level documentation workflow** (`hi_docs_workflow.py`) locally and
PRINT the resulting markdown summary without triggering the follow-up topicwise
ECS task.  The script relies on credentials present in a local `.env` file or
shell environment (Neo4j, Pinecone, LLM keys).

Usage (from repository root):
    $ python scripts/run_hi_docs_summary.py [--provider anthropic|openai|google] \
                                            [--description "Repo description"]

Notes
-----
• The downstream *topicwise documentation* trigger is skipped simply by
  unsetting `REPO_NAME` and `REPO_OWNER` for the script's process, because
  `_trigger_topicwise_documentation` in `DocumentationWorkflow` returns early
  when those variables are empty.
• The script prints the generated markdown (`enhanced_markdown` if present,
  otherwise the plain `final_summary`) to stdout.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------------------
# Ensure project root on PYTHONPATH so we can `import codegraph.*`
# --------------------------------------------------------------------------------------
sys.path.append("/Users/arjungathwala/DevRox/DevRox")

# Load variables from .env (do NOT override existing shell vars)
load_dotenv(override=False)

# --------------------------------------------------------------------------------------
# CLI arguments
# --------------------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Run high-level documentation summary only")
parser.add_argument("--provider", choices=["anthropic", "openai", "google"], help="LLM provider to use")
parser.add_argument("--description", help="Repository description to feed into the workflow")
args = parser.parse_args()

# --------------------------------------------------------------------------------------
# Skip topicwise documentation by clearing the repo identifiers for this process
# --------------------------------------------------------------------------------------
os.environ.pop("REPO_NAME", None)
os.environ.pop("REPO_OWNER", None)

# --------------------------------------------------------------------------------------
# Import *after* PYTHONPATH adjustment and env var tweaks
# --------------------------------------------------------------------------------------
from codegraph.hi_docs.hi_docs_workflow import DocumentationWorkflow  # noqa: E402


def main() -> None:
    workflow = DocumentationWorkflow(
        repo_description=args.description or os.getenv("REPO_DESCRIPTION", ""),
        provider=args.provider,
    )

    final_state = workflow.run()

    # Prefer enhanced markdown (has relationships injected) otherwise fall back
    md = final_state.get("enhanced_markdown") or final_state.get("final_summary")
    if not md:
        sys.stderr.write("\n[run_hi_docs_summary] Workflow completed but no markdown was produced.\n")
        return

    print("\n" + "=" * 100)
    print("HIGH-LEVEL DOCUMENTATION SUMMARY\n")
    print(md)
    print("\n" + "=" * 100)


if __name__ == "__main__":
    main() 