#!/usr/bin/env python3
"""
quick_recluster_demo.py
-----------------------
Interactive script that demonstrates the secondary (balanced) clustering step
added to the high-level documentation workflow.

Usage:
    # 1.  Copy `.env.recluster_example` to `.env` and fill in Neo4j / Pinecone creds
    # 2.  pip install -r requirements.txt   # make sure project deps are installed
    # 3.  python scripts/quick_recluster_demo.py

Environment variables consumed:
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
    PINECONE_API_KEY, PINECONE_INDEX (default: codegraph-code)
    PINECONE_REGION (default: us-east-1), PINECONE_CLOUD (default: aws)

The script performs:
  1. normal hierarchical clustering & key-file selection using existing logic
  2. secondary agglomerative clustering of key files for balanced groups
  3. prints the resulting clusters to stdout.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.append("/Users/arjungathwala/DevRox/DevRox")

# Load env vars from a local .env if present (does not override shell vars)
load_dotenv(override=False)

# ------------------------------------------------------------------------------------------------------------------
# Local imports – these come from the main codebase; adjust the import path if you
# place this script elsewhere.
# ------------------------------------------------------------------------------------------------------------------

try:
    from codegraph.codegraph.topological_order import CodeEmbeddingClusterer
    from codegraph.hi_docs.clustering_nodes import _recluster_key_files, get_neo4j_driver
except ModuleNotFoundError as exc:
    sys.stderr.write(
        "\n[quick_recluster_demo] Could not import project modules. Run the script from the repository root "
        "or ensure the project is on PYTHONPATH. Original error: %s\n" % exc
    )
    sys.exit(1)


def main() -> None:
    # ----------------------------------------------------------------------------------------------
    # 1. Connect to Neo4j (credentials must be in env vars)
    # ----------------------------------------------------------------------------------------------
    driver = get_neo4j_driver()
    if driver is None:
        sys.stderr.write("Failed to create Neo4j driver. Check NEO4J_* environment variables.\n")
        sys.exit(1)

    # ----------------------------------------------------------------------------------------------
    # 2. Build the clusterer (Pinecone creds are read inside the class)
    # ----------------------------------------------------------------------------------------------
    pinecone_index = os.getenv("PINECONE_INDEX", "codegraph-code")
    clusterer = CodeEmbeddingClusterer(driver, pinecone_index_name=pinecone_index, auto_tune_parameters=True)

    print("\n[Stage 1] Original hierarchical clustering & key-file selection …", flush=True)
    clusters = clusterer.smart_hierarchical_clustering()
    key_files_by_cluster = clusterer.get_key_files_per_cluster()

    selected_files = [fp for pairs in key_files_by_cluster.values() for fp, _ in pairs]
    print(f"  → {len(selected_files)} key files selected across {len(key_files_by_cluster)} clusters")

    # ----------------------------------------------------------------------------------------------
    # 3. Secondary clustering for balanced distribution
    # ----------------------------------------------------------------------------------------------
    print("\n[Stage 2] Balanced re-clustering of key files …", flush=True)
    balanced = _recluster_key_files(selected_files, clusterer, desired_cluster_size=8)

    if not balanced:
        print("  ! Re-clustering produced no output (probably < 3 key files). Exiting.")
        return

    print(f"  → Produced {len(balanced)} balanced clusters\n")

    # Helper to sort hierarchical cluster-ids like "0", "0.1", "10.2.3" numerically
    def _cid_sort(cid: str):
        parts = []
        for p in cid.split('.'):
            try:
                parts.append(int(p))
            except ValueError:
                # Non-numeric fragments go to the end
                parts.append(1_000_000)
        return tuple(parts)

    for cid, files in sorted(balanced.items(), key=lambda x: _cid_sort(x[0])):
        print(f"Cluster {cid}  ({len(files)} files)")
        for fp in files:
            print("   •", fp)
        print("----")

    driver.close()


if __name__ == "__main__":
    main() 