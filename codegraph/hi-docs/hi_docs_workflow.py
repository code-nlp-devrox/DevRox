import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

"""
Module: topic_generator.py

Description:
    This module traverses a Python codebase stored in a Neo4j knowledge graph,
    extracts high-level topics (i.e. high-level projects) and their significant subtopics
    using an LLM via a reflection mechanism, and continuously refines the topics list.
    Finally, it updates the knowledge graph with a topics summary node.
"""

import json
import logging
import time
from typing import List, Dict, Any

# Import LLM and message types.
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.topological_order import get_filtered_topological_order
from codegraph.chatbot.src.bot.reflection_bot import get_bot  # ReflectionBot that implements .analyze()

# Neo4j driver import.
from neo4j import GraphDatabase

# Configure logging.
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)
logging.getLogger('httpx').setLevel(logging.DEBUG)
logging.getLogger('anthropic').setLevel(logging.DEBUG)


def get_module_info(driver, node_id: int) -> Dict[str, Any]:
    """
    Retrieve module details (file_path, code, description) from the Neo4j graph.
    """
    query = f"""
    MATCH (m:MODULE)
    WHERE id(m) = {node_id}
    RETURN m.file_path AS file_path, m.code AS code, m.description AS description
    """
    try:
        with driver.session() as session:
            result = session.run(query)
            record = result.single()
            if record:
                return {
                    "file_path": record["file_path"],
                    "code": record.get("code", ""),
                    "description": record.get("description", "")
                }
    except Exception as e:
        logger.error(f"Error retrieving module info for node_id {node_id}: {e}")
    return {}


def generate_topics_summary(driver, threshold: float = 0.1) -> str:
    """
    Process one topological layer at a time to generate a high-level summary of projects.

    For each layer, the function:
      - Gathers file details (file path, description, and a code snippet) for all valid files.
      - Uses the Reflection Bot's .analyze() method to produce a plain text summary in the following format:

          Topic: <High Level Project Title> – <2–3 sentence summary of the project>. Files: <comma-separated list>.
            Sub-Topic: <Subtopic Title> – <2–3 sentence summary of the subtopic>. Files: <comma-separated list>.

      - The layer summary is appended to a global summary string.

    This function returns the concatenated global summary.
    """
    logger.info("Starting topic generation by topological layers...")
    bot = get_bot()  # ReflectionBot instance that implements .analyze(query, context)
    global_summary = ""
    layers = list(get_filtered_topological_order(driver, min_score_threshold=threshold))
    logger.info(f"Found {len(layers)} topological layers.")

    # Process each layer sequentially.
    for layer_idx, layer in enumerate(layers, 1):
        logger.info(f"Processing layer {layer_idx}/{len(layers)} with {len(layer)} files.")
        layer_context = ""
        valid_files = []
        for file_path, node_id in layer:
            module_info = get_module_info(driver, node_id)
            # Skip __init__.py and files with no meaningful code.
            if file_path.endswith("__init__.py"):
                logger.info(f"Skipping __init__.py file: {file_path}")
                continue
            if not module_info.get('code') or not module_info.get('code').strip():
                logger.info(f"Skipping file with empty code: {file_path}")
                continue
            # Create a brief code snippet (first 200 characters, newlines replaced with spaces).
            snippet = module_info.get('code')[:200].replace('\n', ' ') + "..."
            layer_context += (
                f"File: {module_info.get('file_path')}\n"
                f"Description: {module_info.get('description') or 'No description provided'}\n"
                f"Code snippet: {snippet}\n\n"
            )
            valid_files.append(module_info.get('file_path'))

        if not layer_context:
            logger.info(f"No valid files found in layer {layer_idx}, skipping.")
            continue

        # Construct a query instructing the LLM to produce a high-level summary.
        query = (
            "Based on the following module details, generate a high-level summary of projects. "
            "For each project, produce a topic line with a 2–3 sentence summary and list the files that contributed to that project. "
            "Then, for each significant subtopic within the project, produce a sub-topic line with a 2–3 sentence summary and list the associated files. "
            "Use the following format exactly (plain text, no JSON markers):\n\n"
            "Topic: <High Level Project Title> – <2–3 sentence summary>. Files: <file1, file2, ...>.\n"
            "  Sub-Topic: <Subtopic Title> – <2–3 sentence summary>. Files: <file1, file2, ...>.\n\n"
            "Return only the formatted text."
        )
        logger.info(f"Running ReflectionBot.analyze on layer {layer_idx} with {len(valid_files)} valid files.")
        try:
            # Pass the layer context as additional context to help the LLM.
            layer_summary = bot.analyze(query, context=[{"files": layer_context}])
            logger.info(f"Layer {layer_idx} summary:\n{layer_summary}")
            # Append the layer summary to the global summary.
            global_summary += f"--- Layer {layer_idx} ---\n" + layer_summary + "\n\n"
        except Exception as e:
            logger.error(f"Error processing layer {layer_idx}: {e}")
            continue

    logger.info("Combined Layer Summaries:\n%s", global_summary)
    return global_summary


def generate_final_summary(global_summary: str) -> str:
    """
    Takes the combined layer summaries and produces a final aggregated summary.

    This final step asks the Reflection Bot to combine the individual layer outputs into one
    coherent overview of high-level projects and significant subtopics.
    """
    final_query = (
        "Based on the following layer summaries, generate a final aggregated summary of the high-level projects "
        "and their significant subtopics. Combine the information into a coherent overview. "
        "For each project, include a topic line with a 2–3 sentence summary and a list of associated files, "
        "and under that, list any significant subtopics with brief summaries and file associations. "
        "Return the output as plain text with no additional formatting."
    )
    bot = get_bot()
    try:
        final_response = bot.analyze(final_query, context=[{"layer_summaries": global_summary}])
        logger.info("Final aggregated summary:\n%s", final_response)
        return final_response
    except Exception as e:
        logger.error(f"Error generating final aggregated summary: {e}")
        # Fallback to the raw global summary if the final synthesis fails.
        return global_summary


def create_topics_summary_in_kg(driver, summary: str) -> None:
    """
    Create or update a node in the Neo4j knowledge graph with the final topics summary.
    """
    logger.info("Storing topics summary in the knowledge graph...")
    try:
        with driver.session() as session:
            session.run("""
            MERGE (ts:TOPICS_SUMMARY {id: 1})
            SET ts.summary = $summary
            """, summary=summary)
        logger.info("Topics summary stored successfully.")
    except Exception as e:
        logger.error(f"Error storing topics summary in the knowledge graph: {e}")


def main() -> None:
    """Main execution function."""
    logger.info("=" * 80)
    logger.info("Starting Topic Generator")
    logger.info("=" * 80)
    start_time = time.time()
    try:
        logger.info("Connecting to Neo4j database...")
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        logger.info("Successfully connected to Neo4j")
        # Process layers to generate a combined summary from all layers.
        combined_summary = generate_topics_summary(driver, threshold=0.1)
        # Synthesize a final aggregated summary from the combined layer summaries.
        final_summary = generate_final_summary(combined_summary)
        # Store the final summary in the knowledge graph.
        create_topics_summary_in_kg(driver, final_summary)
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
    finally:
        try:
            driver.close()
            logger.info("Closed Neo4j connection")
        except Exception:
            pass
        execution_time = time.time() - start_time
        logger.info("=" * 80)
        logger.info(f"Topic Generator completed in {execution_time:.2f} seconds")
        logger.info("=" * 80)


def read_file_content(file_path):
    """Reads the content of a file."""
    try:
        with open(file_path, 'r', encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        return None
    except Exception as e:
        logger.error(f"Error reading file {file_path}: {e}")
        return None


if __name__ == "__main__":
    main()
