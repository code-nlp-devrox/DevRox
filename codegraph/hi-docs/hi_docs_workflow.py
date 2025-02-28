import logging
import os
import json
import re
from typing import List, Dict, Any

import boto3
from langchain_anthropic import ChatAnthropic
from langgraph.graph import START, END, StateGraph
from neo4j import GraphDatabase

#import sys
#sys.path.append("/Users/arjungathwala/DevRox/DevRox")

# Import your codebase utilities.
from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.topological_order import get_filtered_topological_order

# Configure logging.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


# --- Helper Functions ---

def count_tokens(text: str) -> int:
    """Naively approximate token count by splitting on whitespace."""
    return len(text.split())


def get_module_info(driver, node_id: int) -> Dict[str, Any]:
    """
    Retrieve module details (file_path, code, documentation) from the Neo4j graph.
    """
    query = f"""
    MATCH (m:MODULE)
    WHERE id(m) = {node_id}
    RETURN m.file_path AS file_path, m.code AS code, m.documentation AS documentation
    """
    try:
        with driver.session() as session:
            result = session.run(query)
            record = result.single()
            if record:
                return {
                    "file_path": record["file_path"],
                    "code": record.get("code", ""),
                    "documentation": record.get("documentation", "")
                }
    except Exception as e:
        logger.error(f"Error retrieving module info for node_id {node_id}: {e}")
    return {}


def parse_final_summary(text: str) -> Dict[str, Any]:
    """
    Parses the final aggregated summary text into a nested JSON structure.
    Expected final summary format example:

    Overall summary paragraphs...

    Key Projects in the Codebase:
    1. Topic: Project Alpha – This project does ... . Files: file1.py, file2.py.
      1.1 Sub-Topic: Module X – This module handles ... . Files: file3.py, file4.py.
      1.2 Sub-Topic: Module Y – This module manages ... . Files: file5.py, file6.py.
    2. Topic: Project Beta – This project does ... . Files: file7.py, file8.py.
      2.1 Sub-Topic: Module Z – This module handles ... . Files: file9.py, file10.py.

    The parser extracts:
      - overall_summary: everything before "Key Projects in the Codebase:"
      - topics: A list of topics where each topic includes its title, summary, associated files, and a list of sub-topics.
        Each sub-topic includes its title, summary, and associated files.

    The final JSON is nested under the key "codebase_documentation".
    """
    # Split the text into overall summary and projects section.
    parts = text.split("Key Projects in the Codebase:")
    overall_summary = parts[0].strip()
    projects_text = parts[1].strip() if len(parts) > 1 else ""

    # Regex pattern for topics.
    topic_pattern = re.compile(
        r"^\s*(\d+)\.\s*Topic:\s*(.*?)\s*–\s*(.*?)\. Files:\s*(.*?)\.",
        re.MULTILINE | re.DOTALL
    )
    # Regex pattern for sub-topics.
    subtopic_pattern = re.compile(
        r"^\s*(\d+\.\d+)\s*Sub-Topic:\s*(.*?)\s*–\s*(.*?)\. Files:\s*(.*?)\.",
        re.MULTILINE | re.DOTALL
    )

    topics = []
    # Find all topic matches.
    topic_matches = list(topic_pattern.finditer(projects_text))
    # Find all sub-topic matches.
    subtopic_matches = list(subtopic_pattern.finditer(projects_text))

    # Build a mapping of topic number to its subtopics.
    topic_to_subtopics = {}
    for sub_match in subtopic_matches:
        sub_number, sub_title, sub_summary, sub_files_str = sub_match.groups()
        # Extract the parent topic number (before the dot).
        parent_number = sub_number.split('.')[0]
        subtopic = {
            "sub_topic": sub_title.strip(),
            "summary": sub_summary.strip(),
            "files": [f.strip() for f in sub_files_str.split(",") if f.strip()]
        }
        topic_to_subtopics.setdefault(parent_number, []).append(subtopic)

    for topic_match in topic_matches:
        topic_number, topic_title, topic_summary, topic_files_str = topic_match.groups()
        topic = {
            "topic": topic_title.strip(),
            "summary": topic_summary.strip(),
            "files": [f.strip() for f in topic_files_str.split(",") if f.strip()],
            "sub_topics": topic_to_subtopics.get(topic_number, [])
        }
        topics.append(topic)

    return {
        "codebase_documentation": {
            "overall_summary": overall_summary,
            "topics": topics
        }
    }


# --- LangGraph Node Functions ---

def load_modules(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Loads all MODULE nodes from the knowledge graph in topological order.
    For each module:
      - Skips __init__.py files and empty code.
      - Uses the `documentation` property if present; otherwise, falls back to the module's code,
        truncated to 8,000 tokens.
    The resulting list is stored in state["modules"].
    """
    driver = state["driver"]
    threshold = state.get("min_threshold", 0.1)
    modules = []
    layers = list(get_filtered_topological_order(driver, min_score_threshold=threshold))
    logger.info(f"Found {len(layers)} topological layers.")
    CODE_TOKEN_LIMIT = 8000

    for layer in layers:
        for file_path, node_id in layer:
            if file_path.endswith("__init__.py"):
                logger.info(f"Skipping __init__.py file: {file_path}")
                continue

            module_info = get_module_info(driver, node_id)
            if not module_info.get("code") or not module_info.get("code").strip():
                logger.info(f"Skipping file with empty code: {file_path}")
                continue

            # Use documentation if available; otherwise, fallback to truncated code.
            doc_text = module_info.get("documentation", "")
            if doc_text and doc_text.strip():
                content_text = doc_text
            else:
                code_text = module_info.get("code")
                tokens = code_text.split()
                if len(tokens) > CODE_TOKEN_LIMIT:
                    tokens = tokens[:CODE_TOKEN_LIMIT]
                content_text = " ".join(tokens)

            token_count = count_tokens(content_text)
            modules.append({
                "file_path": module_info.get("file_path"),
                "content": content_text,
                "token_count": token_count
            })
    state["modules"] = modules
    logger.info(f"Loaded {len(modules)} modules with documentation or code fallback.")
    return state


def create_batches(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Batches the modules from state["modules"] such that the concatenated token count
    of each batch does not exceed 100,000 tokens.
    """
    TOKEN_LIMIT = state.get("batch_token_limit", 100000)
    batches = []
    current_batch = []
    current_token_count = 0

    for module in state.get("modules", []):
        module_tokens = module["token_count"]
        if current_batch and (current_token_count + module_tokens > TOKEN_LIMIT):
            batches.append(current_batch)
            current_batch = []
            current_token_count = 0
        current_batch.append(module)
        current_token_count += module_tokens

    if current_batch:
        batches.append(current_batch)

    state["batches"] = batches
    logger.info(f"Created {len(batches)} batches from modules.")
    return state


def process_batches(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    For each batch, concatenates the file details and calls the LLM to generate a high-level summary.
    The prompt instructs the LLM to produce summaries with topics and subtopics.
    The resulting summaries are stored in state["batch_summaries"].
    """
    llm = state["llm"]
    batch_summaries = []
    prompt_template = (
        "Based on the following module details, generate a final aggregated summary of the high-level projects "
        "and their significant subtopics. Combine the information into one coherent overview. "
        "For each project, include a topic line with a 2–3 sentence summary and a list of associated files, "
        "and under that, list any significant subtopics with a 2–3 sentence brief summary and list of files associated. "
        "Return the output as plain text with no additional formatting.\n\n"
        "Format example:\n"
        "Overall summary paragraphs...\n\n"
        "Key Projects in the Codebase:\n"
        "1. Topic: Project Alpha – This project does ... . Files: file1.py, file2.py.\n"
        "  1.1 Sub-Topic: Module X – This module handles ... . Files: file3.py, file4.py.\n\n"
        "  1.2 Sub-Topic: Module Y – This module manages ... . Files: file5.py, file6.py.\n\n"
        "2. Topic: Project Beta – This project does ... . Files: file7.py, file8.py.\n"
        "  2.1 Sub-Topic: Module Z – This module handles ... . Files: file9.py, file10.py.\n\n"
        "Batch Summaries:\n"
    )

    for idx, batch in enumerate(state.get("batches", []), start=1):
        batch_text = ""
        for module in batch:
            batch_text += f"File: {module['file_path']}\nContent: {module['content']}\n\n"
        prompt = f"{prompt_template}Batch {idx}:\n{batch_text}"
        try:
            response = llm.invoke(prompt)
            batch_summary = response.content
            batch_summaries.append(batch_summary)
            logger.info(f"Processed batch {idx} with {len(batch)} files.")
        except Exception as e:
            logger.error(f"Error processing batch {idx}: {e}")
            batch_summaries.append(f"Error processing batch {idx}: {e}")
    state["batch_summaries"] = batch_summaries
    return state


def aggregate_batches(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aggregates the individual batch summaries into one global summary string.
    """
    global_summary = "\n\n".join(state.get("batch_summaries", []))
    state["global_summary"] = global_summary
    logger.info("Aggregated batch summaries into global summary.")
    return state


def final_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generates a final aggregated summary by passing the global summary to the LLM.
    The output will include a 2–3 paragraph overall summary and a nested listing of key projects
    and their sub-topics (with summaries and associated files) in the following format:

    Overall summary paragraphs...

    Key Projects in the Codebase:
    1. Topic: Project Alpha – This project does ... . Files: file1.py, file2.py.
      1.1 Sub-Topic: Module X – This module handles ... . Files: file3.py, file4.py.
      1.2 Sub-Topic: Module Y – This module manages ... . Files: file5.py, file6.py.
    2. Topic: Project Beta – This project does ... . Files: file7.py, file8.py.
      2.1 Sub-Topic: Module Z – This module handles ... . Files: file9.py, file10.py.

    Return the output as plain text with no additional formatting.
    """
    llm = state["llm"]
    final_prompt = (
        "Based on the following batch summaries, generate a final aggregated summary of the entire codebase "
        "with the following format:\n\n"
        "1. Begin with a 2–3 paragraph overall summary of the codebase.\n\n"
        "2. Then, under the heading 'Key Projects in the Codebase:', list the key projects in a numbered format as follows:\n"
        "   1. Topic: <Project Title> – <2–3 sentence summary>. Files: <file1.py, file2.py>.\n"
        "     1.1 Sub-Topic: <Subtopic Title> – <2–3 sentence summary>. Files: <file3.py, file4.py>.\n"
        "     1.2 Sub-Topic: <Subtopic Title> – <2–3 sentence summary>. Files: <file5.py, file6.py>.\n\n"
        "   2. Topic: <Project Title> – <2–3 sentence summary>. Files: <file7.py, file8.py>.\n"
        "     2.1 Sub-Topic: <Subtopic Title> – <2–3 sentence summary>. Files: <file9.py, file10.py>.\n\n"
        "Return the output as plain text with no additional formatting.\n\n"
        "Batch Summaries:\n"
        f"{state.get('global_summary', '')}"
    )
    try:
        response = llm.invoke(final_prompt)
        state["final_summary"] = response.content
        logger.info("Generated final aggregated summary.")
    except Exception as e:
        logger.error(f"Error generating final summary: {e}")
        state["final_summary"] = state.get("global_summary", "")
    return state


def store_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Stores the final summary into the knowledge graph by updating/merging a TOPICS_SUMMARY node.
    """
    driver = state["driver"]
    final_summary_text = state.get("final_summary", "")
    query = """
    MERGE (ts:TOPICS_SUMMARY {id: 1})
    SET ts.summary = $final_summary
    """
    try:
        with driver.session() as session:
            session.run(query, final_summary=final_summary_text)
        logger.info("Stored final summary in the knowledge graph.")
    except Exception as e:
        logger.error(f"Error storing summary in KG: {e}")
    return state


def upload_summary_to_s3(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parses the final aggregated summary into a nested structure with topics and sub-topics,
    then uploads the resulting JSON to S3.
    The JSON will be nested under the parent key 'codebase_documentation' with an overall summary.
    The S3 bucket name is read from the S3_BUCKET environment variable.
    """
    s3_bucket = os.environ.get("S3_BUCKET")
    if not s3_bucket:
        logger.error("S3_BUCKET environment variable not set. Skipping S3 upload.")
        return state

    s3_client = boto3.client("s3")
    final_summary_text = state.get("final_summary", "")
    structured_summary = parse_final_summary(final_summary_text)
    summary_key = "codebase/nested_topics_summary.json"
    try:
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=summary_key,
            Body=json.dumps(structured_summary, indent=2).encode("utf-8")
        )
        logger.info(f"Uploaded nested topics summary to s3://{s3_bucket}/{summary_key}")
    except Exception as e:
        logger.error(f"Error uploading nested topics summary to S3: {e}")
    return state


# --- Build the LangGraph State Graph ---
class DocumentationWorkflow:
    def __init__(self, min_threshold: float = 0.1, batch_token_limit: int = 100000):
        self.llm = ChatAnthropic(
            model="claude-3-5-sonnet-20240620",
            temperature=0,
            max_tokens=4000
        )
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.graph = self._build_graph()
        self.min_threshold = min_threshold
        self.batch_token_limit = batch_token_limit

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(dict)
        builder.add_node("load_modules", load_modules)
        builder.add_node("create_batches", create_batches)
        builder.add_node("process_batches", process_batches)
        builder.add_node("aggregate_batches", aggregate_batches)
        builder.add_node("final_summary", final_summary)
        builder.add_node("store_summary", store_summary)
        builder.add_node("upload_summary_to_s3", upload_summary_to_s3)
        builder.add_node("end", lambda state: state)

        builder.add_edge(START, "load_modules")
        builder.add_edge("load_modules", "create_batches")
        builder.add_edge("create_batches", "process_batches")
        builder.add_edge("process_batches", "aggregate_batches")
        builder.add_edge("aggregate_batches", "final_summary")
        builder.add_edge("final_summary", "store_summary")
        builder.add_edge("store_summary", "upload_summary_to_s3")
        builder.add_edge("upload_summary_to_s3", "end")

        return builder.compile()

    def run(self) -> Dict[str, Any]:
        """
        Executes the workflow graph. The initial state contains the Neo4j driver,
        LLM instance, and workflow parameters.
        """
        initial_state = {
            "driver": self.driver,
            "llm": self.llm,
            "min_threshold": self.min_threshold,
            "batch_token_limit": self.batch_token_limit,
        }
        final_state = None
        for state in self.graph.stream(initial_state, stream_mode="values"):
            final_state = state
        return final_state

    def close(self):
        """Close the Neo4j driver connection."""
        self.driver.close()


# --- Main Execution ---
if __name__ == "__main__":
    workflow = DocumentationWorkflow()
    try:
        final_state = workflow.run()
        final_summary_text = final_state.get("final_summary", "No summary generated.")
        logger.info("Final Aggregated Summary:")
        logger.info(final_summary_text)
    finally:
        workflow.close()
