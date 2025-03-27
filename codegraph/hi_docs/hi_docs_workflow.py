import logging
import os
import json
from typing import List, Dict, Any, Optional, Annotated

import boto3
from langchain_anthropic import ChatAnthropic
from langgraph.graph import START, END, StateGraph
from neo4j import GraphDatabase
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from typing_extensions import TypedDict
import operator

# Import your codebase utilities
from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.topological_order import get_filtered_topological_order
from codegraph.chatbot.src.bot.reflection_bot import get_bot

# Configure logging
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


def get_repository_info(driver) -> Dict[str, Any]:
    """
    Retrieve repository information from the knowledge graph, including high-level documentation.
    """
    query = """
    MATCH (r:REPOSITORY)
    RETURN r.name AS name, r.url AS url, r.branch AS branch, 
           r.language AS language, r.file_count AS file_count,
           r.`high-level documentation` AS high_level_doc
    LIMIT 1
    """
    try:
        with driver.session() as session:
            result = session.run(query)
            record = result.single()
            if record:
                return {
                    "name": record.get("name", ""),
                    "url": record.get("url", ""),
                    "branch": record.get("branch", ""),
                    "language": record.get("language", ""),
                    "file_count": record.get("file_count", 0),
                    "high_level_doc": record.get("high_level_doc", "")
                }
    except Exception as e:
        logger.error(f"Error retrieving repository info: {e}")
    return {}


def get_module_dependencies(driver, file_path: str) -> List[Dict[str, Any]]:
    """
    Retrieve direct module dependencies for a given file_path.
    """
    query = """
    MATCH (m:MODULE {file_path: $file_path})-[:DEPENDS_ON]->(dep:MODULE)
    RETURN dep.file_path AS dependency_path
    """
    dependencies = []
    try:
        with driver.session() as session:
            result = session.run(query, file_path=file_path)
            for record in result:
                dependencies.append({
                    "file_path": record["dependency_path"]
                })
    except Exception as e:
        logger.error(f"Error retrieving dependencies for {file_path}: {e}")
    return dependencies


def get_module_classes_and_functions(driver, file_path: str) -> Dict[str, List[str]]:
    """
    Retrieve classes and functions defined in a module.
    """
    classes_query = """
    MATCH (m:MODULE {file_path: $file_path})-[:CONTAINS]->(c:CLASS)
    RETURN c.name AS class_name
    """

    functions_query = """
    MATCH (m:MODULE {file_path: $file_path})-[:CONTAINS]->(f:FUNCTION)
    RETURN f.name AS function_name
    """

    result = {"classes": [], "functions": []}
    try:
        with driver.session() as session:
            classes_result = session.run(classes_query, file_path=file_path)
            for record in classes_result:
                result["classes"].append(record["class_name"])

            functions_result = session.run(functions_query, file_path=file_path)
            for record in functions_result:
                result["functions"].append(record["function_name"])
    except Exception as e:
        logger.error(f"Error retrieving classes and functions for {file_path}: {e}")

    return result


def simple_topic_organizer(topics_list):
    """
    A completely standalone function that organizes topics and subtopics.
    Takes a flat list of topics and returns a hierarchical structure.
    No regex or complex pattern matching is used.

    Args:
        topics_list: List of topic dictionaries with keys 'topic', 'summary', 'files'

    Returns:
        List of organized topics with subtopics nested appropriately
    """
    # Initialize results
    main_topics = []
    sub_topics_by_prefix = {}

    # First step: separate main topics from sub-topics
    for topic in topics_list:
        topic_name = topic.get("topic", "")
        words = topic_name.split()

        # Check if it starts with a number
        if words and words[0] and words[0][0].isdigit():
            # This is a sub-topic
            try:
                prefix_num = int(words[0])
                # Get the name without the number prefix
                name_parts = words[1:]
                if name_parts:
                    actual_name = " ".join(name_parts)
                else:
                    actual_name = topic_name

                # Store in sub-topics dictionary
                if prefix_num not in sub_topics_by_prefix:
                    sub_topics_by_prefix[prefix_num] = []

                sub_topics_by_prefix[prefix_num].append({
                    "name": actual_name,
                    "summary": topic.get("summary", ""),
                    "files": topic.get("files", []),
                    "mentioned_in_batches": topic.get("mentioned_in_batches", [])
                })
            except (ValueError, IndexError):
                # If we can't parse the number, treat it as a main topic
                main_topics.append({
                    "topic": topic_name,
                    "summary": topic.get("summary", ""),
                    "files": topic.get("files", []),
                    "mentioned_in_batches": topic.get("mentioned_in_batches", []),
                    "sub_topics": []
                })
        else:
            # This is a main topic
            main_topics.append({
                "topic": topic_name,
                "summary": topic.get("summary", ""),
                "files": topic.get("files", []),
                "mentioned_in_batches": topic.get("mentioned_in_batches", []),
                "sub_topics": []
            })

    # Second step: assign sub-topics to main topics based on ordering
    for i, main_topic in enumerate(main_topics):
        # Look for sub-topics with matching prefix
        prefix_to_check = i + 1
        if prefix_to_check in sub_topics_by_prefix:
            for sub in sub_topics_by_prefix[prefix_to_check]:
                main_topic["sub_topics"].append({
                    "sub_topic": sub["name"],
                    "summary": sub["summary"],
                    "files": sub["files"],
                    "mentioned_in_batches": sub.get("mentioned_in_batches", [])
                })

            # Mark these as used
            del sub_topics_by_prefix[prefix_to_check]

    # Third step: create main topics for any orphaned sub-topics
    for prefix, subs in sub_topics_by_prefix.items():
        if subs:
            # Gather all files from the sub-topics
            all_files = []
            all_batches = []
            for sub in subs:
                all_files.extend(sub.get("files", []))
                all_batches.extend(sub.get("mentioned_in_batches", []))

            # Remove duplicates
            unique_files = []
            for f in all_files:
                if f not in unique_files:
                    unique_files.append(f)

            unique_batches = []
            for b in all_batches:
                if b not in unique_batches:
                    unique_batches.append(b)

            # Create a new main topic
            new_main = {
                "topic": f"Component Group {prefix}",
                "summary": f"Collection of related components",
                "files": unique_files,
                "mentioned_in_batches": unique_batches,
                "sub_topics": []
            }

            # Add the sub-topics
            for sub in subs:
                new_main["sub_topics"].append({
                    "sub_topic": sub["name"],
                    "summary": sub["summary"],
                    "files": sub["files"],
                    "mentioned_in_batches": sub.get("mentioned_in_batches", [])
                })

            main_topics.append(new_main)

    return main_topics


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

    Topic Connections:
    - Project Alpha and Project Beta share X functionality and interact through Y mechanism.
    - Project Alpha provides data to Project Beta through the file5.py interface.

    The parser extracts:
      - overall_summary: everything before "Key Projects in the Codebase:"
      - topics: A list of topics where each topic includes its title, summary, associated files, and a list of sub-topics.
        Each sub-topic includes its title, summary, and associated files.
      - topic_connections: A list of connections between topics extracted from the "Topic Connections:" section.

    The final JSON is nested under the key "codebase_documentation".
    """
    # Split the text into sections using string operations
    sections = []
    text_to_split = text

    # Find "Key Projects in the Codebase:" section
    key_projects_idx = text_to_split.find("Key Projects in the Codebase:")
    if key_projects_idx > 0:
        sections.append(text_to_split[:key_projects_idx].strip())
        text_to_split = text_to_split[key_projects_idx:]
    else:
        sections.append(text_to_split)
        text_to_split = ""

    # Find "Topic Connections:" section
    topic_connections_idx = text_to_split.find("Topic Connections:")
    if topic_connections_idx > 0:
        sections.append(text_to_split[:topic_connections_idx].strip())
        sections.append(text_to_split[topic_connections_idx:].strip())
    elif text_to_split:
        sections.append(text_to_split)

    # Extract the overall summary
    overall_summary = sections[0] if sections else ""

    # Extract the projects section
    projects_text = ""
    topic_connections = []

    if len(sections) > 1:
        # Second section should be Key Projects
        projects_text = sections[1].replace("Key Projects in the Codebase:", "").strip()

        # Third section should be Topic Connections
        if len(sections) > 2:
            connections_text = sections[2].replace("Topic Connections:", "").strip()
            # Extract individual connection items
            for line in connections_text.split('\n'):
                line = line.strip()
                if line.startswith('-') or line.startswith('*'):
                    topic_connections.append(line[1:].strip())
                elif line and not line.isspace():
                    # Include any non-empty, non-bullet lines as connections too
                    topic_connections.append(line.strip())

    # Parse topics manually
    topics = []
    current_topic = None

    for line in projects_text.split('\n'):
        line = line.strip()
        if not line:
            continue

        # Check if this is a main topic line
        if line[0].isdigit() and '. ' in line[:10]:
            # This is a main topic
            topic_data = line[line.find('. ') + 2:].strip()

            # Try to extract topic name, summary, and files
            topic_name = ""
            topic_summary = ""
            topic_files = []

            # First try to separate by " – " (en dash)
            if " – " in topic_data:
                parts = topic_data.split(" – ", 1)
                topic_name = parts[0].replace("Topic:", "").strip()
                rest = parts[1]

                # Now find the Files: part
                if "Files:" in rest:
                    summary_files = rest.split("Files:", 1)
                    topic_summary = summary_files[0].strip()
                    if topic_summary.endswith('.'):
                        topic_summary = topic_summary[:-1]

                    files_part = summary_files[1].strip()
                    if files_part.endswith('.'):
                        files_part = files_part[:-1]

                    topic_files = [f.strip() for f in files_part.split(",") if f.strip()]
                else:
                    topic_summary = rest
            else:
                # Just use the whole thing as the topic name
                topic_name = topic_data

            # Create the topic object
            current_topic = {
                "topic": topic_name,
                "summary": topic_summary,
                "files": topic_files,
                "sub_topics": []
            }
            topics.append(current_topic)

        # Check if this is a sub-topic line
        elif current_topic and line[0].isdigit() and '.' in line[:5] and line[line.find('.') + 1].isdigit():
            # This is a sub-topic
            subtopic_data = line[line.find(' ') + 1:].strip()

            # Try to extract sub-topic name, summary, and files
            subtopic_name = ""
            subtopic_summary = ""
            subtopic_files = []

            # First try to separate by " – " (en dash)
            if " – " in subtopic_data:
                parts = subtopic_data.split(" – ", 1)
                subtopic_name = parts[0].replace("Sub-Topic:", "").strip()
                rest = parts[1]

                # Now find the Files: part
                if "Files:" in rest:
                    summary_files = rest.split("Files:", 1)
                    subtopic_summary = summary_files[0].strip()
                    if subtopic_summary.endswith('.'):
                        subtopic_summary = subtopic_summary[:-1]

                    files_part = summary_files[1].strip()
                    if files_part.endswith('.'):
                        files_part = files_part[:-1]

                    subtopic_files = [f.strip() for f in files_part.split(",") if f.strip()]
                else:
                    subtopic_summary = rest
            else:
                # Just use the whole thing as the sub-topic name
                subtopic_name = subtopic_data

            # Create the sub-topic object
            current_topic["sub_topics"].append({
                "sub_topic": subtopic_name,
                "summary": subtopic_summary,
                "files": subtopic_files
            })

    return {
        "codebase_documentation": {
            "overall_summary": overall_summary,
            "topics": topics,
            "topic_connections": topic_connections
        }
    }


def convert_summary_to_markdown(final_summary_text: str, metadata: Dict[str, Any] = None,
                                unanswered_questions: List[Dict[str, str]] = None) -> str:
    """
    Converts the final summary text into a well-formatted Markdown document.

    Args:
        final_summary_text: The final summary text to convert
        metadata: Optional metadata to include in the document
        unanswered_questions: List of questions that couldn't be answered

    Returns:
        A string containing the Markdown-formatted document
    """
    # Parse the summary manually
    markdown = []

    # Extract sections
    overall_summary = ""
    projects_text = ""
    connections_text = ""

    # Find "Key Projects in the Codebase:" section
    key_projects_idx = final_summary_text.find("Key Projects in the Codebase:")
    if key_projects_idx > 0:
        overall_summary = final_summary_text[:key_projects_idx].strip()
        temp_text = final_summary_text[key_projects_idx:]

        # Find "Topic Connections:" section
        topic_connections_idx = temp_text.find("Topic Connections:")
        if topic_connections_idx > 0:
            projects_text = temp_text[:topic_connections_idx].replace("Key Projects in the Codebase:", "").strip()
            connections_text = temp_text[topic_connections_idx:].replace("Topic Connections:", "").strip()
        else:
            projects_text = temp_text.replace("Key Projects in the Codebase:", "").strip()
    else:
        overall_summary = final_summary_text

    # Add title and metadata if available
    markdown.append("# Codebase Documentation Summary\n")

    if metadata:
        markdown.append("## Metadata\n")
        if "repository" in metadata:
            repo = metadata["repository"]
            markdown.append(f"**Repository:** {repo.get('name', 'Unknown')}\n")
            markdown.append(f"**Language:** {repo.get('language', 'Unknown')}\n")
            markdown.append(f"**Total Files:** {repo.get('file_count', 0)}\n")

        if "generated_at" in metadata:
            markdown.append(f"**Generated At:** {metadata['generated_at']}\n")

        if "analyzed_modules_count" in metadata:
            markdown.append(f"**Analyzed Modules:** {metadata['analyzed_modules_count']}\n")

        markdown.append("\n")

    # Add the overall summary
    if overall_summary:
        markdown.append("## Overall Summary\n")
        markdown.append(overall_summary + "\n\n")

    # Add key projects section
    if projects_text:
        markdown.append("## Key Projects in the Codebase\n")

        # Process each line of the projects text
        for line in projects_text.split('\n'):
            line = line.strip()
            if not line:
                continue

            # Main topic (starts with a number followed by a period)
            if line and line[0].isdigit() and '. ' in line[:10]:
                # Remove the number prefix and add markdown heading
                topic_line = line[line.find('. ') + 2:]
                markdown.append(f"### {topic_line}\n")

            # Sub-topic (starts with a number.number)
            elif line and line[0].isdigit() and '.' in line[:5] and line[line.find('.') + 1].isdigit():
                # Remove the number prefix and add markdown subheading
                subtopic_line = line[line.find(' ') + 1:]
                markdown.append(f"#### {subtopic_line}\n")

            # Other lines (probably continuation of descriptions)
            else:
                markdown.append(line + "\n")

        markdown.append("\n")

    # Add topic connections section
    if connections_text:
        markdown.append("## Topic Connections\n")

        # Process each line of the connections text
        for line in connections_text.split('\n'):
            line = line.strip()
            if not line:
                continue

            # Convert bullet points if they exist
            if line.startswith('-') or line.startswith('*'):
                markdown.append(line + "\n")
            else:
                markdown.append("- " + line + "\n")

    # Add unanswered questions section if provided
    if unanswered_questions and len(unanswered_questions) > 0:
        markdown.append("\n## Open Questions\n")
        markdown.append(
            "The following questions about the codebase could not be fully answered with the available information. They represent areas that might benefit from further investigation:\n\n")

        for i, q in enumerate(unanswered_questions, 1):
            markdown.append(f"### Question {i}\n")
            markdown.append(f"**Question:** {q.get('question', 'Unknown')}\n")
            if 'context' in q:
                markdown.append(f"**Context:** {q.get('context', '')}\n")
            markdown.append("\n")

    return "\n".join(markdown)


# --- DocumentationState and message handling ---

def add_messages(left, right):
    """Utility function to add messages together"""
    if not isinstance(left, list):
        left = [left]
    if not isinstance(right, list):
        right = [right]
    return left + right


class DocumentationState(TypedDict):
    """State object for documentation workflow with RAG capabilities"""
    modules: list
    batches: list
    batch_summaries: list
    global_summary: str
    final_summary: str
    driver: Any
    llm: Any
    batch_token_limit: int
    repo_description: str
    repo_info: Dict[str, Any]
    messages: Annotated[List[AnyMessage], add_messages]
    kg_context: Annotated[List[Dict], operator.add]
    current_topic: str
    current_files: list
    identified_topics: list
    topic_connections: list
    asked_questions: List[str]
    unanswered_questions: List[Dict[str, str]]


# --- LangGraph Node Functions ---

def load_repository_info(state: DocumentationState) -> DocumentationState:
    """
    Loads repository information from the knowledge graph to provide context for documentation.
    """
    driver = state["driver"]
    repo_info = get_repository_info(driver)

    # Use high-level documentation if available
    high_level_doc = repo_info.get("high_level_doc", "")
    if high_level_doc and high_level_doc.strip():
        # If we have high-level documentation from the KG, use it
        # alongside or in place of the provided repo description
        if state.get("repo_description"):
            state["repo_description"] += f"\n\nFrom Knowledge Graph: {high_level_doc}"
        else:
            state["repo_description"] = high_level_doc

    state["repo_info"] = repo_info
    logger.info(f"Loaded repository info: {repo_info.get('name', 'Unknown repository')}")
    return state


def load_modules(state: DocumentationState) -> DocumentationState:
    """
    Loads all MODULE nodes from the knowledge graph in topological order.
    For each module:
      - Skips __init__.py files and empty code.
      - Uses the `documentation` property if present; otherwise, falls back to the module's code,
        truncated to 8,000 tokens.
    The resulting list is stored in state["modules"].
    """
    driver = state["driver"]
    modules = []
    layers = list(get_filtered_topological_order(driver))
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

            # Add module dependencies
            dependencies = get_module_dependencies(driver, file_path)

            # Add classes and functions
            components = get_module_classes_and_functions(driver, file_path)

            token_count = count_tokens(content_text)
            modules.append({
                "file_path": module_info.get("file_path"),
                "content": content_text,
                "token_count": token_count,
                "dependencies": [dep["file_path"] for dep in dependencies],
                "classes": components["classes"],
                "functions": components["functions"]
            })
    state["modules"] = modules
    logger.info(f"Loaded {len(modules)} modules with documentation or code fallback.")
    return state


def create_batches(state: DocumentationState) -> DocumentationState:
    """
    Batches the modules from state["modules"] such that the concatenated token count
    of each batch does not exceed the defined token limit.
    Attempts to keep related modules together based on dependencies.
    """
    TOKEN_LIMIT = state.get("batch_token_limit", 100000)
    modules = state.get("modules", [])

    # Build a dependency graph for modules
    dependency_graph = {}
    file_path_to_module = {}

    for module in modules:
        file_path = module["file_path"]
        file_path_to_module[file_path] = module
        dependency_graph[file_path] = module.get("dependencies", [])

    # Try to group related modules together
    batches = []
    current_batch = []
    current_token_count = 0
    processed_files = set()

    # Helper function to add a module and its close dependencies
    def add_module_with_deps(file_path, max_deps=2):
        nonlocal current_batch, current_token_count, processed_files

        if file_path in processed_files or file_path not in file_path_to_module:
            return

        module = file_path_to_module[file_path]
        module_tokens = module["token_count"]

        # If adding this module would exceed the token limit, start a new batch
        if current_batch and (current_token_count + module_tokens > TOKEN_LIMIT):
            batches.append(current_batch)
            current_batch = []
            current_token_count = 0

        # Add the module to the current batch
        current_batch.append(module)
        current_token_count += module_tokens
        processed_files.add(file_path)

        # Try to add direct dependencies, but limit to prevent large batches
        deps_added = 0
        for dep_path in dependency_graph.get(file_path, []):
            if dep_path not in processed_files and deps_added < max_deps:
                if dep_path in file_path_to_module:
                    dep_module = file_path_to_module[dep_path]
                    dep_tokens = dep_module["token_count"]

                    if current_token_count + dep_tokens <= TOKEN_LIMIT:
                        current_batch.append(dep_module)
                        current_token_count += dep_tokens
                        processed_files.add(dep_path)
                        deps_added += 1

    # Process all modules, starting with those that have documentation
    docs_first = sorted(modules, key=lambda m: 0 if m.get("content", "").strip() else 1)
    for module in docs_first:
        add_module_with_deps(module["file_path"])

    # Add any remaining modules
    for module in modules:
        if module["file_path"] not in processed_files:
            add_module_with_deps(module["file_path"])

    # Add the final batch if not empty
    if current_batch:
        batches.append(current_batch)

    state["batches"] = batches
    logger.info(f"Created {len(batches)} batches from modules, keeping related modules together when possible.")
    return state


def identify_kg_queries(state: DocumentationState) -> DocumentationState:
    """
    Analyzes each batch and identifies knowledge gaps that require queries to the knowledge graph.
    For each batch, generates a list of potential queries that could enhance understanding.
    """
    llm = state["llm"]
    batches = state.get("batches", [])
    repo_description = state.get("repo_description", "")
    repo_info = state.get("repo_info", {})

    # Initialize KG query lists for each batch
    kg_queries = []

    for idx, batch in enumerate(batches):
        batch_files = [module["file_path"] for module in batch]
        batch_sample = "\n".join([f"- {file}" for file in batch_files[:5]])
        if len(batch_files) > 5:
            batch_sample += f"\n- ... and {len(batch_files) - 5} more files"

        # Collect relationships for this batch
        batch_relationships = []
        for module in batch:
            file_path = module["file_path"]
            dependencies = module.get("dependencies", [])
            if dependencies:
                deps_str = ", ".join(dependencies[:5])
                if len(dependencies) > 5:
                    deps_str += f", and {len(dependencies) - 5} more"
                batch_relationships.append(f"- {file_path} depends on: {deps_str}")

            classes = module.get("classes", [])
            functions = module.get("functions", [])
            if classes or functions:
                components = []
                if classes:
                    components.append(f"{len(classes)} classes")
                if functions:
                    components.append(f"{len(functions)} functions")
                batch_relationships.append(f"- {file_path} contains: {', '.join(components)}")

        batch_relationships_text = "\n".join(batch_relationships[:10])
        if len(batch_relationships) > 10:
            batch_relationships_text += f"\n- ... and {len(batch_relationships) - 10} more relationships"

        # Generate queries for this batch
        prompt = f"""
You are analyzing a codebase to create documentation. 
Repository: {repo_info.get('name', 'Unknown')}
Description: {repo_description}

You are looking at batch {idx + 1} of files that includes:
{batch_sample}

Known relationships:
{batch_relationships_text}

Your task is to identify 3-4 specific questions that would help you better understand these files and their relationships.
Generate questions that would be useful to query against a knowledge graph of the codebase.
Focus on questions about:
1. How these components relate to each other or to other parts of the codebase
2. Data or control flow between modules
3. Key architectural patterns and design decisions
4. Hidden dependencies or potential coupling points

Format your response as a JSON list of questions only. Example:
["What are the main entry points in this module group?", "How does module X communicate with module Y?"]
"""
        try:
            response = llm.invoke(prompt)

            # Try to extract JSON list from response using basic string operations
            content = response.content
            start_idx = content.find('[')
            end_idx = content.rfind(']') + 1

            if start_idx >= 0 and end_idx > start_idx:
                json_content = content[start_idx:end_idx]
                try:
                    batch_queries = json.loads(json_content)
                    if isinstance(batch_queries, list) and len(batch_queries) > 0:
                        kg_queries.append({
                            "batch_index": idx,
                            "files": batch_files,
                            "queries": batch_queries
                        })
                except json.JSONDecodeError:
                    # If JSON parsing fails, extract questions manually
                    questions = []
                    potential_questions = content[start_idx:end_idx].split("\",")

                    for q in potential_questions:
                        q = q.strip().strip('"[]').strip()
                        if q:
                            questions.append(q)

                    if questions:
                        kg_queries.append({
                            "batch_index": idx,
                            "files": batch_files,
                            "queries": questions
                        })

            logger.info(
                f"Generated {len(kg_queries[-1]['queries'] if kg_queries else 0)} KG queries for batch {idx + 1}")
        except Exception as e:
            logger.error(f"Error generating KG queries for batch {idx + 1}: {e}")

    state["kg_queries"] = kg_queries
    return state


def execute_kg_queries(state: DocumentationState) -> DocumentationState:
    """
    Executes the knowledge graph queries identified in the previous step
    and collects the results to enhance context for documentation generation.
    Uses the reflection_bot to get natural language insights from the knowledge graph.
    """
    kg_queries = state.get("kg_queries", [])
    kg_context = []

    # Initialize tracking of asked questions if not already present
    if "asked_questions" not in state:
        state["asked_questions"] = []
    if "unanswered_questions" not in state:
        state["unanswered_questions"] = []

    # Get the reflection bot for querying the knowledge graph
    reflection_bot = get_bot()

    for batch_queries in kg_queries:
        batch_index = batch_queries["batch_index"]
        batch_context = {
            "batch_index": batch_index,
            "files": batch_queries["files"],
            "query_results": []
        }

        for query in batch_queries["queries"]:
            # Skip if we've already asked this question
            if query in state["asked_questions"]:
                logger.info(f"Skipping previously asked question: {query}")
                continue

            # Add to asked questions
            state["asked_questions"].append(query)

            try:
                # Query the knowledge graph using the reflection bot
                answer = reflection_bot.analyze(query=query)

                # Process the answer
                if isinstance(answer, AIMessage):
                    answer_content = answer.content
                else:
                    answer_content = str(answer)

                # Check if the answer is useful (not empty or "I don't know")
                is_useful = True
                empty_responses = [
                    "i don't know", "i'm not sure", "cannot determine",
                    "no information", "insufficient information", "unclear",
                    "not enough context", "unable to determine"
                ]

                lower_answer = answer_content.lower()
                if any(phrase in lower_answer for phrase in empty_responses) or len(answer_content.strip()) < 20:
                    is_useful = False
                    # Track unanswered question
                    state["unanswered_questions"].append({
                        "question": query,
                        "context": f"Batch {batch_index + 1} query"
                    })
                    logger.info(f"Question couldn't be answered: {query}")

                if is_useful:
                    batch_context["query_results"].append({
                        "query": query,
                        "result": answer_content
                    })

                    logger.info(f"Successfully executed KG query: {query}")
            except Exception as e:
                logger.error(f"Error executing KG query '{query}': {e}")
                # Track error as unanswered question
                state["unanswered_questions"].append({
                    "question": query,
                    "context": f"Batch {batch_index + 1} query",
                    "error": str(e)
                })

        kg_context.append(batch_context)

    state["kg_context"] = kg_context
    return state


def process_batches(state: DocumentationState) -> DocumentationState:
    """
    For each batch, concatenates the file details and calls the LLM to generate a high-level summary.
    The prompt instructs the LLM to produce summaries with topics and subtopics.
    Now enhanced with knowledge graph context for better understanding.
    The resulting summaries are stored in state["batch_summaries"].
    """
    llm = state["llm"]
    repo_description = state.get("repo_description", "")
    repo_info = state.get("repo_info", {})
    kg_context = state.get("kg_context", [])
    batch_summaries = []

    # Add repo description to the prompt if available
    repo_context = ""
    if repo_description:
        repo_context = f"Repository Description: {repo_description}\n\n"
    if repo_info:
        repo_context += f"Repository Info: {repo_info.get('name', '')} ({repo_info.get('language', '')})\n" \
                        f"File count: {repo_info.get('file_count', 0)}\n\n"

    for idx, batch in enumerate(state.get("batches", []), start=1):
        # Find relevant KG context for this batch
        batch_kg_context = ""
        for context in kg_context:
            if context["batch_index"] == idx - 1:  # Adjust for 0-based indexing in kg_context
                batch_kg_context = "Additional Knowledge Graph Insights:\n"
                for qr in context["query_results"]:
                    batch_kg_context += f"Q: {qr['query']}\nA: {qr['result']}\n\n"
                break

        prompt_template = (
            f"{repo_context}Based on the following module details and additional knowledge graph insights, "
            "generate a final aggregated summary of the high-level projects "
            "and their significant subtopics. Combine the information into one coherent overview. "
            "For each project, include a topic line with a 2–3 sentence summary and a list of associated files, "
            "and under that, list any significant subtopics with a 2–3 sentence brief summary and list of files associated. "
            "Pay special attention to the relationships between components and how they fit into the overall architecture. "
            "Return the output as plain text with no additional formatting.\n\n"
            "Format example:\n"
            "Overall summary paragraphs...\n\n"
            "Key Projects in the Codebase:\n"
            "1. Topic: Project Alpha – This project does ... . Files: file1.py, file2.py.\n"
            "  1.1 Sub-Topic: Module X – This module handles ... . Files: file3.py, file4.py.\n\n"
            "  1.2 Sub-Topic: Module Y – This module manages ... . Files: file5.py, file6.py.\n\n"
            "2. Topic: Project Beta – This project does ... . Files: file7.py, file8.py.\n"
            "  2.1 Sub-Topic: Module Z – This module handles ... . Files: file9.py, file10.py.\n\n"
            f"{batch_kg_context}\n"
            "Batch Summaries:\n"
        )

        batch_text = ""
        for module in batch:
            dependencies_text = ""
            if module.get("dependencies"):
                dependencies_text = f"\nDependencies: {', '.join(module['dependencies'][:5])}"
                if len(module["dependencies"]) > 5:
                    dependencies_text += f" and {len(module['dependencies']) - 5} more"

            components_text = ""
            if module.get("classes") or module.get("functions"):
                classes = module.get("classes", [])
                functions = module.get("functions", [])
                components = []
                if classes:
                    components.append(f"{len(classes)} classes: {', '.join(classes[:3])}" +
                                      (f" and {len(classes) - 3} more" if len(classes) > 3 else ""))
                if functions:
                    components.append(f"{len(functions)} functions: {', '.join(functions[:3])}" +
                                      (f" and {len(functions) - 3} more" if len(functions) > 3 else ""))
                components_text = f"\nComponents: {'; '.join(components)}"

            batch_text += f"File: {module['file_path']}{dependencies_text}{components_text}\nContent: {module['content']}\n\n"

        prompt = f"{prompt_template}Batch {idx}:\n{batch_text}"
        try:
            response = llm.invoke(prompt)
            batch_summary = response.content
            batch_summaries.append(batch_summary)
            logger.info(f"Processed batch {idx} with {len(batch)} files and KG insights.")
        except Exception as e:
            logger.error(f"Error processing batch {idx}: {e}")
            batch_summaries.append(f"Error processing batch {idx}: {e}")
    state["batch_summaries"] = batch_summaries
    return state


def generate_mermaid_graph(state: DocumentationState) -> DocumentationState:
    """
    Generates a mermaid graph visualization of topics and their relationships.
    Creates a mermaid graph definition and saves it to S3 in the same location as the Markdown file.
    """
    import json
    import boto3
    import os
    from urllib.parse import quote

    s3_bucket = os.environ.get("S3_BUCKET_NAME")
    cognito_user_id = os.getenv("COGNITO_USER_ID")
    repo_name = os.getenv("REPO_NAME")
    repo_owner = os.getenv("REPO_OWNER")

    topics = []
    connections = []

    # Get topics from structured summary if available
    final_summary_text = state.get("final_summary", "")
    structured_summary = parse_final_summary(final_summary_text)
    codebase_doc = structured_summary.get("codebase_documentation", {})

    topics_from_summary = codebase_doc.get("topics", [])
    if topics_from_summary:
        for topic in topics_from_summary:
            topic_name = topic.get("topic", "Unknown Topic")
            topics.append(topic_name)

            # Add subtopics and their connections to the main topic
            for subtopic in topic.get("sub_topics", []):
                subtopic_name = subtopic.get("sub_topic", "Unknown Subtopic")
                topics.append(subtopic_name)
                connections.append((topic_name, subtopic_name, "contains"))

    # If no topics found in the summary, try to use identified_topics
    if not topics and "identified_topics" in state:
        for topic in state.get("identified_topics", []):
            topic_name = topic.get("topic", "Unknown Topic")
            topics.append(topic_name)

            # Add subtopics and their connections to the main topic
            for subtopic in topic.get("sub_topics", []):
                subtopic_name = subtopic.get("sub_topic", "Unknown Subtopic")
                topics.append(subtopic_name)
                connections.append((topic_name, subtopic_name, "contains"))

    # Add topic connections from the topic_connections list
    for connection in state.get("topic_connections", []):
        topic1 = connection.get("topic1", "")
        topic2 = connection.get("topic2", "")
        if topic1 and topic2:
            # Extract a short label from the connection description
            conn_text = connection.get("connection", "related to")

            # Try to extract a meaningful relationship label (first 20 chars)
            if len(conn_text) > 30:
                conn_text = conn_text[:30].strip() + "..."

            connections.append((topic1, topic2, conn_text))

    # Also add connections from the structured summary
    topic_connections = codebase_doc.get("topic_connections", [])
    if topic_connections:
        # For each connection text, try to identify which topics it connects
        for conn_text in topic_connections:
            # Find which topics are mentioned in this connection text
            mentioned_topics = []
            for topic_name in topics:
                if topic_name in conn_text:
                    mentioned_topics.append(topic_name)

            # If we found at least two topics, add a connection
            if len(mentioned_topics) >= 2:
                connections.append((mentioned_topics[0], mentioned_topics[1], "interacts with"))

    # Generate unique node IDs by sanitizing topic names
    node_map = {}
    for i, topic in enumerate(set(topics)):
        safe_id = f"topic{i}"
        node_map[topic] = safe_id

    # Create the mermaid graph definition
    mermaid_lines = ["graph TD"]

    # Add nodes
    for topic, node_id in node_map.items():
        # Escape quotes and apostrophes in topic names
        safe_topic = topic.replace('"', '\\"').replace("'", "\\'")
        mermaid_lines.append(f'  {node_id}["{safe_topic}"]')

    # Add edges
    for source, target, label in connections:
        if source in node_map and target in node_map:
            source_id = node_map[source]
            target_id = node_map[target]
            # Escape quotes and apostrophes in labels
            safe_label = label.replace('"', '\\"').replace("'", "\\'")
            mermaid_lines.append(f'  {source_id} -->|"{safe_label}"| {target_id}')

    # Join all lines to create the complete mermaid definition
    mermaid_content = "\n".join(mermaid_lines)
    state["mermaid_graph"] = mermaid_content

    # If S3 bucket is configured, save the mermaid definition
    if s3_bucket:
        s3_client = boto3.client("s3")

        try:
            # Save mermaid definition
            mermaid_key = f"{cognito_user_id}/{repo_name}/{repo_owner}/codebase/topic_relationships.mmd"
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=mermaid_key,
                Body=mermaid_content.encode("utf-8"),
                ContentType="text/plain"
            )
            logger.info(f"Uploaded mermaid graph definition to s3://{s3_bucket}/{mermaid_key}")

            # Create an HTML file with embedded mermaid that renders the graph
            html_content = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Codebase Topic Relationships</title>
                <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
                <script>
                    mermaid.initialize({{
                        startOnLoad: true,
                        theme: 'default',
                        flowchart: {{
                            useMaxWidth: false,
                            htmlLabels: true
                        }}
                    }});
                </script>
                <style>
                    body {{
                        font-family: Arial, sans-serif;
                        margin: 20px;
                    }}
                    .mermaid {{
                        overflow: auto;
                    }}
                    h1 {{
                        color: #333;
                    }}
                </style>
            </head>
            <body>
                <h1>Codebase Topic Relationships</h1>
                <div class="mermaid">
                {mermaid_content}
                </div>
            </body>
            </html>
            """

            html_key = f"{cognito_user_id}/{repo_name}/{repo_owner}/codebase/topic_relationships.html"
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=html_key,
                Body=html_content.encode("utf-8"),
                ContentType="text/html"
            )
            logger.info(f"Uploaded HTML with mermaid graph to s3://{s3_bucket}/{html_key}")

            # Create a link to an image rendering service that renders mermaid to SVG
            # Note: This uses mermaid.ink public service as an example
            # For production, you might want to use a private rendering service
            encoded_mermaid = quote(mermaid_content)
            # Store the image URL in the state so it can be included in the markdown
            state["mermaid_image_url"] = f"https://mermaid.ink/svg/{encoded_mermaid}"

        except Exception as e:
            logger.error(f"Error uploading mermaid graph to S3: {e}")

    return state


def enhance_markdown_with_graph(state: DocumentationState) -> DocumentationState:
    """
    Enhances the markdown report by making it longer and adding the mermaid graph visualization.
    """
    # Get existing metadata and structured summary
    final_summary_text = state.get("final_summary", "")
    structured_summary = parse_final_summary(final_summary_text)
    codebase_doc = structured_summary.get("codebase_documentation", {})

    metadata = {
        "repository": state.get("repo_info", {}),
        "generated_at": state.get("timestamp", ""),
        "analyzed_modules_count": len(state.get("modules", [])),
        "batch_count": len(state.get("batches", []))
    }

    # Generate a more detailed markdown with additional sections
    markdown = []

    # Title and metadata section
    markdown.append("# Codebase Documentation Summary\n")

    if metadata:
        markdown.append("## Metadata\n")
        if "repository" in metadata:
            repo = metadata["repository"]
            markdown.append(f"**Repository:** {repo.get('name', 'Unknown')}\n")
            markdown.append(f"**Language:** {repo.get('language', 'Unknown')}\n")
            markdown.append(f"**Total Files:** {repo.get('file_count', 0)}\n")

        if "generated_at" in metadata:
            markdown.append(f"**Generated At:** {metadata['generated_at']}\n")

        if "analyzed_modules_count" in metadata:
            markdown.append(f"**Analyzed Modules:** {metadata['analyzed_modules_count']}\n")

        markdown.append("\n")

    # Overall summary
    overall_summary = codebase_doc.get("overall_summary", "")
    if overall_summary:
        markdown.append("## Overall Summary\n")
        markdown.append(overall_summary + "\n\n")

    # Add visualization section with the mermaid graph
    markdown.append("## Topic Relationships Visualization\n")

    if "mermaid_image_url" in state:
        markdown.append(f"![Topic Relationships Visualization]({state['mermaid_image_url']})\n\n")
        markdown.append("This diagram shows the relationships between key topics and components in the codebase. ")
        markdown.append("Main topics are connected to their subtopics, and connections between different ")
        markdown.append("components are shown with labeled edges that describe the nature of their relationship.\n\n")
    else:
        # Embed the mermaid code directly if we don't have an image URL
        mermaid_graph = state.get("mermaid_graph", "")
        if mermaid_graph:
            markdown.append("```mermaid\n")
            markdown.append(mermaid_graph + "\n")
            markdown.append("```\n\n")

    # Enhanced key projects section
    markdown.append("## Key Projects in the Codebase\n")

    topics = codebase_doc.get("topics", [])
    for topic in topics:
        topic_name = topic.get("topic", "Unknown")
        markdown.append(f"### {topic_name}\n")

        # Enhanced topic summary with more details
        summary = topic.get("summary", "")
        markdown.append(f"{summary}\n\n")

        # Add technical details about files
        files = topic.get("files", [])
        if files:
            markdown.append("#### Associated Files\n")
            for file in files:
                markdown.append(f"- `{file}`\n")
            markdown.append("\n")

        # Add more detailed explanation about this topic's role
        markdown.append("#### Role in the Codebase\n")
        markdown.append(f"The {topic_name} component serves as a crucial part of the system, ")
        markdown.append("handling specific responsibilities and interacting with other components. ")
        markdown.append("Understanding this module is essential for maintaining and extending the codebase.\n\n")

        # Sub-topics with enhanced descriptions
        subtopics = topic.get("sub_topics", [])
        if subtopics:
            markdown.append("#### Sub-Components\n")
            for subtopic in subtopics:
                subtopic_name = subtopic.get("sub_topic", "Unknown")
                markdown.append(f"##### {subtopic_name}\n")

                subtopic_summary = subtopic.get("summary", "")
                markdown.append(f"{subtopic_summary}\n\n")

                # Add files associated with this subtopic
                subtopic_files = subtopic.get("files", [])
                if subtopic_files:
                    markdown.append("Files:\n")
                    for file in subtopic_files:
                        markdown.append(f"- `{file}`\n")
                    markdown.append("\n")

    # Topic connections section with more detailed explanations
    markdown.append("## Topic Connections\n")
    markdown.append("Understanding how different components of the codebase interact is crucial for ")
    markdown.append("maintaining the system and implementing new features. The following section details ")
    markdown.append("the key relationships and dependencies between major components.\n\n")

    connections = codebase_doc.get("topic_connections", [])
    if connections:
        for connection in connections:
            # Convert bullet points if they exist
            if connection.startswith('-') or connection.startswith('*'):
                markdown.append(connection + "\n\n")
            else:
                markdown.append("- " + connection + "\n\n")

            # Try to find which topics this connection might be about
            mentioned_topics = []
            for topic in topics:
                if topic.get("topic", "") in connection:
                    mentioned_topics.append(topic.get("topic", ""))

            # Add an explanation of the importance of this connection
            if len(mentioned_topics) >= 2:
                markdown.append(f"  This connection between {mentioned_topics[0]} and {mentioned_topics[1]} ")
                markdown.append("represents a key architectural decision in the codebase. Understanding this ")
                markdown.append("relationship is important for maintaining consistency when making changes.\n\n")

    # Add code architecture patterns section (new)
    markdown.append("## Architectural Patterns\n")
    markdown.append("Based on the analysis of the codebase, several architectural patterns and principles ")
    markdown.append("have been identified. These patterns help explain the overall structure and design ")
    markdown.append("philosophy of the system.\n\n")

    # Try to infer patterns from the module structure and connections
    markdown.append("### Observed Patterns\n")

    # Determine if there might be a layered architecture
    if any("api" in topic.get("topic", "").lower() for topic in topics) and any(
            "model" in topic.get("topic", "").lower() for topic in topics):
        markdown.append("#### Layered Architecture\n")
        markdown.append("The codebase appears to follow a layered architecture pattern, with clear separation ")
        markdown.append("between API layers, business logic, and data models. This promotes separation of concerns ")
        markdown.append("and makes the system more maintainable.\n\n")

    # Look for potential microservices or component-based architecture
    if len(topics) > 3:
        markdown.append("#### Component-Based Design\n")
        markdown.append("The system is organized into distinct components, each with its own responsibility. ")
        markdown.append("This suggests a component-based design approach that facilitates independent ")
        markdown.append("development and testing of different parts of the system.\n\n")

    # Check for dependency injection patterns
    if any("factory" in str(topic).lower() or "provider" in str(topic).lower() for topic in topics):
        markdown.append("#### Dependency Injection\n")
        markdown.append("Evidence of dependency injection patterns can be seen in the codebase, which ")
        markdown.append("promotes loose coupling between components and improves testability.\n\n")

    # Add development guidelines section (new)
    markdown.append("## Development Guidelines\n")
    markdown.append("Based on the analysis of the codebase, the following guidelines are recommended ")
    markdown.append("for developers working with this system:\n\n")

    markdown.append("1. **Understand Component Boundaries**: Before making changes, understand which components ")
    markdown.append("   are affected and their relationships with other parts of the system.\n\n")

    markdown.append("2. **Follow Existing Patterns**: When adding new functionality, follow the established ")
    markdown.append("   architectural patterns and coding conventions observed in the codebase.\n\n")

    markdown.append("3. **Consider Dependencies**: Be mindful of the dependencies between components to ")
    markdown.append("   avoid introducing circular dependencies or tight coupling.\n\n")

    markdown.append("4. **Documentation Updates**: When making significant changes, update this documentation ")
    markdown.append("   to reflect the new structure and relationships.\n\n")

    # Add unanswered questions section if provided
    if "unanswered_questions" in state and len(state["unanswered_questions"]) > 0:
        markdown.append("\n## Open Questions\n")
        markdown.append(
            "The following questions about the codebase could not be fully answered with the available information. They represent areas that might benefit from further investigation:\n\n")

        for i, q in enumerate(state["unanswered_questions"], 1):
            markdown.append(f"### Question {i}\n")
            markdown.append(f"**Question:** {q.get('question', 'Unknown')}\n")
            if 'context' in q:
                markdown.append(f"**Context:** {q.get('context', '')}\n")
            markdown.append("\n")

    # Add a conclusion section (new)
    markdown.append("## Conclusion\n")
    markdown.append("This documentation provides a comprehensive overview of the codebase structure, ")
    markdown.append("key components, and their relationships. It serves as a starting point for developers ")
    markdown.append("to understand the system architecture and make informed decisions when extending or ")
    markdown.append("maintaining the codebase.\n\n")

    markdown.append("Regular updates to this documentation are recommended as the codebase evolves to ")
    markdown.append("ensure it remains an accurate representation of the system architecture.")

    # Update the markdown summary in the state
    state["enhanced_markdown"] = "\n".join(markdown)

    # If S3 bucket is configured, save the enhanced markdown
    s3_bucket = os.environ.get("S3_BUCKET_NAME")
    if s3_bucket:
        cognito_user_id = os.getenv("COGNITO_USER_ID")
        repo_name = os.getenv("REPO_NAME")
        repo_owner = os.getenv("REPO_OWNER")

        try:
            s3_client = boto3.client("s3")
            markdown_key = f"{cognito_user_id}/{repo_name}/{repo_owner}/codebase/enhanced_documentation.md"

            s3_client.put_object(
                Bucket=s3_bucket,
                Key=markdown_key,
                Body=state["enhanced_markdown"].encode("utf-8"),
                ContentType="text/markdown"
            )
            logger.info(f"Uploaded enhanced Markdown documentation to s3://{s3_bucket}/{markdown_key}")
        except Exception as e:
            logger.error(f"Error uploading enhanced markdown to S3: {e}")

    return state


def extract_topics_from_summaries(state: DocumentationState) -> DocumentationState:
    """
    Analyzes the batch summaries to extract key topics and their associated files.
    This helps identify topics across batches to better understand cross-batch relationships.
    Also identifies and organizes sub-topics under their parent topics.
    """
    llm = state["llm"]
    batch_summaries = state.get("batch_summaries", [])

    # Combine all summaries into one text for analysis
    all_summaries = "\n\n===BATCH SEPARATOR===\n\n".join(batch_summaries)

    prompt = """
Analyze the following batch summaries from a codebase documentation process. 
Each summary section is separated by "===BATCH SEPARATOR===" and represents a different set of files.

Your task is to identify the main topics/projects and their sub-topics mentioned across all batches.
For each MAIN TOPIC:
1. Provide a descriptive name (without any numbering prefix)
2. List the associated files
3. Briefly summarize its purpose
4. Identify which batches mention this topic
5. Identify any SUB-TOPICS that belong to this main topic

For each SUB-TOPIC:
1. Provide a descriptive name (without any numbering prefix)
2. List the associated files (which may differ from the parent topic)
3. Briefly summarize its specific purpose
4. Identify which batches mention this sub-topic

Be thorough in your extraction of topics and their hierarchical relationships. Make sure to:
- Clearly distinguish between main topics and their sub-topics
- Extract ALL files associated with each topic and sub-topic
- Do not miss any major components of the codebase
- Ensure all identified topics have files associated with them

Return your analysis as a JSON object with this structure:
{
  "main_topics": [
    {
      "topic": "Name of main topic/project",
      "summary": "Brief description of what this topic/project does",
      "files": ["file1.py", "file2.py"],
      "mentioned_in_batches": [1, 3],
      "sub_topics": [
        {
          "topic": "Name of sub-topic",
          "summary": "Brief description of what this sub-topic does",
          "files": ["file3.py", "file4.py"],
          "mentioned_in_batches": [1]
        }
      ]
    }
  ]
}

Note: It's critical that each topic and sub-topic has at least one file associated with it, and that the "files" arrays are not empty.

Here are the batch summaries:
"""
    prompt += all_summaries

    try:
        response = llm.invoke(prompt)

        # Use a simple string-based approach to find the JSON content
        content = response.content
        start_idx = content.find('{')
        end_idx = content.rfind('}') + 1

        # Check if we found valid JSON markers
        if start_idx >= 0 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            try:
                topics_data = json.loads(json_str)

                # Extract main topics and their sub-topics
                if "main_topics" in topics_data:
                    main_topics = topics_data["main_topics"]

                    # Convert to the format expected by the rest of the system
                    topics = []
                    for main_topic in main_topics:
                        if main_topic.get("files") and len(main_topic.get("files", [])) > 0:
                            # Include the main topic
                            topic = {
                                "topic": main_topic.get("topic", "Unknown Topic"),
                                "summary": main_topic.get("summary", ""),
                                "files": main_topic.get("files", []),
                                "mentioned_in_batches": main_topic.get("mentioned_in_batches", []),
                                "sub_topics": []
                            }

                            # Process sub-topics
                            for sub_topic in main_topic.get("sub_topics", []):
                                if sub_topic.get("files") and len(sub_topic.get("files", [])) > 0:
                                    topic["sub_topics"].append({
                                        "sub_topic": sub_topic.get("topic", "Unknown Sub-topic"),
                                        "summary": sub_topic.get("summary", ""),
                                        "files": sub_topic.get("files", []),
                                        "mentioned_in_batches": sub_topic.get("mentioned_in_batches", [])
                                    })

                            topics.append(topic)

                    if topics:
                        state["identified_topics"] = topics
                        logger.info(
                            f"Extracted {len(topics)} main topics with {sum(len(t.get('sub_topics', [])) for t in topics)} sub-topics")
                    else:
                        # Fallback to the old extraction if no valid topics found
                        logger.warning(
                            "No valid topics with files found in the new format, attempting alternative extraction")
                        state = extract_topics_from_summaries_fallback(state)
                else:
                    # If "main_topics" not found, try the fallback
                    logger.warning("'main_topics' key not found in JSON, attempting alternative extraction")
                    state = extract_topics_from_summaries_fallback(state)
            except json.JSONDecodeError:
                logger.error("Failed to parse JSON from LLM response for topic extraction")
                state = extract_topics_from_summaries_fallback(state)
        else:
            logger.warning("No JSON found in LLM response for topic extraction")
            state = extract_topics_from_summaries_fallback(state)

    except Exception as e:
        logger.error(f"Error extracting topics from summaries: {e}")
        state = extract_topics_from_summaries_fallback(state)

    return state


def extract_topics_from_summaries_fallback(state: DocumentationState) -> DocumentationState:
    """
    Alternative method for topic extraction that attempts to identify hierarchical relationships
    between topics based on numbering patterns.
    """
    llm = state["llm"]
    batch_summaries = state.get("batch_summaries", [])

    # Combine all summaries into one text for analysis
    all_summaries = "\n\n===BATCH SEPARATOR===\n\n".join(batch_summaries)

    prompt = """
Analyze the following batch summaries from a codebase documentation process. 
Each summary section is separated by "===BATCH SEPARATOR===" and represents a different set of files.

Your task is to identify the main topics/projects mentioned across all batches.
For each topic:
1. Provide a name
2. List the associated files
3. Briefly summarize its purpose
4. Identify which batches mention this topic

Be thorough in your extraction of topics. Make sure to:
- Identify topics even if they span multiple batches
- Extract ALL files associated with each topic
- Do not miss any major components of the codebase
- Ensure all identified topics have files associated with them

Return your analysis as a JSON array of topics with this structure:
[
  {
    "topic": "Name of topic/project",
    "summary": "Brief description of what this topic/project does",
    "files": ["file1.py", "file2.py"],
    "mentioned_in_batches": [1, 3]
  }
]

Note: It's critical that each topic has at least one file associated with it, and that the "files" array is not empty.

Here are the batch summaries:
"""
    prompt += all_summaries

    try:
        response = llm.invoke(prompt)

        # Use a simple string-based approach to find the JSON content
        content = response.content
        start_idx = content.find('[')
        end_idx = content.rfind(']') + 1

        # Check if we found valid JSON markers
        if start_idx >= 0 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            try:
                extracted_topics = json.loads(json_str)

                # Validate that each topic has files
                valid_topics = []
                for topic in extracted_topics:
                    if topic.get("files") and len(topic.get("files", [])) > 0:
                        valid_topics.append(topic)
                    else:
                        logger.warning(f"Discarding topic '{topic.get('topic', 'Unknown')}' because it has no files")

                if not valid_topics and extracted_topics:
                    # If we found topics but none have files, try to fix them
                    logger.warning("No valid topics with files found, attempting repair")
                    repaired_topics = repair_topics(state, extracted_topics)

                    # Try to identify main topics and sub-topics from the repaired topics
                    organized_topics = simple_topic_organizer(repaired_topics)
                    state["identified_topics"] = organized_topics
                    logger.info(f"Repaired and extracted {len(organized_topics)} topics from batch summaries")
                else:
                    # Organize the valid topics into a hierarchical structure
                    organized_topics = simple_topic_organizer(valid_topics)
                    state["identified_topics"] = organized_topics
                    logger.info(f"Extracted and organized {len(organized_topics)} topics from batch summaries")
            except json.JSONDecodeError:
                logger.error("Failed to parse JSON from LLM response for topic extraction")
                state["identified_topics"] = []
        else:
            logger.warning("No JSON found in LLM response for topic extraction")
            state["identified_topics"] = []

    except Exception as e:
        logger.error(f"Error extracting topics from summaries: {e}")
        state["identified_topics"] = []

    return state


def repair_topics(state: DocumentationState, broken_topics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Attempts to repair topics that have missing files by querying the knowledge graph.
    Also attempts to identify hierarchical relationships between topics.
    """
    driver = state["driver"]
    reflection_bot = get_bot()
    repaired_topics = []

    for topic in broken_topics:
        topic_name = topic.get("topic", "Unknown topic")
        topic_summary = topic.get("summary", "")

        # If this topic already has files, just include it
        if topic.get("files") and len(topic.get("files", [])) > 0:
            repaired_topics.append(topic)
            continue

        # Generate a query to find files related to this topic
        query = f"What files in the codebase are related to {topic_name}? List specific file paths."

        try:
            # Add to asked questions
            if "asked_questions" in state:
                state["asked_questions"].append(query)

            # Ask the reflection bot
            answer = reflection_bot.analyze(query=query)

            # Process the answer
            if isinstance(answer, AIMessage):
                answer_content = answer.content
            else:
                answer_content = str(answer)

            # Extract file paths from the answer text
            file_paths = []
            lines = answer_content.split('\n')
            for line in lines:
                line = line.strip()
                if '.' in line:  # Simple check for file paths - they typically contain a dot
                    parts = line.split()
                    for part in parts:
                        if '.' in part:
                            # Clean up the part by removing common non-filename characters
                            clean_part = part.strip(',.()[]"\'`')
                            if clean_part:
                                file_paths.append(clean_part)

            # If we find paths, use them
            if file_paths:
                topic["files"] = file_paths
                repaired_topics.append(topic)
                logger.info(f"Repaired topic '{topic_name}' with {len(file_paths)} files")
                continue

            # If we didn't find specific paths, try a direct Neo4j query
            query = """
            MATCH (m:MODULE)
            WHERE m.file_path CONTAINS $topic_term
            RETURN m.file_path AS file_path
            LIMIT 5
            """

            # Extract search terms from the topic name
            search_terms = []
            for term in topic_name.split():
                if len(term) > 3:
                    search_terms.append(term.lower())

            if search_terms:
                with driver.session() as session:
                    files = []
                    for term in search_terms:
                        result = session.run(query, topic_term=term)
                        for record in result:
                            files.append(record["file_path"])

                    if files:
                        # Add files to the topic
                        topic["files"] = files
                        repaired_topics.append(topic)
                        logger.info(f"Repaired topic '{topic_name}' with {len(files)} files from direct KG query")
                        continue

            # Last resort: look for words that might be file names in the answer
            all_words = answer_content.split()
            potential_files = []
            for word in all_words:
                word = word.strip(',.()[]"\'`')
                if len(word) > 3 and '.' not in word and '_' in word:  # Typical module naming pattern
                    potential_files.append(word)

            if potential_files:
                # Use potential file names (without extensions)
                topic["files"] = list(set(potential_files))[:5]  # Limit to 5 unique names
                repaired_topics.append(topic)
                logger.info(f"Repaired topic '{topic_name}' with {len(topic['files'])} potential file names")
            else:
                logger.warning(f"Could not find files for topic '{topic_name}'")
        except Exception as e:
            logger.error(f"Error repairing topic '{topic_name}': {e}")

    # If we still have no topics with files, create a fallback topic using all files
    if not repaired_topics:
        logger.warning("No topics could be repaired, creating fallback topic")

        # Get all module file paths
        all_files = []
        for module in state.get("modules", []):
            all_files.append(module["file_path"])

        if all_files:
            fallback_topic = {
                "topic": "Codebase Overview",
                "summary": "An overview of the entire codebase based on available files.",
                "files": all_files[:20],  # Limit to first 20 files to avoid overwhelming
                "mentioned_in_batches": list(range(1, len(state.get("batch_summaries", [])) + 1))
            }
            repaired_topics.append(fallback_topic)
            logger.info(f"Created fallback topic with {len(fallback_topic['files'])} files")

    return repaired_topics


def analyze_topic_connections(state: DocumentationState) -> DocumentationState:
    """
    Analyzes connections between identified topics by querying the knowledge graph.
    Uses the reflection_bot to get insights about how different parts of the codebase interact.
    """
    identified_topics = state.get("identified_topics", [])
    reflection_bot = get_bot()
    topic_connections = []

    # Initialize tracking of asked questions if not already present
    if "asked_questions" not in state:
        state["asked_questions"] = []
    if "unanswered_questions" not in state:
        state["unanswered_questions"] = []

    if not identified_topics or len(identified_topics) <= 1:
        logger.warning("Not enough topics identified to analyze connections")
        state["topic_connections"] = []
        return state

    # Generate pairs of topics to analyze connections between
    for i in range(len(identified_topics)):
        for j in range(i + 1, len(identified_topics)):
            topic1 = identified_topics[i]
            topic2 = identified_topics[j]

            # Get some representative files from each topic
            files1 = topic1.get("files", [])[:3]  # Up to 3 files from topic 1
            files2 = topic2.get("files", [])[:3]  # Up to 3 files from topic 2

            if not files1 or not files2:
                continue

            # Generate a question about the connection between these topics
            query = f"How do the components in {topic1['topic']} (files: {', '.join(files1)}) interact or connect with components in {topic2['topic']} (files: {', '.join(files2)})? What data or control flow exists between them?"

            # Check if we've already asked this question
            if query in state["asked_questions"]:
                logger.info(f"Skipping previously asked question: {query}")
                continue

            # Add to asked questions
            state["asked_questions"].append(query)

            try:
                # Query the knowledge graph using the reflection bot
                answer = reflection_bot.analyze(query=query)

                # Process the answer
                if isinstance(answer, AIMessage):
                    answer_content = answer.content
                else:
                    answer_content = str(answer)

                # Check if the answer is useful (not empty or "I don't know")
                is_useful = True
                empty_responses = [
                    "i don't know", "i'm not sure", "cannot determine",
                    "no information", "insufficient information", "unclear",
                    "not enough context", "unable to determine"
                ]

                lower_answer = answer_content.lower()
                if any(phrase in lower_answer for phrase in empty_responses) or len(answer_content.strip()) < 20:
                    is_useful = False
                    # Track unanswered question
                    state["unanswered_questions"].append({
                        "question": query,
                        "context": f"Connection between {topic1['topic']} and {topic2['topic']}"
                    })
                    logger.info(
                        f"Question about connection between '{topic1['topic']}' and '{topic2['topic']}' couldn't be answered")

                if is_useful:
                    # Add to topic connections
                    topic_connections.append({
                        "topic1": topic1["topic"],
                        "topic2": topic2["topic"],
                        "connection": answer_content
                    })

                    logger.info(f"Analyzed connection between '{topic1['topic']}' and '{topic2['topic']}'")
            except Exception as e:
                logger.error(f"Error analyzing connection between topics: {e}")
                # Track error as unanswered question
                state["unanswered_questions"].append({
                    "question": query,
                    "context": f"Connection between {topic1['topic']} and {topic2['topic']}",
                    "error": str(e)
                })

    state["topic_connections"] = topic_connections
    return state


def aggregate_batches(state: DocumentationState) -> DocumentationState:
    """
    Aggregates the individual batch summaries into one global summary string.
    """
    global_summary = "\n\n".join(state.get("batch_summaries", []))
    state["global_summary"] = global_summary
    logger.info("Aggregated batch summaries into global summary.")
    return state


def identify_unclear_topics(state: DocumentationState) -> DocumentationState:
    """
    Identifies topics or connections that are unclear or could benefit from additional knowledge graph queries.
    """
    llm = state["llm"]
    global_summary = state.get("global_summary", "")
    identified_topics = state.get("identified_topics", [])
    topic_connections = state.get("topic_connections", [])

    # Initialize tracking of asked questions if not already present
    if "asked_questions" not in state:
        state["asked_questions"] = []
    if "unanswered_questions" not in state:
        state["unanswered_questions"] = []

    # Create a summary of identified topics and connections
    topics_summary = "Identified Topics:\n"
    for i, topic in enumerate(identified_topics, 1):
        topics_summary += f"{i}. {topic.get('topic', 'Unknown')}: {topic.get('summary', 'No summary')}\n"
        topics_summary += f"   Files: {', '.join(topic.get('files', [])[:5])}"
        if len(topic.get('files', [])) > 5:
            topics_summary += f" and {len(topic.get('files', [])) - 5} more"
        topics_summary += "\n\n"

    connections_summary = "Identified Connections:\n"
    for i, conn in enumerate(topic_connections, 1):
        connections_summary += f"{i}. Between {conn.get('topic1', 'Unknown')} and {conn.get('topic2', 'Unknown')}:\n"
        connections_summary += f"   {conn.get('connection', 'No connection details')[:200]}..."
        connections_summary += "\n\n"

    prompt = """
Review the following information about a codebase:
1. The global summary of the codebase
2. The list of identified topics and their details
3. The connections identified between topics

Identify up to 5 areas that are still unclear or could benefit from additional knowledge graph queries to better understand:
1. How specific components work
2. How components interact
3. Important architectural patterns
4. How data flows through the system
5. Missing topics or connections that should be explored

For each identified area, create a specific question that could be asked to the knowledge graph.

Format your response as a JSON object with the following structure:
{
  "unclear_areas": [
    {
      "topic": "Brief name of the topic or relationship",
      "reason": "Why this needs clarification",
      "query": "Specific question for the knowledge graph"
    }
  ]
}

Here is the information to analyze:

Global Summary:
"""
    prompt += global_summary
    prompt += "\n\n" + topics_summary
    prompt += "\n\n" + connections_summary

    try:
        response = llm.invoke(prompt)

        # Try to extract JSON from response
        content = response.content
        start_idx = content.find('{')
        end_idx = content.rfind('}') + 1

        if start_idx >= 0 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            try:
                unclear_areas = json.loads(json_str)
                state["unclear_areas"] = unclear_areas.get("unclear_areas", [])
                logger.info(f"Identified {len(state['unclear_areas'])} unclear areas for additional queries")
            except json.JSONDecodeError:
                logger.error("Failed to parse JSON from LLM response")
                state["unclear_areas"] = []
        else:
            logger.warning("No JSON found in LLM response")
            state["unclear_areas"] = []
    except Exception as e:
        logger.error(f"Error identifying unclear topics: {e}")
        state["unclear_areas"] = []

    return state


def clarify_topics(state: DocumentationState) -> DocumentationState:
    """
    Queries the knowledge graph to clarify the unclear topics identified in the previous step.
    Keeps track of questions asked and identifies questions that couldn't be answered.
    """
    unclear_areas = state.get("unclear_areas", [])
    clarifications = []

    # Initialize tracking of asked questions if not already present
    if "asked_questions" not in state:
        state["asked_questions"] = []
    if "unanswered_questions" not in state:
        state["unanswered_questions"] = []

    # Get the reflection bot for querying the knowledge graph
    reflection_bot = get_bot()

    for area in unclear_areas:
        try:
            query = area.get("query", "")
            topic = area.get("topic", "Unknown area")
            reason = area.get("reason", "")

            # Skip if we've already asked this question
            if query in state["asked_questions"]:
                logger.info(f"Skipping previously asked question: {query}")
                continue

            # Add to asked questions
            state["asked_questions"].append(query)

            if query:
                # Query the knowledge graph using the reflection bot
                answer = reflection_bot.analyze(query=query)

                # Process the answer
                if isinstance(answer, AIMessage):
                    answer_content = answer.content
                else:
                    answer_content = str(answer)

                # Check if the answer is useful (not empty or "I don't know")
                is_useful = True
                empty_responses = [
                    "i don't know", "i'm not sure", "cannot determine",
                    "no information", "insufficient information", "unclear",
                    "not enough context", "unable to determine"
                ]

                lower_answer = answer_content.lower()
                if any(phrase in lower_answer for phrase in empty_responses) or len(answer_content.strip()) < 20:
                    is_useful = False
                    # Track unanswered question
                    state["unanswered_questions"].append({
                        "question": query,
                        "context": f"{topic}: {reason}"
                    })
                    logger.info(f"Question about '{topic}' couldn't be answered")

                if is_useful:
                    clarifications.append({
                        "topic": topic,
                        "query": query,
                        "clarification": answer_content
                    })
                    logger.info(f"Clarified topic: {topic}")

        except Exception as e:
            logger.error(f"Error clarifying topic '{area.get('topic', '')}': {e}")
            # Track error as unanswered question
            state["unanswered_questions"].append({
                "question": query,
                "context": f"{topic}: {reason}",
                "error": str(e)
            })

    state["clarifications"] = clarifications

    # If there are more than 5 unanswered questions, try to generate follow-up questions
    # for the most important ones
    if len(state["unanswered_questions"]) > 0:
        follow_up_questions = generate_follow_up_questions(state)
        process_follow_up_questions(state, follow_up_questions)

    return state


def generate_follow_up_questions(state: DocumentationState) -> List[Dict[str, Any]]:
    """
    Generates follow-up questions for topics that couldn't be clarified,
    trying different approaches to get information.
    """
    llm = state["llm"]
    unanswered_questions = state.get("unanswered_questions", [])

    if not unanswered_questions:
        return []

    # Prepare a prompt with the unanswered questions
    unanswered_summary = ""
    for i, q in enumerate(unanswered_questions[:5], 1):  # Limit to first 5 questions
        unanswered_summary += f"{i}. Question: {q['question']}\n   Context: {q['context']}\n\n"

    prompt = f"""
The following questions about a codebase couldn't be answered using the initial knowledge graph queries:

{unanswered_summary}

For each of these questions, generate 1-2 alternative questions that might be more likely to get a useful response.
Try to:
1. Break down complex questions into simpler parts
2. Ask about related components or functionality that might be better documented
3. Use different terminology or approaches to get at the same information

Format your response as a JSON object with the following structure:
{{
  "follow_up_questions": [
    {{
      "original_question": "The original question text",
      "follow_ups": [
        {{
          "question": "Alternative question 1",
          "rationale": "Why this question might work better"
        }}
      ]
    }}
  ]
}}
"""
    try:
        response = llm.invoke(prompt)

        # Extract JSON from response using string operations
        content = response.content
        start_idx = content.find('{')
        end_idx = content.rfind('}') + 1

        if start_idx >= 0 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            try:
                follow_up_data = json.loads(json_str)
                return follow_up_data.get("follow_up_questions", [])
            except json.JSONDecodeError:
                logger.error("Failed to parse JSON for follow-up questions")
        else:
            logger.warning("No JSON found in LLM response for follow-up questions")
    except Exception as e:
        logger.error(f"Error generating follow-up questions: {e}")

    return []


def process_follow_up_questions(state: DocumentationState, follow_up_questions: List[Dict[str, Any]]) -> None:
    """
    Attempts to get answers for follow-up questions.
    """
    if not follow_up_questions:
        return

    reflection_bot = get_bot()
    clarifications = state.get("clarifications", [])

    for follow_up_item in follow_up_questions:
        original_question = follow_up_item.get("original_question", "")
        follow_ups = follow_up_item.get("follow_ups", [])

        for follow_up in follow_ups:
            question = follow_up.get("question", "")
            rationale = follow_up.get("rationale", "")

            # Skip if we've already asked this question
            if question in state["asked_questions"]:
                continue

            # Add to asked questions
            state["asked_questions"].append(question)

            try:
                # Query the knowledge graph using the reflection bot
                answer = reflection_bot.analyze(query=question)

                # Process the answer
                if isinstance(answer, AIMessage):
                    answer_content = answer.content
                else:
                    answer_content = str(answer)

                # Check if the answer is useful
                empty_responses = [
                    "i don't know", "i'm not sure", "cannot determine",
                    "no information", "insufficient information", "unclear",
                    "not enough context", "unable to determine"
                ]

                lower_answer = answer_content.lower()
                if any(phrase in lower_answer for phrase in empty_responses) or len(answer_content.strip()) < 20:
                    # Still no useful answer
                    continue

                # Found a useful answer!
                clarifications.append({
                    "topic": f"Follow-up on: {original_question}",
                    "query": question,
                    "clarification": answer_content
                })

                # Remove from unanswered questions if this was a follow-up that worked
                state["unanswered_questions"] = [
                    q for q in state["unanswered_questions"]
                    if q.get("question") != original_question
                ]

                logger.info(f"Successfully got answer with follow-up question: {question}")
                # Only process one successful follow-up per original question
                break

            except Exception as e:
                logger.error(f"Error processing follow-up question: {e}")

    # Update clarifications in state
    state["clarifications"] = clarifications


def generate_final_summary(state: DocumentationState) -> DocumentationState:
    """
    Generates a final aggregated summary by passing the global summary to the LLM
    along with any clarifications from the knowledge graph.
    The output includes a 2–3 paragraph overall summary, a nested listing of key projects
    and their sub-topics, and a section on topic connections.
    """
    llm = state["llm"]
    repo_description = state.get("repo_description", "")
    repo_info = state.get("repo_info", {})
    clarifications = state.get("clarifications", [])
    identified_topics = state.get("identified_topics", [])
    topic_connections = state.get("topic_connections", [])

    # Add repo description to the prompt if available
    repo_context = ""
    if repo_description:
        repo_context = f"Repository Description: {repo_description}\n\n"
    if repo_info:
        repo_context += f"Repository Info: {repo_info.get('name', '')} ({repo_info.get('language', '')})\n" \
                        f"File count: {repo_info.get('file_count', 0)}\n\n"

    # Add clarifications if available
    clarifications_text = ""
    if clarifications:
        clarifications_text = "Additional Clarifications from Knowledge Graph:\n\n"
        for i, clarif in enumerate(clarifications, 1):
            clarifications_text += f"Topic: {clarif['topic']}\n"
            clarifications_text += f"Query: {clarif['query']}\n"
            clarifications_text += f"Answer: {clarif['clarification']}\n\n"

    # Add identified topics and connections if available
    topics_text = ""
    if identified_topics:
        topics_text = "Identified Topics Across Batches:\n\n"
        for i, topic in enumerate(identified_topics, 1):
            topics_text += f"Topic {i}: {topic.get('topic', 'Unknown')}\n"
            topics_text += f"Summary: {topic.get('summary', 'No summary')}\n"
            topics_text += f"Files: {', '.join(topic.get('files', [])[:5])}"
            if len(topic.get('files', [])) > 5:
                topics_text += f" and {len(topic.get('files', [])) - 5} more"
            topics_text += "\n\n"

    connections_text = ""
    if topic_connections:
        connections_text = "Identified Topic Connections:\n\n"
        for i, conn in enumerate(topic_connections, 1):
            connections_text += f"Connection {i}: Between {conn.get('topic1', 'Unknown')} and {conn.get('topic2', 'Unknown')}\n"
            connections_text += f"Details: {conn.get('connection', 'No connection details')}\n\n"

    final_prompt = (
        f"{repo_context}Based on the following information about the codebase, "
        "generate a final aggregated summary with the following format:\n\n"
        "1. Begin with a 2–3 paragraph overall summary of the codebase.\n\n"
        "2. Then, under the heading 'Key Projects in the Codebase:', list the key projects in a numbered format as follows:\n"
        "   1. Topic: <Project Title> – <2–3 sentence summary>. Files: <file1.py, file2.py>.\n"
        "     1.1 Sub-Topic: <Subtopic Title> – <2–3 sentence summary>. Files: <file3.py, file4.py>.\n"
        "     1.2 Sub-Topic: <Subtopic Title> – <2–3 sentence summary>. Files: <file5.py, file6.py>.\n\n"
        "   2. Topic: <Project Title> – <2–3 sentence summary>. Files: <file7.py, file8.py>.\n"
        "     2.1 Sub-Topic: <Subtopic Title> – <2–3 sentence summary>. Files: <file9.py, file10.py>.\n\n"
        "3. Finally, under the heading 'Topic Connections:', provide a bulleted list of how the different topics/projects relate to and interact with each other. Describe data flows, functional dependencies, and interface points between the different projects.\n\n"
        "Return the output as plain text with no additional formatting.\n\n"
        f"{topics_text}\n"
        f"{connections_text}\n"
        f"{clarifications_text}\n"
        "Batch Summaries:\n"
        f"{state.get('global_summary', '')}"
    )
    try:
        response = llm.invoke(final_prompt)
        final_summary_text = response.content
        state["final_summary"] = final_summary_text

        # Now parse the final summary to check if topics section is empty
        parsed_summary = parse_final_summary(final_summary_text)
        topics = parsed_summary.get("codebase_documentation", {}).get("topics", [])

        # If topics is empty but we have identified_topics, use those directly
        if not topics and identified_topics:
            logger.warning("Topics section is empty in final summary, using identified_topics directly")

            # Force topics into the final summary by reformatting the text
            topic_section_text = "\n\nKey Projects in the Codebase:\n"

            for i, topic in enumerate(identified_topics, 1):
                topic_name = topic.get("topic", "Unknown Topic")
                topic_summary = topic.get("summary", "")
                topic_files = ", ".join(topic.get("files", [])[:5])
                if len(topic.get("files", [])) > 5:
                    topic_files += f" and {len(topic.get('files', [])) - 5} more"

                topic_section_text += f"{i}. Topic: {topic_name} – {topic_summary}. Files: {topic_files}.\n"

                # Add subtopics if they exist
                for j, subtopic in enumerate(topic.get("sub_topics", []), 1):
                    subtopic_name = subtopic.get("sub_topic", "Unknown Subtopic")
                    subtopic_summary = subtopic.get("summary", "")
                    subtopic_files = ", ".join(subtopic.get("files", [])[:5])
                    if len(subtopic.get("files", [])) > 5:
                        subtopic_files += f" and {len(subtopic.get('files', [])) - 5} more"

                    topic_section_text += f"  {i}.{j} Sub-Topic: {subtopic_name} – {subtopic_summary}. Files: {subtopic_files}.\n"

                topic_section_text += "\n"

            # Find where to insert the topic section
            if "Topic Connections:" in final_summary_text:
                # Insert before topic connections
                parts = final_summary_text.split("Topic Connections:")
                final_summary_text = parts[0] + topic_section_text + "\nTopic Connections:" + parts[1]
            else:
                # Append at the end
                final_summary_text += topic_section_text

            # Update the state with the modified summary
            state["final_summary"] = final_summary_text

        logger.info("Generated final aggregated summary with topic connections.")
    except Exception as e:
        logger.error(f"Error generating final summary: {e}")
        # Emergency fallback - create a basic summary from identified topics
        if identified_topics:
            fallback_summary = "Overall Summary:\n\n"
            fallback_summary += state.get("global_summary", "")[:500] + "...\n\n"

            fallback_summary += "Key Projects in the Codebase:\n"
            for i, topic in enumerate(identified_topics, 1):
                topic_name = topic.get("topic", "Unknown Topic")
                topic_summary = topic.get("summary", "")
                topic_files = ", ".join(topic.get("files", [])[:5])
                if len(topic.get("files", [])) > 5:
                    topic_files += f" and {len(topic.get('files', [])) - 5} more"

                fallback_summary += f"{i}. Topic: {topic_name} – {topic_summary}. Files: {topic_files}.\n"

                # Add subtopics if they exist
                for j, subtopic in enumerate(topic.get("sub_topics", []), 1):
                    subtopic_name = subtopic.get("sub_topic", "Unknown Subtopic")
                    subtopic_summary = subtopic.get("summary", "")
                    subtopic_files = ", ".join(subtopic.get("files", [])[:5])
                    if len(subtopic.get("files", [])) > 5:
                        subtopic_files += f" and {len(subtopic.get('files', [])) - 5} more"

                    fallback_summary += f"  {i}.{j} Sub-Topic: {subtopic_name} – {subtopic_summary}. Files: {subtopic_files}.\n"

                fallback_summary += "\n"

            if topic_connections:
                fallback_summary += "\nTopic Connections:\n"
                for conn in topic_connections:
                    fallback_summary += f"- Between {conn.get('topic1', 'Unknown')} and {conn.get('topic2', 'Unknown')}: {conn.get('connection', '')}.\n"

            state["final_summary"] = fallback_summary
        else:
            state["final_summary"] = state.get("global_summary", "")

    return state


def store_summary(state: DocumentationState) -> DocumentationState:
    """
    Stores the final summary into the knowledge graph by updating/merging a TOPICS_SUMMARY node.
    Also stores the enhanced markdown version and mermaid graph in the knowledge graph.
    """
    driver = state["driver"]
    final_summary_text = state.get("final_summary", "")
    enhanced_markdown = state.get("enhanced_markdown", "")
    mermaid_graph = state.get("mermaid_graph", "")

    # Parse the final summary
    structured_summary = parse_final_summary(final_summary_text)

    # Store the original text, enhanced markdown, and mermaid graph
    summary_query = """
    MERGE (ts:TOPICS_SUMMARY {id: 1})
    SET ts.summary = $final_summary,
        ts.markdown_summary = $markdown_summary,
        ts.enhanced_markdown = $enhanced_markdown,
        ts.mermaid_graph = $mermaid_graph
    RETURN ts
    """

    # Store each topic as a separate node linked to the summary
    topic_query = """
    MATCH (ts:TOPICS_SUMMARY {id: 1})
    MERGE (t:TOPIC {name: $name})
    SET t.summary = $summary
    WITH ts, t
    MERGE (ts)-[:HAS_TOPIC]->(t)
    """

    # Store each file associated with a topic
    file_query = """
    MATCH (t:TOPIC {name: $topic_name})
    MATCH (m:MODULE {file_path: $file_path})
    MERGE (t)-[:INCLUDES_FILE]->(m)
    """

    # Store connections between topics
    connection_query = """
    MATCH (t1:TOPIC {name: $topic1})
    MATCH (t2:TOPIC {name: $topic2})
    MERGE (t1)-[:CONNECTS_TO {description: $description}]->(t2)
    """

    # Store unanswered questions
    unanswered_query = """
    MATCH (ts:TOPICS_SUMMARY {id: 1})
    CREATE (q:UNANSWERED_QUESTION {
        question: $question,
        context: $context
    })
    CREATE (ts)-[:HAS_OPEN_QUESTION]->(q)
    """

    try:
        with driver.session() as session:
            # Generate markdown version of the original summary if enhanced_markdown not available
            if not enhanced_markdown:
                metadata = {
                    "repository": state.get("repo_info", {}),
                    "generated_at": state.get("timestamp", ""),
                    "analyzed_modules_count": len(state.get("modules", [])),
                    "batch_count": len(state.get("batches", []))
                }
                markdown_summary = convert_summary_to_markdown(
                    final_summary_text,
                    metadata,
                    state.get("unanswered_questions", [])
                )
            else:
                markdown_summary = enhanced_markdown

            # Store the main summary with enhanced markdown and mermaid graph
            session.run(
                summary_query,
                final_summary=final_summary_text,
                markdown_summary=markdown_summary,
                enhanced_markdown=enhanced_markdown,
                mermaid_graph=mermaid_graph
            )

            # Store each topic and its files
            topics = structured_summary.get("codebase_documentation", {}).get("topics", [])
            for topic_data in topics:
                topic_name = topic_data.get("topic", "Unknown Topic")
                topic_summary = topic_data.get("summary", "")

                # Create topic node
                session.run(topic_query, name=topic_name, summary=topic_summary)

                # Link topic to its files
                for file_path in topic_data.get("files", []):
                    try:
                        session.run(file_query, topic_name=topic_name, file_path=file_path)
                    except Exception as e:
                        logger.warning(f"Error linking topic '{topic_name}' to file '{file_path}': {e}")

                # Store subtopics
                for subtopic in topic_data.get("sub_topics", []):
                    subtopic_name = f"{topic_name} - {subtopic.get('sub_topic', 'Unknown Subtopic')}"
                    subtopic_summary = subtopic.get("summary", "")

                    # Create subtopic node
                    session.run(topic_query, name=subtopic_name, summary=subtopic_summary)

                    # Link subtopic to its files
                    for file_path in subtopic.get("files", []):
                        try:
                            session.run(file_query, topic_name=subtopic_name, file_path=file_path)
                        except Exception as e:
                            logger.warning(f"Error linking subtopic '{subtopic_name}' to file '{file_path}': {e}")

            # Store topic connections
            connections = structured_summary.get("codebase_documentation", {}).get("topic_connections", [])
            # Process connections - try to match topic names
            for idx, connection_text in enumerate(connections):
                # Try to find mentions of topics in the connection text
                topic_mentions = []
                for topic in topics:
                    topic_name = topic.get("topic", "")
                    if topic_name and topic_name in connection_text:
                        topic_mentions.append(topic_name)

                # If we found at least two topics mentioned, store the connection
                if len(topic_mentions) >= 2:
                    try:
                        session.run(connection_query,
                                    topic1=topic_mentions[0],
                                    topic2=topic_mentions[1],
                                    description=connection_text)
                    except Exception as e:
                        logger.warning(f"Error storing connection '{connection_text}': {e}")

            # Also store connections from the topic_connections list in state
            for connection in state.get("topic_connections", []):
                topic1 = connection.get("topic1", "")
                topic2 = connection.get("topic2", "")
                connection_text = connection.get("connection", "")

                if topic1 and topic2 and connection_text:
                    try:
                        session.run(connection_query,
                                    topic1=topic1,
                                    topic2=topic2,
                                    description=connection_text)
                    except Exception as e:
                        logger.warning(f"Error storing connection between '{topic1}' and '{topic2}': {e}")

            # Store unanswered questions
            for q in state.get("unanswered_questions", []):
                try:
                    session.run(unanswered_query,
                                question=q.get("question", ""),
                                context=q.get("context", ""))
                except Exception as e:
                    logger.warning(f"Error storing unanswered question: {e}")

        logger.info("Stored final summary, enhanced markdown, and mermaid graph in the knowledge graph.")
    except Exception as e:
        logger.error(f"Error storing summary in KG: {e}")
    return state

def upload_summary_to_s3(state: DocumentationState) -> DocumentationState:
    """
    Parses the final aggregated summary and uploads it to S3 in both JSON and Markdown formats.
    The JSON will be nested under the parent key 'codebase_documentation' with an overall summary.
    The S3 bucket name is read from the S3_BUCKET environment variable.
    """
    s3_bucket = os.environ.get("S3_BUCKET_NAME")
    cognito_user_id = os.getenv("COGNITO_USER_ID")
    repo_name = os.getenv("REPO_NAME")
    repo_owner = os.getenv("REPO_OWNER")

    if not s3_bucket:
        logger.error("S3_BUCKET environment variable not set. Skipping S3 upload.")
        return state

    s3_client = boto3.client("s3")
    final_summary_text = state.get("final_summary", "")

    # Parse summary into structured JSON
    structured_summary = parse_final_summary(final_summary_text)

    # Add additional metadata about the documentation process
    metadata = {
        "repository": state.get("repo_info", {}),
        "generated_at": state.get("timestamp", ""),
        "analyzed_modules_count": len(state.get("modules", [])),
        "batch_count": len(state.get("batches", []))
    }

    structured_summary["metadata"] = metadata

    # Add unanswered questions to the structured summary
    if "unanswered_questions" in state and state["unanswered_questions"]:
        structured_summary["unanswered_questions"] = state["unanswered_questions"]

    # Upload JSON version
    json_key = f"{cognito_user_id}/{repo_name}/{repo_owner}/codebase/nested_topics_summary.json"
    try:
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=json_key,
            Body=json.dumps(structured_summary, indent=2).encode("utf-8")
        )
        logger.info(f"Uploaded JSON summary to s3://{s3_bucket}/{json_key}")
    except Exception as e:
        logger.error(f"Error uploading JSON summary to S3: {e}")

    # Convert to Markdown and upload
    markdown_content = convert_summary_to_markdown(
        final_summary_text,
        metadata,
        state.get("unanswered_questions", [])
    )
    markdown_key = f"{cognito_user_id}/{repo_name}/{repo_owner}/codebase/codebase_documentation.md"

    try:
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=markdown_key,
            Body=markdown_content.encode("utf-8"),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded Markdown summary to s3://{s3_bucket}/{markdown_key}")
    except Exception as e:
        logger.error(f"Error uploading Markdown summary to S3: {e}")

    return state


# --- Build the LangGraph State Graph ---
class DocumentationWorkflow:
    def __init__(self, repo_description: str = "", batch_token_limit: int = 100000):
        self.llm = ChatAnthropic(
            model="claude-3-5-sonnet-20240620",
            temperature=0,
            max_tokens=8000
        )
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.graph = self._build_graph()
        self.batch_token_limit = batch_token_limit
        self.repo_description = repo_description
        self.timestamp = None  # Will be set when run() is called

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(DocumentationState)

        # Add all nodes for the workflow
        builder.add_node("load_repository_info", load_repository_info)
        builder.add_node("load_modules", load_modules)
        builder.add_node("create_batches", create_batches)
        builder.add_node("identify_kg_queries", identify_kg_queries)
        builder.add_node("execute_kg_queries", execute_kg_queries)
        builder.add_node("process_batches", process_batches)
        builder.add_node("extract_topics_from_summaries", extract_topics_from_summaries)
        builder.add_node("analyze_topic_connections", analyze_topic_connections)
        builder.add_node("aggregate_batches", aggregate_batches)
        builder.add_node("identify_unclear_topics", identify_unclear_topics)
        builder.add_node("clarify_topics", clarify_topics)
        builder.add_node("generate_final_summary", generate_final_summary)
        builder.add_node("generate_mermaid_graph", generate_mermaid_graph)  # Add new node for mermaid graph
        builder.add_node("enhance_markdown_with_graph", enhance_markdown_with_graph)  # Add node for enhanced markdown
        builder.add_node("store_summary", store_summary)
        builder.add_node("upload_summary_to_s3", upload_summary_to_s3)
        builder.add_node("end", lambda state: state)

        # Set up the workflow edges
        builder.add_edge(START, "load_repository_info")
        builder.add_edge("load_repository_info", "load_modules")
        builder.add_edge("load_modules", "create_batches")
        builder.add_edge("create_batches", "identify_kg_queries")
        builder.add_edge("identify_kg_queries", "execute_kg_queries")
        builder.add_edge("execute_kg_queries", "process_batches")
        builder.add_edge("process_batches", "extract_topics_from_summaries")
        builder.add_edge("extract_topics_from_summaries", "analyze_topic_connections")
        builder.add_edge("analyze_topic_connections", "aggregate_batches")
        builder.add_edge("aggregate_batches", "identify_unclear_topics")
        builder.add_edge("identify_unclear_topics", "clarify_topics")
        builder.add_edge("clarify_topics", "generate_final_summary")
        builder.add_edge("generate_final_summary", "generate_mermaid_graph")  # Add edge to mermaid graph
        builder.add_edge("generate_mermaid_graph", "enhance_markdown_with_graph")  # Add edge to enhanced markdown
        builder.add_edge("enhance_markdown_with_graph", "store_summary")
        builder.add_edge("store_summary", "upload_summary_to_s3")
        builder.add_edge("upload_summary_to_s3", "end")

        return builder.compile()

    def run(self) -> Dict[str, Any]:
        """
        Executes the workflow graph. The initial state contains the Neo4j driver,
        LLM instance, workflow parameters, and repository description.
        """
        from datetime import datetime
        self.timestamp = datetime.now().isoformat()

        initial_state = {
            "driver": self.driver,
            "llm": self.llm,
            "batch_token_limit": self.batch_token_limit,
            "repo_description": self.repo_description,
            "timestamp": self.timestamp,
            "messages": [],
            "kg_context": [],
            "identified_topics": [],
            "topic_connections": [],
            "asked_questions": [],
            "unanswered_questions": []
        }
        final_state = None
        for state in self.graph.stream(initial_state, stream_mode="values"):
            final_state = state
        return final_state

    def close(self):
        """Close the Neo4j driver connection."""
        self.driver.close()