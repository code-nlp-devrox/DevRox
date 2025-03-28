import os
import json
import logging
from typing import Dict, Any, List
from neo4j import GraphDatabase
from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.topological_order import get_filtered_topological_order
from codegraph.chatbot.src.bot.reflection_bot import get_bot
import boto3

# Internal imports (the local helpers/types)
from .types import DocumentationState
from .helpers import (
    count_tokens,
    simple_topic_organizer,
    parse_final_summary,
    convert_summary_to_markdown
)

logger = logging.getLogger(__name__)


# -------------- Neo4j retrieval helpers --------------

def get_module_info(driver, node_id: int) -> Dict[str, Any]:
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
    query = """
    MATCH (m:MODULE {file_path: $file_path})-[:DEPENDS_ON]->(dep:MODULE)
    RETURN dep.file_path AS dependency_path
    """
    dependencies = []
    try:
        with driver.session() as session:
            result = session.run(query, file_path=file_path)
            for record in result:
                dependencies.append({"file_path": record["dependency_path"]})
    except Exception as e:
        logger.error(f"Error retrieving dependencies for {file_path}: {e}")
    return dependencies


def get_module_classes_and_functions(driver, file_path: str) -> Dict[str, List[str]]:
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


# -------------- Node functions for the workflow --------------

def load_repository_info(state: DocumentationState) -> DocumentationState:
    driver = state["driver"]
    repo_info = get_repository_info(driver)
    high_level_doc = repo_info.get("high_level_doc", "")
    if high_level_doc and high_level_doc.strip():
        if state.get("repo_description"):
            state["repo_description"] += f"\n\nFrom Knowledge Graph: {high_level_doc}"
        else:
            state["repo_description"] = high_level_doc
    state["repo_info"] = repo_info
    logger.info(f"Loaded repository info: {repo_info.get('name', 'Unknown repository')}")
    return state


def load_modules(state: DocumentationState) -> DocumentationState:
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

            doc_text = module_info.get("documentation", "")
            if doc_text.strip():
                content_text = doc_text
            else:
                code_text = module_info.get("code")
                tokens = code_text.split()
                if len(tokens) > CODE_TOKEN_LIMIT:
                    tokens = tokens[:CODE_TOKEN_LIMIT]
                content_text = " ".join(tokens)

            dependencies = get_module_dependencies(driver, file_path)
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
    TOKEN_LIMIT = state.get("batch_token_limit", 100000)
    modules = state.get("modules", [])
    dependency_graph = {}
    file_path_to_module = {}

    for module in modules:
        file_path_to_module[module["file_path"]] = module
        dependency_graph[module["file_path"]] = module.get("dependencies", [])

    batches = []
    current_batch = []
    current_token_count = 0
    processed_files = set()

    def add_module_with_deps(file_path, max_deps=2):
        nonlocal current_batch, current_token_count, processed_files
        if file_path in processed_files or file_path not in file_path_to_module:
            return
        module = file_path_to_module[file_path]
        module_tokens = module["token_count"]
        if current_batch and (current_token_count + module_tokens > TOKEN_LIMIT):
            batches.append(current_batch)
            current_batch = []
            current_token_count = 0
        current_batch.append(module)
        current_token_count += module_tokens
        processed_files.add(file_path)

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

    # Process modules, prioritizing those that have doc content
    docs_first = sorted(modules, key=lambda m: 0 if m.get("content", "").strip() else 1)
    for module in docs_first:
        add_module_with_deps(module["file_path"])

    # Add any leftovers
    for module in modules:
        if module["file_path"] not in processed_files:
            add_module_with_deps(module["file_path"])

    if current_batch:
        batches.append(current_batch)

    state["batches"] = batches
    logger.info(f"Created {len(batches)} batches from modules.")
    return state


def identify_kg_queries(state: DocumentationState) -> DocumentationState:
    llm = state["llm"]
    batches = state.get("batches", [])
    repo_description = state.get("repo_description", "")
    repo_info = state.get("repo_info", {})

    kg_queries = []

    for idx, batch in enumerate(batches):
        batch_files = [m["file_path"] for m in batch]
        batch_sample = "\n".join([f"- {fp}" for fp in batch_files[:5]])
        if len(batch_files) > 5:
            batch_sample += f"\n- ... and {len(batch_files) - 5} more"

        batch_relationships = []
        for module in batch:
            file_path = module["file_path"]
            deps = module.get("dependencies", [])
            if deps:
                deps_str = ", ".join(deps[:5])
                if len(deps) > 5:
                    deps_str += f", and {len(deps) - 5} more"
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

        prompt = f"""
You are analyzing a codebase to create documentation. 
Repository: {repo_info.get('name', 'Unknown')}
Description: {repo_description}

You are looking at batch {idx + 1} of files that includes:
{batch_sample}

Known relationships:
{batch_relationships_text}

Identify 3-4 specific questions about these files that you'd want to ask a knowledge graph to better understand them.
Return JSON only, for example:
["What are the main entry points?", "How does module X communicate with module Y?"]
        """

        try:
            response = llm.invoke(prompt)
            content = response.content
            start = content.find('[')
            end = content.rfind(']') + 1

            batch_queries = []
            if start >= 0 and end > start:
                json_content = content[start:end]
                try:
                    batch_queries = json.loads(json_content)
                except json.JSONDecodeError:
                    # fallback: naive parse
                    candidates = json_content.split("\",")
                    for c in candidates:
                        q = c.strip().strip('"[]')
                        if q:
                            batch_queries.append(q)

            if batch_queries:
                kg_queries.append({
                    "batch_index": idx,
                    "files": batch_files,
                    "queries": batch_queries
                })
                logger.info(f"Generated {len(batch_queries)} KG queries for batch {idx + 1}")
        except Exception as e:
            logger.error(f"Error generating KG queries for batch {idx + 1}: {e}")

    state["kg_queries"] = kg_queries
    return state


def execute_kg_queries(state: DocumentationState) -> DocumentationState:
    kg_queries = state.get("kg_queries", [])
    kg_context = state.get("kg_context", [])

    if "asked_questions" not in state:
        state["asked_questions"] = []
    if "unanswered_questions" not in state:
        state["unanswered_questions"] = []

    reflection_bot = get_bot()

    for batch_queries in kg_queries:
        batch_index = batch_queries["batch_index"]
        batch_info = {
            "batch_index": batch_index,
            "files": batch_queries["files"],
            "query_results": []
        }
        for query in batch_queries["queries"]:
            if query in state["asked_questions"]:
                logger.info(f"Skipping previously asked question: {query}")
                continue

            state["asked_questions"].append(query)
            try:
                answer = reflection_bot.analyze(query=query)
                answer_content = getattr(answer, "content", str(answer))

                is_useful = True
                empty_responses = [
                    "i don't know", "i'm not sure", "cannot determine",
                    "no information", "insufficient information", "unclear",
                    "not enough context", "unable to determine"
                ]
                lower_answer = answer_content.lower()
                if any(phrase in lower_answer for phrase in empty_responses) or len(answer_content.strip()) < 20:
                    is_useful = False
                    state["unanswered_questions"].append({
                        "question": query,
                        "context": f"Batch {batch_index + 1} query"
                    })
                    logger.info(f"Question couldn't be answered: {query}")

                if is_useful:
                    batch_info["query_results"].append({
                        "query": query,
                        "result": answer_content
                    })
                    logger.info(f"Successfully executed KG query: {query}")
            except Exception as e:
                logger.error(f"Error executing KG query '{query}': {e}")
                state["unanswered_questions"].append({
                    "question": query,
                    "context": f"Batch {batch_index + 1} query",
                    "error": str(e)
                })

        kg_context.append(batch_info)

    state["kg_context"] = kg_context
    return state


def process_batches(state: DocumentationState) -> DocumentationState:
    llm = state["llm"]
    repo_description = state.get("repo_description", "")
    repo_info = state.get("repo_info", {})
    kg_context = state.get("kg_context", [])
    batch_summaries = []

    repo_context = ""
    if repo_description:
        repo_context = f"Repository Description: {repo_description}\n\n"
    if repo_info:
        repo_context += (
            f"Repository Info: {repo_info.get('name', '')} ({repo_info.get('language', '')})\n"
            f"File count: {repo_info.get('file_count', 0)}\n\n"
        )

    for idx, batch in enumerate(state.get("batches", []), start=1):
        batch_kg_context = ""
        for ctx in kg_context:
            if ctx["batch_index"] == idx - 1:
                batch_kg_context = "Additional Knowledge Graph Insights:\n"
                for qr in ctx["query_results"]:
                    batch_kg_context += f"Q: {qr['query']}\nA: {qr['result']}\n\n"
                break

        prompt_template = (
            f"{repo_context}Based on the following module details and additional knowledge graph insights, "
            "generate a final aggregated summary of these components. "
            "For each project, include a 2–3 sentence summary and a list of associated files. "
            "Then list any significant subtopics with a brief summary and files. "
            "Describe how components fit into the overall architecture.\n\n"
            "Format example:\n"
            "Overall summary paragraphs...\n\n"
            "Key Projects in the Codebase:\n"
            "1. Topic: Project Alpha – This project does ... . Files: file1.py, file2.py.\n"
            "  1.1 Sub-Topic: Module X – This module handles ... . Files: file3.py, file4.py.\n\n"
            "2. Topic: Project Beta – This project does ... . Files: file5.py, file6.py.\n\n"
            f"{batch_kg_context}\n"
            "Batch Summaries:\n"
        )

        batch_text = ""
        for module in batch:
            deps_text = ""
            if module.get("dependencies"):
                deps_list = module["dependencies"][:5]
                deps_text = f"\nDependencies: {', '.join(deps_list)}"
                if len(module["dependencies"]) > 5:
                    deps_text += f", and {len(module['dependencies']) - 5} more"

            comps_text = ""
            if module.get("classes") or module.get("functions"):
                classes = module["classes"]
                functions = module["functions"]
                parts = []
                if classes:
                    parts.append(f"{len(classes)} classes: {', '.join(classes[:3])}" +
                                 (f" and {len(classes) - 3} more" if len(classes) > 3 else ""))
                if functions:
                    parts.append(f"{len(functions)} functions: {', '.join(functions[:3])}" +
                                 (f" and {len(functions) - 3} more" if len(functions) > 3 else ""))
                comps_text = f"\nComponents: {'; '.join(parts)}"

            batch_text += (
                f"File: {module['file_path']}{deps_text}{comps_text}\n"
                f"Content: {module['content']}\n\n"
            )

        prompt = f"{prompt_template}Batch {idx}:\n{batch_text}"
        try:
            response = llm.invoke(prompt)
            summary = response.content
            batch_summaries.append(summary)
            logger.info(f"Processed batch {idx} with {len(batch)} files.")
        except Exception as e:
            logger.error(f"Error processing batch {idx}: {e}")
            batch_summaries.append(f"Error processing batch {idx}: {e}")

    state["batch_summaries"] = batch_summaries
    return state


def extract_topics_from_summaries(state: DocumentationState) -> DocumentationState:
    llm = state["llm"]
    batch_summaries = state.get("batch_summaries", [])
    all_summaries = "\n\n===BATCH SEPARATOR===\n\n".join(batch_summaries)

    prompt = """
Analyze these batch summaries. Each is separated by "===BATCH SEPARATOR===".
Identify the main topics/projects, sub-topics, their files, and a brief summary.

Return JSON in the form:
{
  "main_topics": [
    {
      "topic": "...",
      "summary": "...",
      "files": [...],
      "mentioned_in_batches": [...],
      "sub_topics": [...]
    }
  ]
}
"""

    prompt += all_summaries

    try:
        response = llm.invoke(prompt)
        content = response.content
        start_idx = content.find('{')
        end_idx = content.rfind('}') + 1

        if start_idx >= 0 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            try:
                data = json.loads(json_str)
                if "main_topics" in data:
                    main_topics = data["main_topics"]
                    topics = []
                    for mt in main_topics:
                        if mt.get("files"):
                            topic = {
                                "topic": mt.get("topic", "Unknown Topic"),
                                "summary": mt.get("summary", ""),
                                "files": mt.get("files", []),
                                "mentioned_in_batches": mt.get("mentioned_in_batches", []),
                                "sub_topics": []
                            }
                            for sub in mt.get("sub_topics", []):
                                if sub.get("files"):
                                    topic["sub_topics"].append({
                                        "sub_topic": sub.get("topic", "Unknown Sub-topic"),
                                        "summary": sub.get("summary", ""),
                                        "files": sub.get("files", []),
                                        "mentioned_in_batches": sub.get("mentioned_in_batches", [])
                                    })
                            topics.append(topic)

                    if topics:
                        state["identified_topics"] = topics
                        logger.info(f"Extracted {len(topics)} main topics.")
                    else:
                        logger.warning("No valid topics found, attempting fallback extraction.")
                        state = extract_topics_from_summaries_fallback(state)

                else:
                    logger.warning("No 'main_topics' key, attempting fallback extraction.")
                    state = extract_topics_from_summaries_fallback(state)
            except json.JSONDecodeError:
                logger.error("JSON decode error, attempting fallback extraction.")
                state = extract_topics_from_summaries_fallback(state)
        else:
            logger.warning("No valid JSON found, attempting fallback extraction.")
            state = extract_topics_from_summaries_fallback(state)

    except Exception as e:
        logger.error(f"Error extracting topics from summaries: {e}")
        state = extract_topics_from_summaries_fallback(state)

    return state


def extract_topics_from_summaries_fallback(state: DocumentationState) -> DocumentationState:
    llm = state["llm"]
    batch_summaries = state.get("batch_summaries", [])
    all_summaries = "\n\n===BATCH SEPARATOR===\n\n".join(batch_summaries)

    prompt = """
We couldn't parse the topic structure well. Please list the main topics/projects in the codebase, 
their files, and a short summary, in JSON. For example:
[
  {
    "topic": "SomeProject",
    "summary": "A short summary",
    "files": ["file1.py", "file2.py"],
    "mentioned_in_batches": [1]
  }
]
"""

    prompt += all_summaries
    try:
        response = llm.invoke(prompt)
        content = response.content
        start_idx = content.find('[')
        end_idx = content.rfind(']') + 1
        if start_idx >= 0 and end_idx > start_idx:
            json_str = content[start_idx:end_idx]
            try:
                extracted_topics = json.loads(json_str)
                valid_topics = [t for t in extracted_topics if t.get("files")]
                if not valid_topics:
                    logger.warning("Fallback: no valid topics. Nothing to do.")
                    state["identified_topics"] = []
                else:
                    # Organize them
                    organized_topics = simple_topic_organizer(valid_topics)
                    state["identified_topics"] = organized_topics
                    logger.info(f"Fallback extracted {len(organized_topics)} topics.")
            except json.JSONDecodeError:
                logger.error("Fallback JSON parse error.")
                state["identified_topics"] = []
        else:
            logger.warning("Fallback found no JSON array.")
            state["identified_topics"] = []
    except Exception as e:
        logger.error(f"Fallback error: {e}")
        state["identified_topics"] = []

    return state


def repair_topics(state: DocumentationState, broken_topics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Attempts to repair topics that have no files by querying the knowledge graph or
    heuristics. (This is referenced in the original code but not always invoked.)
    """
    driver = state["driver"]
    reflection_bot = get_bot()
    repaired_topics = []

    for topic in broken_topics:
        topic_name = topic.get("topic", "Unknown topic")
        if topic.get("files"):
            repaired_topics.append(topic)
            continue

        query = f"What files in the codebase are related to {topic_name}? List specific file paths."
        if "asked_questions" in state:
            state["asked_questions"].append(query)
        try:
            answer = reflection_bot.analyze(query=query)
            answer_content = getattr(answer, "content", str(answer))
            file_paths = []
            for line in answer_content.split('\n'):
                line = line.strip()
                if '.' in line:
                    parts = line.split()
                    for part in parts:
                        if '.' in part:
                            file_paths.append(part.strip(',.()[]"\'`'))

            if file_paths:
                topic["files"] = file_paths
                repaired_topics.append(topic)
            else:
                # direct Neo4j attempt
                pass
        except Exception as e:
            logger.error(f"Error repairing topic '{topic_name}': {e}")

    return repaired_topics


def analyze_topic_connections(state: DocumentationState) -> DocumentationState:
    identified_topics = state.get("identified_topics", [])
    reflection_bot = get_bot()
    topic_connections = []

    if "asked_questions" not in state:
        state["asked_questions"] = []
    if "unanswered_questions" not in state:
        state["unanswered_questions"] = []

    if len(identified_topics) <= 1:
        logger.warning("Not enough topics for connections.")
        state["topic_connections"] = []
        return state

    for i in range(len(identified_topics)):
        for j in range(i + 1, len(identified_topics)):
            t1 = identified_topics[i]
            t2 = identified_topics[j]
            files1 = t1.get("files", [])[:3]
            files2 = t2.get("files", [])[:3]
            if not files1 or not files2:
                continue

            query = (
                f"How do {t1['topic']} (files: {', '.join(files1)}) connect to "
                f"{t2['topic']} (files: {', '.join(files2)})?"
            )

            if query in state["asked_questions"]:
                continue
            state["asked_questions"].append(query)

            try:
                answer = reflection_bot.analyze(query=query)
                answer_content = getattr(answer, "content", str(answer))
                is_useful = True
                empty_responses = [
                    "i don't know", "i'm not sure", "cannot determine",
                    "no information", "insufficient information", "unclear",
                    "not enough context", "unable to determine"
                ]
                if any(phrase in answer_content.lower() for phrase in empty_responses) \
                        or len(answer_content.strip()) < 20:
                    is_useful = False
                    state["unanswered_questions"].append({
                        "question": query,
                        "context": f"Connection between {t1['topic']} and {t2['topic']}"
                    })

                if is_useful:
                    topic_connections.append({
                        "topic1": t1["topic"],
                        "topic2": t2["topic"],
                        "connection": answer_content
                    })
            except Exception as e:
                logger.error(f"Error analyzing connection: {e}")
                state["unanswered_questions"].append({
                    "question": query,
                    "context": f"Connection between {t1['topic']} and {t2['topic']}",
                    "error": str(e)
                })

    state["topic_connections"] = topic_connections
    return state


def aggregate_batches(state: DocumentationState) -> DocumentationState:
    global_summary = "\n\n".join(state.get("batch_summaries", []))
    state["global_summary"] = global_summary
    logger.info("Aggregated batch summaries into global summary.")
    return state


def identify_unclear_topics(state: DocumentationState) -> DocumentationState:
    llm = state["llm"]
    global_summary = state.get("global_summary", "")
    identified_topics = state.get("identified_topics", [])
    topic_connections = state.get("topic_connections", [])

    if "asked_questions" not in state:
        state["asked_questions"] = []
    if "unanswered_questions" not in state:
        state["unanswered_questions"] = []

    topics_summary = "Identified Topics:\n"
    for i, t in enumerate(identified_topics, 1):
        topics_summary += (
            f"{i}. {t.get('topic', 'Unknown')}: {t.get('summary', 'No summary')}\n"
            f"   Files: {', '.join(t.get('files', [])[:5])}\n\n"
        )

    connections_summary = "Identified Connections:\n"
    for i, c in enumerate(topic_connections, 1):
        connections_summary += (
            f"{i}. Between {c.get('topic1', '')} and {c.get('topic2', '')}:\n"
            f"   {c.get('connection', '')[:200]}...\n\n"
        )

    prompt = f"""
Review this info about the codebase. Identify up to 5 areas still unclear
or needing additional knowledge-graph queries:

Global Summary:
{global_summary}

{topics_summary}

{connections_summary}

Format:
{{
  "unclear_areas": [
    {{
      "topic": "...",
      "reason": "...",
      "query": "..."
    }}
  ]
}}
    """

    try:
        response = llm.invoke(prompt)
        content = response.content
        start = content.find('{')
        end = content.rfind('}') + 1
        if start >= 0 and end > start:
            json_str = content[start:end]
            try:
                data = json.loads(json_str)
                state["unclear_areas"] = data.get("unclear_areas", [])
                logger.info(f"Identified {len(state['unclear_areas'])} unclear areas.")
            except json.JSONDecodeError:
                logger.error("JSON decode error for unclear areas.")
                state["unclear_areas"] = []
        else:
            logger.warning("No JSON found for unclear areas.")
            state["unclear_areas"] = []
    except Exception as e:
        logger.error(f"Error identifying unclear topics: {e}")
        state["unclear_areas"] = []

    return state


def clarify_topics(state: DocumentationState) -> DocumentationState:
    unclear_areas = state.get("unclear_areas", [])
    clarifications = state.get("clarifications", [])

    if "asked_questions" not in state:
        state["asked_questions"] = []
    if "unanswered_questions" not in state:
        state["unanswered_questions"] = []

    reflection_bot = get_bot()
    for area in unclear_areas:
        query = area.get("query", "")
        topic = area.get("topic", "Unknown area")
        reason = area.get("reason", "")

        if query in state["asked_questions"]:
            continue
        state["asked_questions"].append(query)

        if query:
            try:
                answer = reflection_bot.analyze(query=query)
                answer_content = getattr(answer, "content", str(answer))

                is_useful = True
                empty_responses = [
                    "i don't know", "i'm not sure", "cannot determine",
                    "no information", "insufficient information", "unclear",
                    "not enough context", "unable to determine"
                ]
                if any(phrase in answer_content.lower() for phrase in empty_responses) \
                        or len(answer_content.strip()) < 20:
                    is_useful = False
                    state["unanswered_questions"].append({
                        "question": query,
                        "context": f"{topic}: {reason}"
                    })

                if is_useful:
                    clarifications.append({
                        "topic": topic,
                        "query": query,
                        "clarification": answer_content
                    })
            except Exception as e:
                logger.error(f"Error clarifying '{topic}': {e}")
                state["unanswered_questions"].append({
                    "question": query,
                    "context": f"{topic}: {reason}",
                    "error": str(e)
                })

    state["clarifications"] = clarifications

    # (The original code includes generate_follow_up_questions & process_follow_up_questions,
    # which can also be included here as needed. They are omitted for brevity.)

    return state


def generate_final_summary(state: DocumentationState) -> DocumentationState:
    llm = state["llm"]
    repo_description = state.get("repo_description", "")
    repo_info = state.get("repo_info", {})
    clarifications = state.get("clarifications", [])
    identified_topics = state.get("identified_topics", [])
    topic_connections = state.get("topic_connections", [])

    repo_context = ""
    if repo_description:
        repo_context = f"Repository Description: {repo_description}\n\n"
    if repo_info:
        repo_context += (
            f"Repository Info: {repo_info.get('name', '')} ({repo_info.get('language', '')})\n"
            f"File count: {repo_info.get('file_count', 0)}\n\n"
        )

    clarifications_text = ""
    if clarifications:
        clarifications_text = "Additional Clarifications:\n\n"
        for c in clarifications:
            clarifications_text += (
                f"Topic: {c['topic']}\n"
                f"Query: {c['query']}\n"
                f"Answer: {c['clarification']}\n\n"
            )

    topics_text = ""
    if identified_topics:
        topics_text = "Identified Topics:\n\n"
        for i, t in enumerate(identified_topics, 1):
            topics_text += (
                f"{i}. {t.get('topic', 'Unknown')}:\n"
                f"   Summary: {t.get('summary', '')}\n"
                f"   Files: {', '.join(t.get('files', [])[:5])}\n\n"
            )

    connections_text = ""
    if topic_connections:
        connections_text = "Identified Topic Connections:\n\n"
        for i, conn in enumerate(topic_connections, 1):
            connections_text += (
                f"{i}. Between {conn.get('topic1', 'Unknown')} and {conn.get('topic2', 'Unknown')}:\n"
                f"   {conn.get('connection', '')}\n\n"
            )

    prompt = (
        f"{repo_context}Based on all info, produce a final summary:\n\n"
        "1) 2–3 paragraphs overall.\n"
        "2) Under 'Key Projects in the Codebase:' list each project with a short summary & its files.\n"
        "   Then any sub-topics.\n"
        "3) Under 'Topic Connections:' describe how they interact.\n\n"
        f"{topics_text}\n{connections_text}\n{clarifications_text}\n"
        "Global Summaries:\n"
        f"{state.get('global_summary', '')}"
    )

    try:
        response = llm.invoke(prompt)
        final_summary_text = response.content
        state["final_summary"] = final_summary_text

        # If topics didn't appear, we might forcibly insert them, etc.
        logger.info("Generated final aggregated summary.")
    except Exception as e:
        logger.error(f"Error generating final summary: {e}")
        state["final_summary"] = state.get("global_summary", "")

    return state


def generate_mermaid_graph(state: DocumentationState) -> DocumentationState:
    """
    Generates a Mermaid graph of topics and connections, stores it in state["mermaid_graph"].
    Optionally uploads to S3 if configured.
    """
    identified_topics = state.get("identified_topics", [])
    topic_connections = state.get("topic_connections", [])
    from urllib.parse import quote

    # Parse final summary for additional connections if needed
    final_summary_text = state.get("final_summary", "")
    structured_summary = parse_final_summary(final_summary_text)
    codebase_doc = structured_summary.get("codebase_documentation", {})
    final_topics = codebase_doc.get("topics", [])
    final_connections = codebase_doc.get("topic_connections", [])

    # Build a set of topic names & subtopics
    all_topic_names = set()
    edges = []

    # Combine identified topics + final topics
    for t in identified_topics:
        all_topic_names.add(t["topic"])
        for st in t.get("sub_topics", []):
            subname = st.get("sub_topic", "")
            if subname:
                all_topic_names.add(subname)
                edges.append((t["topic"], subname, "contains"))

    for t in final_topics:
        topic_name = t.get("topic", "")
        if topic_name:
            all_topic_names.add(topic_name)
        for st in t.get("sub_topics", []):
            subname = st.get("sub_topic", "")
            if subname:
                all_topic_names.add(subname)
                edges.append((topic_name, subname, "contains"))

    # Combine identified connections + final connections
    for c in topic_connections:
        t1 = c.get("topic1", "")
        t2 = c.get("topic2", "")
        if t1 and t2:
            edges.append((t1, t2, c.get("connection", "related")))

    for ctext in final_connections:
        # naive approach: if there's mention of two known topics in ctext, link them
        pass  # omitted for brevity, you can parse ctext similarly.

    # Create mermaid lines
    mermaid_lines = ["graph TD"]
    node_map = {}
    for i, topic_name in enumerate(all_topic_names):
        safe_id = f"topic{i}"
        node_map[topic_name] = safe_id
        safe_label = topic_name.replace('"', '\\"')
        mermaid_lines.append(f'  {safe_id}["{safe_label}"]')

    for (src, tgt, desc) in edges:
        if src in node_map and tgt in node_map:
            s_id = node_map[src]
            t_id = node_map[tgt]
            safe_desc = desc.replace('"', '\\"')
            mermaid_lines.append(f'  {s_id} -->|"{safe_desc}"| {t_id}')

    mermaid_content = "\n".join(mermaid_lines)
    state["mermaid_graph"] = mermaid_content

    s3_bucket = os.environ.get("S3_BUCKET_NAME")
    if s3_bucket:
        s3_client = boto3.client("s3")
        repo_name = os.getenv("REPO_NAME")
        repo_owner = os.getenv("REPO_OWNER")

        try:
            mermaid_key = f"{repo_name}/{repo_owner}/overall/topic_relationships.mmd"
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=mermaid_key,
                Body=mermaid_content.encode("utf-8"),
                ContentType="text/plain"
            )
            logger.info(f"Uploaded mermaid graph to s3://{s3_bucket}/{mermaid_key}")

            html_content = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
  <script>mermaid.initialize({{ startOnLoad: true }});</script>
</head>
<body>
<div class="mermaid">
{mermaid_content}
</div>
</body>
</html>
"""
            html_key = f"{repo_name}/{repo_owner}/overall/topic_relationships.html"
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=html_key,
                Body=html_content.encode("utf-8"),
                ContentType="text/html"
            )
            logger.info(f"Uploaded mermaid HTML to s3://{s3_bucket}/{html_key}")

            encoded = quote(mermaid_content)
            state["mermaid_image_url"] = f"https://mermaid.ink/svg/{encoded}"

        except Exception as e:
            logger.error(f"Error uploading mermaid graph to S3: {e}")

    return state


def enhance_markdown_with_graph(state: DocumentationState) -> DocumentationState:
    """
    Creates a more detailed Markdown doc with the mermaid graph embedded or linked,
    stored in state["enhanced_markdown"].
    """
    final_summary_text = state.get("final_summary", "")
    structured_summary = parse_final_summary(final_summary_text)
    codebase_doc = structured_summary.get("codebase_documentation", {})

    metadata = {
        "repository": state.get("repo_info", {}),
        "generated_at": state.get("timestamp", ""),
        "analyzed_modules_count": len(state.get("modules", [])),
        "batch_count": len(state.get("batches", []))
    }

    # Build a custom markdown with the existing summary
    markdown = []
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

    overall_summary = codebase_doc.get("overall_summary", "")
    if overall_summary:
        markdown.append("## Overall Summary\n")
        markdown.append(overall_summary + "\n\n")

    markdown.append("## Topic Relationships Visualization\n")
    if "mermaid_image_url" in state:
        markdown.append(f"![Topic Graph]({state['mermaid_image_url']})\n\n")
    else:
        mermaid = state.get("mermaid_graph", "")
        if mermaid:
            markdown.append("```mermaid\n")
            markdown.append(mermaid + "\n")
            markdown.append("```\n\n")

    markdown.append("## Key Projects in the Codebase\n")
    topics = codebase_doc.get("topics", [])
    for topic in topics:
        t_name = topic.get("topic", "Unknown")
        t_summary = topic.get("summary", "")
        t_files = topic.get("files", [])

        markdown.append(f"### {t_name}\n")
        markdown.append(t_summary + "\n\n")
        if t_files:
            markdown.append("#### Associated Files\n")
            for f in t_files:
                markdown.append(f"- `{f}`\n")
            markdown.append("\n")

        markdown.append("#### Role in the Codebase\n")
        markdown.append("Explanation of how it fits, etc.\n\n")

        subtopics = topic.get("sub_topics", [])
        if subtopics:
            markdown.append("#### Sub-Components\n")
            for st in subtopics:
                st_name = st.get("sub_topic", "Unknown Subtopic")
                st_summary = st.get("summary", "")
                st_files = st.get("files", [])
                markdown.append(f"##### {st_name}\n")
                markdown.append(st_summary + "\n\n")
                if st_files:
                    markdown.append("Files:\n")
                    for sf in st_files:
                        markdown.append(f"- `{sf}`\n")
                    markdown.append("\n")

    markdown.append("## Topic Connections\n")
    connections = codebase_doc.get("topic_connections", [])
    if connections:
        for c in connections:
            if c.startswith('-') or c.startswith('*'):
                markdown.append(c + "\n\n")
            else:
                markdown.append("- " + c + "\n\n")

    if "unanswered_questions" in state and state["unanswered_questions"]:
        markdown.append("## Open Questions\n")
        for i, q in enumerate(state["unanswered_questions"], 1):
            markdown.append(f"### Question {i}\n")
            markdown.append(f"**Question:** {q.get('question', 'Unknown')}\n")
            if 'context' in q:
                markdown.append(f"**Context:** {q.get('context', '')}\n")
            markdown.append("\n")

    state["enhanced_markdown"] = "\n".join(markdown)

    # Optionally upload to S3
    s3_bucket = os.environ.get("S3_BUCKET_NAME")
    if s3_bucket:
        repo_name = os.getenv("REPO_NAME")
        repo_owner = os.getenv("REPO_OWNER")
        try:
            s3_client = boto3.client("s3")
            md_key = f"{repo_name}/{repo_owner}/overall/enhanced_documentation.md"
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=md_key,
                Body=state["enhanced_markdown"].encode("utf-8"),
                ContentType="text/markdown"
            )
            logger.info(f"Uploaded enhanced Markdown to s3://{s3_bucket}/{md_key}")
        except Exception as e:
            logger.error(f"Error uploading enhanced Markdown: {e}")

    return state


def store_summary(state: DocumentationState) -> DocumentationState:
    driver = state["driver"]
    final_summary_text = state.get("final_summary", "")
    enhanced_markdown = state.get("enhanced_markdown", "")
    mermaid_graph = state.get("mermaid_graph", "")

    structured_summary = parse_final_summary(final_summary_text)

    summary_query = """
    MERGE (ts:TOPICS_SUMMARY {id: 1})
    SET ts.summary = $final_summary,
        ts.markdown_summary = $markdown_summary,
        ts.enhanced_markdown = $enhanced_markdown,
        ts.mermaid_graph = $mermaid_graph
    RETURN ts
    """

    topic_query = """
    MATCH (ts:TOPICS_SUMMARY {id: 1})
    MERGE (t:TOPIC {name: $name})
    SET t.summary = $summary
    MERGE (ts)-[:HAS_TOPIC]->(t)
    """

    file_query = """
    MATCH (t:TOPIC {name: $topic_name})
    MATCH (m:MODULE {file_path: $file_path})
    MERGE (t)-[:INCLUDES_FILE]->(m)
    """

    connection_query = """
    MATCH (t1:TOPIC {name: $topic1})
    MATCH (t2:TOPIC {name: $topic2})
    MERGE (t1)-[:CONNECTS_TO {description: $description}]->(t2)
    """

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

            session.run(
                summary_query,
                final_summary=final_summary_text,
                markdown_summary=markdown_summary,
                enhanced_markdown=enhanced_markdown,
                mermaid_graph=mermaid_graph
            )

            topics = structured_summary.get("codebase_documentation", {}).get("topics", [])
            for t in topics:
                t_name = t.get("topic", "Unknown Topic")
                t_summary = t.get("summary", "")
                session.run(topic_query, name=t_name, summary=t_summary)
                for fpath in t.get("files", []):
                    try:
                        session.run(file_query, topic_name=t_name, file_path=fpath)
                    except Exception as e:
                        logger.warning(f"Error linking topic '{t_name}' to file '{fpath}': {e}")

                for sub in t.get("sub_topics", []):
                    st_name = f"{t_name} - {sub.get('sub_topic', 'Unknown')}"
                    st_summary = sub.get("summary", "")
                    session.run(topic_query, name=st_name, summary=st_summary)
                    for sf in sub.get("files", []):
                        try:
                            session.run(file_query, topic_name=st_name, file_path=sf)
                        except Exception as e:
                            logger.warning(f"Error linking subtopic '{st_name}' to file '{sf}': {e}")

            connections = structured_summary.get("codebase_documentation", {}).get("topic_connections", [])
            for ctext in connections:
                # naive approach: find any two topics in ctext
                # omitted for brevity
                pass

            for c in state.get("topic_connections", []):
                t1 = c.get("topic1", "")
                t2 = c.get("topic2", "")
                conn_text = c.get("connection", "")
                if t1 and t2 and conn_text:
                    try:
                        session.run(connection_query, topic1=t1, topic2=t2, description=conn_text)
                    except Exception as e:
                        logger.warning(f"Error storing connection '{t1}'<->'{t2}': {e}")

            for q in state.get("unanswered_questions", []):
                try:
                    session.run(
                        unanswered_query,
                        question=q.get("question", ""),
                        context=q.get("context", "")
                    )
                except Exception as e:
                    logger.warning(f"Error storing unanswered question: {e}")

        logger.info("Stored final summary, markdown, and mermaid graph in the KG.")
    except Exception as e:
        logger.error(f"Error storing summary in KG: {e}")
    return state


def upload_summary_to_s3(state: DocumentationState) -> DocumentationState:
    s3_bucket = os.environ.get("S3_BUCKET_NAME")
    repo_name = os.getenv("REPO_NAME")
    repo_owner = os.getenv("REPO_OWNER")
    if not s3_bucket:
        logger.error("S3_BUCKET_NAME not set. Skipping S3 upload.")
        return state

    s3_client = boto3.client("s3")
    final_summary_text = state.get("final_summary", "")
    structured_summary = parse_final_summary(final_summary_text)

    metadata = {
        "repository": state.get("repo_info", {}),
        "generated_at": state.get("timestamp", ""),
        "analyzed_modules_count": len(state.get("modules", [])),
        "batch_count": len(state.get("batches", []))
    }
    structured_summary["metadata"] = metadata
    if state.get("unanswered_questions"):
        structured_summary["unanswered_questions"] = state["unanswered_questions"]

    json_key = f"{repo_name}/{repo_owner}/overall/nested_topics_summary.json"
    try:
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=json_key,
            Body=json.dumps(structured_summary, indent=2).encode("utf-8")
        )
        logger.info(f"Uploaded JSON summary to s3://{s3_bucket}/{json_key}")
    except Exception as e:
        logger.error(f"Error uploading JSON summary to S3: {e}")

    md_content = convert_summary_to_markdown(
        final_summary_text,
        metadata,
        state.get("unanswered_questions", [])
    )
    md_key = f"{repo_name}/{repo_owner}/overall/codebase_documentation.md"
    try:
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=md_key,
            Body=md_content.encode("utf-8"),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded Markdown summary to s3://{s3_bucket}/{md_key}")
    except Exception as e:
        logger.error(f"Error uploading Markdown summary: {e}")

    return state
