import os
import json
import logging
from typing import Dict, Any, List
from neo4j import GraphDatabase
from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.topological_order import get_filtered_topological_order, FileRelevanceScorer, CodeEmbeddingClusterer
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
    """
    Load module documentation from Neo4j, organized by cluster structure.
    This uses the enhanced hierarchical clustering algorithm to prioritize important modules
    and maintain their semantic relationships when creating documentation.
    Only selects files that have documentation available.
    """
    logger.info("Loading modules with cluster information...")
    
    driver = state["driver"]
    
    # Import the clustering functionality
    from codegraph.codegraph.topological_order import FileRelevanceScorer, CodeEmbeddingClusterer
    
    # Initialize the clusterer with auto-tuning enabled
    clusterer = CodeEmbeddingClusterer(
        neo4j_driver=driver,
        auto_tune_parameters=True  # Use adaptive parameters based on codebase size
    )
    
    # Get hierarchical clusters with our enhanced algorithm
    hierarchical_clusters = clusterer.smart_hierarchical_clustering()
    
    # Load documentation for all modules - only modules with documentation will be returned
    with driver.session() as session:
        result = session.run("""
        MATCH (m:MODULE)
        WHERE m.documentation IS NOT NULL AND trim(m.documentation) <> "" AND m.file_path IS NOT NULL
        RETURN m.file_path AS file_path, m.documentation AS documentation, id(m) AS node_id
        """)
        
        modules_by_path = {}
        for record in result:
            modules_by_path[record["file_path"]] = {
                "file_path": record["file_path"],
                "documentation": record["documentation"],
                "node_id": record["node_id"],
                "cluster_id": None,  # Will be set below
                "subcluster_id": None  # Will be set below
            }
    
    if not modules_by_path:
        logger.warning("No modules with documentation found in the database")
        state["modules"] = []
        state["cluster_structure"] = {
            "hierarchical_clusters": {},
            "module_clusters": {}
        }
        return state
        
    # Organize modules by their hierarchical cluster structure
    ordered_modules = []
    module_clusters = {}
    
    # Track clusters with no documentation to log later
    empty_clusters = []
    empty_subclusters = []
    
    # First, identify the cluster and subcluster for each module
    for cluster_id, file_paths in hierarchical_clusters.items():
        # Check if any files in this cluster have documentation
        docs_found = False
        
        # Determine if this is a top-level cluster or subcluster
        if "." in cluster_id:
            parent_id, sub_id = cluster_id.split(".", 1)
            
            # For each file in this subcluster
            cluster_files_with_docs = []
            for file_path in file_paths:
                if file_path in modules_by_path:
                    docs_found = True
                    modules_by_path[file_path]["cluster_id"] = parent_id
                    modules_by_path[file_path]["subcluster_id"] = cluster_id
                    cluster_files_with_docs.append(file_path)
                    
                    # Add to module_clusters dict for tracking
                    if cluster_id not in module_clusters:
                        module_clusters[cluster_id] = []
                    module_clusters[cluster_id].append(modules_by_path[file_path])
            
            # If no files with documentation in this subcluster
            if not docs_found:
                empty_subclusters.append((cluster_id, len(file_paths)))
        else:
            # Top-level cluster
            cluster_files_with_docs = []
            for file_path in file_paths:
                if file_path in modules_by_path:
                    docs_found = True
                    modules_by_path[file_path]["cluster_id"] = cluster_id
                    cluster_files_with_docs.append(file_path)
                    
                    # Add to module_clusters dict for tracking
                    if cluster_id not in module_clusters:
                        module_clusters[cluster_id] = []
                    module_clusters[cluster_id].append(modules_by_path[file_path])
            
            # If no files with documentation in this cluster
            if not docs_found:
                empty_clusters.append((cluster_id, len(file_paths)))
    
    # Now order the modules by cluster structure: first by top-level cluster, then by subcluster
    for cluster_id in sorted(hierarchical_clusters.keys()):
        if "." not in cluster_id:  # Process top-level clusters first
            # Only process clusters with documentation
            if cluster_id not in module_clusters:
                continue
                
            # First add modules that are directly in this top cluster (not in subclusters)
            direct_modules = [m for m in module_clusters.get(cluster_id, []) 
                             if m["subcluster_id"] is None]
            ordered_modules.extend(direct_modules)
            
            # Then process all subclusters of this cluster
            subclusters = sorted([c_id for c_id in hierarchical_clusters.keys() 
                                if c_id.startswith(f"{cluster_id}.") and c_id in module_clusters])
            
            for subcluster_id in subclusters:
                ordered_modules.extend(module_clusters.get(subcluster_id, []))
    
    # Add any modules that weren't in clusters at the end
    unclustered_modules = [m for m in modules_by_path.values() 
                          if m["cluster_id"] is None]
    ordered_modules.extend(unclustered_modules)
    
    # Log statistics about what we loaded
    total_modules = len(ordered_modules)
    clustered_modules = sum(1 for m in ordered_modules if m["cluster_id"] is not None)
    subclustered_modules = sum(1 for m in ordered_modules if m["subcluster_id"] is not None)
    
    logger.info(f"Loaded {total_modules} modules with documentation")
    logger.info(f"  {clustered_modules} modules organized in clusters")
    logger.info(f"  {subclustered_modules} modules organized in subclusters")
    
    # Log empty clusters and subclusters
    if empty_clusters:
        logger.info(f"Found {len(empty_clusters)} clusters with no files containing documentation")
        for cluster_id, file_count in empty_clusters[:5]:  # Log only the first 5
            logger.info(f"  Cluster {cluster_id}: {file_count} files, but none with documentation")
        if len(empty_clusters) > 5:
            logger.info(f"  ... and {len(empty_clusters) - 5} more")
            
    if empty_subclusters:
        logger.info(f"Found {len(empty_subclusters)} subclusters with no files containing documentation")
        for subcluster_id, file_count in empty_subclusters[:5]:  # Log only the first 5
            logger.info(f"  Subcluster {subcluster_id}: {file_count} files, but none with documentation")
        if len(empty_subclusters) > 5:
            logger.info(f"  ... and {len(empty_subclusters) - 5} more")
    
    # Update state with the ordered modules
    state["modules"] = ordered_modules
    
    # Also save the cluster structure for reference in later steps
    state["cluster_structure"] = {
        "hierarchical_clusters": hierarchical_clusters,
        "module_clusters": module_clusters,
        "empty_clusters": empty_clusters,
        "empty_subclusters": empty_subclusters
    }
    
    return state


def create_batches(state: DocumentationState) -> DocumentationState:
    """
    Create batches of module documentation, grouping files by subcluster.
    Files within the same subcluster will be kept together up to the token limit.
    Gracefully handles cases where no files with documentation are available in a subcluster.
    """
    logger.info("Creating batches based on cluster structure...")
    
    modules = state["modules"]
    batch_token_limit = state["batch_token_limit"]
    
    if not modules:
        logger.warning("No modules with documentation available for batch creation")
        state["batches"] = []
        return state
    
    batches = []
    current_batch = []
    current_batch_tokens = 0
    current_subcluster = None
    
    # Helper function to estimate tokens in module documentation
    def estimate_tokens(doc):
        # Rough estimate: 1 token per 4 characters
        return len(doc) // 4 if doc else 0
    
    # Group modules by subcluster first
    modules_by_subcluster = {}
    for module in modules:
        # Skip modules without documentation
        if not module.get("documentation"):
            continue
            
        subcluster_id = module["subcluster_id"] or module["cluster_id"] or "unclustered"
        if subcluster_id not in modules_by_subcluster:
            modules_by_subcluster[subcluster_id] = []
        modules_by_subcluster[subcluster_id].append(module)
    
    # Log empty subclusters for visibility
    cluster_structure = state.get("cluster_structure", {})
    all_subclusters = set()
    for cluster_id in cluster_structure.get("hierarchical_clusters", {}):
        if "." in cluster_id:
            all_subclusters.add(cluster_id)
        
    missing_subclusters = all_subclusters - set(modules_by_subcluster.keys())
    if missing_subclusters:
        logger.info(f"Skipping {len(missing_subclusters)} subclusters with no documentation")
    
    # Process each subcluster that has modules with documentation
    for subcluster_id, subcluster_modules in modules_by_subcluster.items():
        # Empty subcluster check (shouldn't happen with our filtering, but just in case)
        if not subcluster_modules:
            logger.warning(f"Subcluster {subcluster_id} has no modules with documentation - skipping")
            continue
            
        # Start a new batch for this subcluster
        if current_batch and (current_subcluster != subcluster_id or 
                             current_batch_tokens + estimate_tokens(subcluster_modules[0]["documentation"]) > batch_token_limit):
            # Finalize the current batch
            if current_batch:
                batches.append({
                    "modules": current_batch,
                    "cluster_id": current_batch[0]["cluster_id"],
                    "subcluster_id": current_subcluster
                })
                current_batch = []
                current_batch_tokens = 0
        
        current_subcluster = subcluster_id
        
        # Process modules in this subcluster
        for module in subcluster_modules:
            doc = module["documentation"]
            tokens = estimate_tokens(doc)
            
            # Skip empty documentation (should be caught earlier, but double-check)
            if not doc:
                continue
                
            # If this module would exceed the batch limit, start a new batch
            if current_batch and current_batch_tokens + tokens > batch_token_limit:
                batches.append({
                    "modules": current_batch,
                    "cluster_id": current_batch[0]["cluster_id"],
                    "subcluster_id": current_subcluster
                })
                current_batch = []
                current_batch_tokens = 0
            
            # Add module to current batch
            current_batch.append(module)
            current_batch_tokens += tokens
    
    # Don't forget the last batch
    if current_batch:
        batches.append({
            "modules": current_batch,
            "cluster_id": current_batch[0]["cluster_id"],
            "subcluster_id": current_subcluster
        })
    
    # Log batching statistics
    logger.info(f"Created {len(batches)} batches from {len(modules)} modules")
    if batches:
        logger.info(f"Average modules per batch: {sum(len(b['modules']) for b in batches) / len(batches) if batches else 0:.1f}")
    
    # Update state with the batches
    state["batches"] = batches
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
    """
    Process batches of module documentation, generating summaries that take into account
    cluster/subcluster context for better semantic coherence.
    """
    llm = state["llm"]
    batches = state.get("batches", [])
    batch_summaries = []
    
    if not batches:
        logger.warning("No batches to process.")
        state["batch_summaries"] = []
        return state
        
    logger.info(f"Processing {len(batches)} batches...")
    
    # Create prompt template
    base_system_prompt = """
    You are an expert software developer tasked with creating high-quality documentation.
    Analyze the following set of related code files and create a detailed summary.
    
    Guidelines:
    - Focus on the purpose, functionality, and relationships between these files
    - Identify key abstractions, patterns, and important classes/functions
    - Note any interesting implementation details or architecture decisions
    - Explain how these files work together within their component
    - Be specific and detailed about the code's functionality
    - Maintain technical accuracy and use proper software engineering terminology
    """
    
    for idx, batch in enumerate(batches):
        modules = batch.get("modules", [])
        cluster_id = batch.get("cluster_id")
        subcluster_id = batch.get("subcluster_id")
        
        if not modules:
            continue
            
        # Enhance system prompt with cluster context if available
        system_prompt = base_system_prompt
        if cluster_id or subcluster_id:
            # Add context about this being part of a specific cluster/subcluster
            context_prompt = "\nAdditional context:"
            if subcluster_id:
                context_prompt += f"\n- These files belong to subcluster {subcluster_id}"
            elif cluster_id:
                context_prompt += f"\n- These files belong to cluster {cluster_id}"
            context_prompt += "\n- Files in the same cluster/subcluster are semantically related and should be analyzed together"
            system_prompt += context_prompt
        
        batch_text = f"BATCH {idx+1} - Processing {len(modules)} files"
        if subcluster_id:
            batch_text += f" from subcluster {subcluster_id}"
        elif cluster_id:
            batch_text += f" from cluster {cluster_id}" 
        batch_text += ":\n\n"
        
        file_list = []
        for module in modules:
            file_path = module.get("file_path", "")
            file_list.append(file_path)
            doc = module.get("documentation", "")
            
            # Add module information to batch text
            batch_text += f"File: {file_path}\n"
            batch_text += f"Documentation:\n{doc}\n\n"
            batch_text += "-" * 80 + "\n\n"
        
        # Add file relationship context to help LLM understand connections
        if len(file_list) > 1:
            file_context = "These files are semantically related and part of the same component:\n"
            file_context += ", ".join(file_list)
            batch_text += f"\nFile relationships: {file_context}\n\n"
        
        logger.info(f"Processing batch {idx+1} with {len(modules)} files...")
        
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": batch_text}
            ]
            
            response = llm.invoke(messages)
            summary = response.content.strip()
            
            # Add metadata to the summary for later use
            summary_with_metadata = {
                "summary": summary,
                "file_count": len(modules),
                "files": file_list,
                "cluster_id": cluster_id,
                "subcluster_id": subcluster_id
            }
            
            batch_summaries.append(summary_with_metadata)
            logger.info(f"Successfully processed batch {idx+1}")
        except Exception as e:
            logger.error(f"Error processing batch {idx+1}: {str(e)}")
            # Add a placeholder if processing failed
            batch_summaries.append({
                "summary": f"Error processing batch {idx+1}: {str(e)}",
                "file_count": len(modules),
                "files": file_list,
                "cluster_id": cluster_id,
                "subcluster_id": subcluster_id,
                "error": True
            })
    
    state["batch_summaries"] = batch_summaries
    logger.info(f"Completed processing of {len(batch_summaries)} batch summaries")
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
    """
    Aggregate batch summaries into a global summary, organizing content based on cluster/subcluster structure.
    This ensures semantically related files are described together for a more cohesive documentation.
    """
    llm = state["llm"]
    batch_summaries = state.get("batch_summaries", [])
    repo_description = state.get("repo_description", "")
    identified_topics = state.get("identified_topics", [])
    topic_connections = state.get("topic_connections", [])
    
    if not batch_summaries:
        logger.warning("No batch summaries to aggregate.")
        state["global_summary"] = "No content available for summary generation."
        return state
    
    logger.info(f"Aggregating {len(batch_summaries)} batch summaries...")
    
    # Group summaries by cluster structure
    cluster_summaries = {}
    
    # First, group by top-level clusters
    for summary in batch_summaries:
        if isinstance(summary, str):
            # Handle old-format summaries
            continue
            
        cluster_id = summary.get("cluster_id")
        if not cluster_id:
            # Handle unclustered summaries
            cluster_id = "unclustered"
            
        if cluster_id not in cluster_summaries:
            cluster_summaries[cluster_id] = []
            
        cluster_summaries[cluster_id].append(summary)
    
    # Sort clusters
    sorted_clusters = sorted(cluster_summaries.keys())
    
    # Prepare the context for aggregation
    combined_text = ""
    
    # Add repo description if available
    if repo_description:
        combined_text += f"Repository Description: {repo_description}\n\n"
    
    # Add identified topics if available
    if identified_topics:
        combined_text += "Identified Topics:\n"
        for topic in identified_topics:
            topic_name = topic.get("topic", "")
            topic_files = topic.get("files", [])
            topic_desc = topic.get("description", "")
            
            combined_text += f"- {topic_name}: {topic_desc}\n"
            if topic_files:
                combined_text += f"  Files: {', '.join(topic_files[:5])}"
                if len(topic_files) > 5:
                    combined_text += f" and {len(topic_files) - 5} more"
                combined_text += "\n"
        combined_text += "\n"
    
    # Add topic connections if available
    if topic_connections:
        combined_text += "Topic Connections:\n"
        for connection in topic_connections:
            source = connection.get("source", "")
            target = connection.get("target", "")
            relationship = connection.get("connection", "")
            
            combined_text += f"- {source} {relationship} {target}\n"
        combined_text += "\n"
    
    # Add summaries organized by cluster
    combined_text += "Summaries by Cluster:\n\n"
    
    for cluster_id in sorted_clusters:
        cluster_label = f"Cluster {cluster_id}"
        if cluster_id == "unclustered":
            cluster_label = "Unclustered Files"
            
        combined_text += f"## {cluster_label}\n\n"
        
        # Group by subcluster if available
        subcluster_summaries = {}
        non_subclustered = []
        
        for summary in cluster_summaries[cluster_id]:
            subcluster_id = summary.get("subcluster_id")
            if subcluster_id:
                if subcluster_id not in subcluster_summaries:
                    subcluster_summaries[subcluster_id] = []
                subcluster_summaries[subcluster_id].append(summary)
            else:
                non_subclustered.append(summary)
        
        # Add non-subclustered summaries first
        if non_subclustered:
            for summary in non_subclustered:
                summary_text = summary.get("summary", "")
                file_list = summary.get("files", [])
                
                combined_text += f"Files: {', '.join(file_list)}\n"
                combined_text += f"Summary: {summary_text}\n\n"
                combined_text += "-" * 40 + "\n\n"
        
        # Add subclusters
        sorted_subclusters = sorted(subcluster_summaries.keys())
        for subcluster_id in sorted_subclusters:
            subcluster_label = f"Subcluster {subcluster_id}"
            combined_text += f"### {subcluster_label}\n\n"
            
            for summary in subcluster_summaries[subcluster_id]:
                summary_text = summary.get("summary", "")
                file_list = summary.get("files", [])
                
                combined_text += f"Files: {', '.join(file_list)}\n"
                combined_text += f"Summary: {summary_text}\n\n"
                combined_text += "-" * 40 + "\n\n"
    
    # Create prompt for generating the global summary
    system_prompt = """
    You are an expert technical writer tasked with creating a comprehensive and cohesive documentation for a software project.
    Your task is to synthesize multiple summaries of code components into a unified global summary that captures the architecture, design, and key functionality.
    
    Guidelines:
    - Create a well-structured, clear, and comprehensive documentation
    - Organize information logically by related components and functionality
    - Highlight architectural patterns and design principles
    - Maintain technical accuracy and use proper software engineering terminology
    - Emphasize how different components work together
    - Address any important topics or connections explicitly mentioned
    - Organize your response as a cohesive documentation chapter, not as a list of summaries
    """
    
    user_prompt = f"""
    Based on the following summaries organized by cluster, generate a comprehensive global summary of the codebase.
    Create a cohesive narrative that explains the architecture and organization of the code.
    
    {combined_text}
    """
    
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = llm.invoke(messages)
        global_summary = response.content.strip()
        
        state["global_summary"] = global_summary
        logger.info("Successfully generated global summary")
    except Exception as e:
        logger.error(f"Error generating global summary: {str(e)}")
        state["global_summary"] = f"Error generating global summary: {str(e)}"
    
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
