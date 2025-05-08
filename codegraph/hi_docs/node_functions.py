import os
import json
import logging
import re
from typing import Dict, Any, List
from neo4j import GraphDatabase
from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from codegraph.codegraph.topological_order import FileRelevanceScorer, CodeEmbeddingClusterer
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
    This uses the smart hierarchical clustering algorithm to prioritize important modules
    and maintain their semantic relationships when creating documentation.
    Only selects files that have documentation available.
    """
    logger.info("Loading modules with cluster information...")
    
    driver = state["driver"]
    
    # Initialize the clusterer with auto-tuning enabled
    clusterer = CodeEmbeddingClusterer(
        neo4j_driver=driver,
        auto_tune_parameters=True  # Use adaptive parameters based on codebase size
    )
    
    # Get file relevance scores for prioritization
    file_scorer = FileRelevanceScorer(driver)
    file_scores = file_scorer.compute_file_scores()
    
    # Get smart hierarchical clusters
    hierarchical_clusters = clusterer.smart_hierarchical_clustering()
    
    logger.info(f"Retrieved {len(hierarchical_clusters)} cluster groups")
    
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
                "subcluster_id": None,  # Will be set below
                "relevance_score": file_scores.get(record["file_path"], 0)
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
    
    # Calculate cluster relevance scores based on sum of file relevance scores
    cluster_relevance = {}
    for cluster_id, modules in module_clusters.items():
        cluster_relevance[cluster_id] = sum(m["relevance_score"] for m in modules)
    
    # Sort clusters by relevance score (highest first)
    sorted_clusters = sorted(cluster_relevance.items(), key=lambda x: x[1], reverse=True)
    
    # Now order the modules by cluster relevance: first process most relevant clusters
    for cluster_id, _ in sorted_clusters:
        if "." not in cluster_id:  # Process top-level clusters first
            # Only process clusters with documentation
            if cluster_id not in module_clusters:
                continue
                
            # First add modules that are directly in this top cluster (not in subclusters)
            direct_modules = [m for m in module_clusters.get(cluster_id, []) 
                             if m["subcluster_id"] is None]
            
            # Sort by relevance score
            direct_modules.sort(key=lambda m: m["relevance_score"], reverse=True)
            ordered_modules.extend(direct_modules)
            
            # Then process all subclusters of this cluster
            subclusters = sorted([c_id for c_id in hierarchical_clusters.keys() 
                                if c_id.startswith(f"{cluster_id}.") and c_id in module_clusters])
            
            # Sort subclusters by relevance
            subcluster_relevance = []
            for subcluster_id in subclusters:
                relevance = sum(m["relevance_score"] for m in module_clusters[subcluster_id])
                subcluster_relevance.append((subcluster_id, relevance))
            
            subcluster_relevance.sort(key=lambda x: x[1], reverse=True)
            
            for subcluster_id, _ in subcluster_relevance:
                # Sort modules in subcluster by relevance score
                subcluster_modules = sorted(module_clusters[subcluster_id], 
                                           key=lambda m: m["relevance_score"], 
                                           reverse=True)
                ordered_modules.extend(subcluster_modules)
    
    # Add any modules that weren't in clusters at the end
    unclustered_modules = [m for m in modules_by_path.values() 
                          if m["cluster_id"] is None]
    
    # Sort unclustered modules by relevance
    unclustered_modules.sort(key=lambda m: m["relevance_score"], reverse=True)
    ordered_modules.extend(unclustered_modules)
    
    # Log statistics about what we loaded
    total_modules = len(ordered_modules)
    clustered_modules = sum(1 for m in ordered_modules if m["cluster_id"] is not None)
    subclustered_modules = sum(1 for m in ordered_modules if m["subcluster_id"] is not None)
    
    logger.info(f"Loaded {total_modules} modules with documentation")
    logger.info(f"  {clustered_modules} modules organized in clusters")
    logger.info(f"  {subclustered_modules} modules organized in subclusters")
    
    # Log top clusters by relevance
    if sorted_clusters:
        logger.info("Top 5 most relevant clusters:")
        for cluster_id, score in sorted_clusters[:5]:
            cluster_size = len(module_clusters.get(cluster_id, []))
            logger.info(f"  Cluster {cluster_id}: {cluster_size} files, relevance score: {score:.4f}")
    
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
        "cluster_relevance": cluster_relevance,
        "empty_clusters": empty_clusters,
        "empty_subclusters": empty_subclusters
    }
    
    return state


def create_batches(state: DocumentationState) -> DocumentationState:
    """
    Create batches of module documentation, grouping files by subcluster.
    Files within the same subcluster will be kept together up to the token limit.
    Prioritizes clusters with higher relevance scores.
    """
    logger.info("Creating batches based on cluster structure and relevance...")
    
    modules = state["modules"]
    batch_token_limit = state["batch_token_limit"]
    cluster_structure = state.get("cluster_structure", {})
    
    if not modules:
        logger.warning("No modules with documentation available for batch creation")
        state["batches"] = []
        return state
    
    batches = []
    
    # Helper function to estimate tokens in module documentation
    def estimate_tokens(doc):
        # Rough estimate: 1 token per 4 characters
        return len(doc) // 4 if doc else 0
    
    # Group modules by subcluster/cluster
    modules_by_subcluster = {}
    for module in modules:
        # Skip modules without documentation
        if not module.get("documentation"):
            continue
            
        # Determine the appropriate cluster group ID
        if module.get("subcluster_id"):
            group_id = module["subcluster_id"]
        elif module.get("cluster_id"):
            group_id = module["cluster_id"]
        else:
            group_id = "unclustered"
            
        if group_id not in modules_by_subcluster:
            modules_by_subcluster[group_id] = []
        modules_by_subcluster[group_id].append(module)
    
    # Get cluster relevance scores from state
    cluster_relevance = cluster_structure.get("cluster_relevance", {})
    
    # Create a list of all cluster groups, including both clusters and subclusters
    # Sort by relevance score (highest first)
    all_cluster_groups = []
    
    # First, add groups with relevance scores (from cluster_relevance)
    for group_id in modules_by_subcluster:
        if group_id in cluster_relevance:
            all_cluster_groups.append((group_id, cluster_relevance[group_id]))
        elif "." in group_id:
            # For subclusters, use their parent cluster's score if available
            parent_id = group_id.split(".")[0]
            if parent_id in cluster_relevance:
                all_cluster_groups.append((group_id, cluster_relevance[parent_id]))
            else:
                # Calculate score as sum of module relevance scores
                relevance = sum(m.get("relevance_score", 0) for m in modules_by_subcluster[group_id])
                all_cluster_groups.append((group_id, relevance))
        else:
            # Calculate score as sum of module relevance scores
            relevance = sum(m.get("relevance_score", 0) for m in modules_by_subcluster[group_id])
            all_cluster_groups.append((group_id, relevance))
    
    # Sort by relevance score (highest first)
    all_cluster_groups.sort(key=lambda x: x[1], reverse=True)
    
    logger.info(f"Creating batches from {len(all_cluster_groups)} cluster groups")
    
    # Create batches from sorted cluster groups
    for group_id, relevance_score in all_cluster_groups:
        group_modules = modules_by_subcluster[group_id]
        
        # Sort modules within the group by relevance score
        group_modules.sort(key=lambda m: m.get("relevance_score", 0), reverse=True)
        
        # Calculate total token count for this group
        group_tokens = sum(estimate_tokens(m["documentation"]) for m in group_modules)
        
        # If the entire group fits into a batch, keep it together
        if group_tokens <= batch_token_limit:
            batches.append({
                "modules": group_modules,
                "cluster_id": group_modules[0].get("cluster_id"),
                "subcluster_id": group_id if "." in group_id else None,
                "relevance_score": relevance_score
            })
        else:
            # Split the group into multiple batches while respecting the token limit
            current_batch = []
            current_batch_tokens = 0
            
            for module in group_modules:
                module_tokens = estimate_tokens(module["documentation"])
                
                # If this module would exceed the batch limit, start a new batch
                if current_batch and current_batch_tokens + module_tokens > batch_token_limit:
                    batches.append({
                        "modules": current_batch,
                        "cluster_id": current_batch[0].get("cluster_id"),
                        "subcluster_id": group_id if "." in group_id else None,
                        "relevance_score": relevance_score
                    })
                    current_batch = []
                    current_batch_tokens = 0
                
                # Add module to current batch
                current_batch.append(module)
                current_batch_tokens += module_tokens
            
            # Don't forget the last batch
            if current_batch:
                batches.append({
                    "modules": current_batch,
                    "cluster_id": current_batch[0].get("cluster_id"),
                    "subcluster_id": group_id if "." in group_id else None,
                    "relevance_score": relevance_score
                })
    
    # Sort final batches by relevance score
    batches.sort(key=lambda b: b.get("relevance_score", 0), reverse=True)
    
    # Log batching statistics
    logger.info(f"Created {len(batches)} batches from {len(modules)} modules")
    
    # Log info about top batches
    if batches:
        logger.info(f"Average modules per batch: {sum(len(b['modules']) for b in batches) / len(batches):.1f}")
        logger.info("Top 5 most relevant batches:")
        for i, batch in enumerate(batches[:5], 1):
            cluster_info = f"Cluster {batch.get('cluster_id')}"
            if batch.get("subcluster_id"):
                cluster_info += f", Subcluster {batch.get('subcluster_id')}"
            logger.info(f"  Batch {i}: {len(batch['modules'])} modules, {cluster_info}, "
                       f"relevance: {batch.get('relevance_score', 0):.4f}")
    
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
        # Ensure we are iterating over the list of modules, not the batch dict's keys
        modules_in_batch = batch.get("modules", []) if isinstance(batch, dict) else []
        batch_files = [m.get("file_path", "") for m in modules_in_batch]
        batch_sample = "\n".join([f"- {fp}" for fp in batch_files[:5]])
        if len(batch_files) > 5:
            batch_sample += f"\n- ... and {len(batch_files) - 5} more"

        batch_relationships = []
        for module in modules_in_batch:
            file_path = module.get("file_path", "")
            # dependencies may be list of dicts or strings; normalize to file_path strings
            raw_deps = module.get("dependencies", [])
            dep_paths: List[str] = []
            for dep in raw_deps:
                if isinstance(dep, str):
                    dep_paths.append(dep)
                elif isinstance(dep, dict):
                    dp = dep.get("file_path") or dep.get("dependency_path") or ""
                    if dp:
                        dep_paths.append(dp)
            if dep_paths:
                deps_str = ", ".join(dep_paths[:5])
                if len(dep_paths) > 5:
                    deps_str += f", and {len(dep_paths) - 5} more"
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
    raw_batch_summaries = state.get("batch_summaries", [])

    # Convert any dict-style batch summaries to their text component
    batch_summaries: List[str] = []
    for item in raw_batch_summaries:
        if isinstance(item, dict):
            batch_summaries.append(item.get("summary", ""))
        else:
            batch_summaries.append(str(item))

    all_summaries = "\n\n===BATCH SEPARATOR===\n\n".join(batch_summaries)

    prompt = """
Analyze these batch summaries. Each is separated by "===BATCH SEPARATOR===".
Identify high-level product capabilities or features as main topics, with technical implementation aspects as sub-topics.

IMPORTANT CONSTRAINTS:
- Limit to a MAXIMUM of 10-12 main topics. Ideally fewer than this MAXIMUM range.
- Each main topic should have MAXIMUM 1-3 sub-topics 
- The TOTAL number of topics and sub-topics combined should NOT exceed 25
- Group and consolidate similar capabilities into broader topics
- Ensure the topics still cover ALL major functionality in the codebase
- Prioritize by importance - focus on core product capabilities

For example, in a recommendation system, instead of having separate topics for "User Preferences", "Preference Storage", and "Preference Analysis", consolidate them into a single topic "User Preference Management" with appropriate sub-topics.

DO NOT use code structure as the primary organizing principle. Instead, focus on what product capabilities/features the code implements.

Return JSON in the form:
{
  "main_topics": [
    {
      "topic": "Product Feature/Capability Name",
      "summary": "Description of what this capability does for users/customers",
      "files": ["file1.py", "file2.py"],
      "mentioned_in_batches": [1, 2],
      "sub_topics": [
        {
          "topic": "Technical Implementation Aspect",
          "summary": "How this aspect works technically",
          "files": ["specific_file.py"],
          "mentioned_in_batches": [2]
        }
      ]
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
                        # Count total topics and subtopics
                        total_topics = len(topics)
                        total_subtopics = sum(len(topic.get("sub_topics", [])) for topic in topics)
                        total = total_topics + total_subtopics
                        logger.info(f"Extracted {total_topics} main topics and {total_subtopics} sub-topics (total: {total}).")
                        
                        # If we have too many topics, try to consolidate
                        if total > 30:  # Give some buffer above the target of 25
                            logger.warning(f"Too many topics and subtopics ({total}), attempting consolidation.")
                            return extract_topics_from_summaries_fallback(state)
                        
                        state["identified_topics"] = topics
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
    raw_batch_summaries = state.get("batch_summaries", [])

    # Convert any dict-style batch summaries to their text component
    batch_summaries: List[str] = []
    for item in raw_batch_summaries:
        if isinstance(item, dict):
            batch_summaries.append(item.get("summary", ""))
        else:
            batch_summaries.append(str(item))

    all_summaries = "\n\n===BATCH SEPARATOR===\n\n".join(batch_summaries)

    prompt = """
We couldn't parse the topic structure well. Please identify high-level product capabilities or features from this codebase, with their files and a short description, in JSON format.

IMPORTANT CONSTRAINTS:
- Limit to a MAXIMUM of 10-15 topics total
- Group and consolidate similar capabilities into broader topics
- Ensure the topics still cover ALL major functionality in the codebase
- Prioritize by importance - focus on core product capabilities

IMPORTANT: Think about what the codebase DOES from a product perspective, not how it's structured. Focus on user-facing capabilities, business functions, or product features.

For example, instead of listing "Authentication Module", "Login System", and "User Permissions" as separate topics, consolidate them into a single topic "User Authentication & Authorization".

Return a JSON array like:
[
  {
    "topic": "Product Feature Name",
    "summary": "What this feature does for users/customers",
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
                    # Check the length of extracted topics
                    if len(valid_topics) > 15:
                        logger.warning(f"Fallback extracted too many topics ({len(valid_topics)}). Limiting to 15 most important.")
                        # Sort by number of files (as a proxy for importance) and take the top 15
                        valid_topics = sorted(valid_topics, key=lambda t: len(t.get("files", [])), reverse=True)[:15]
                    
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
    raw_batch_summaries = state.get("batch_summaries", [])

    # Convert any dict-style batch summaries to their text component
    batch_summaries: List[str] = []
    for item in raw_batch_summaries:
        if isinstance(item, dict):
            batch_summaries.append(item.get("summary", ""))
        else:
            batch_summaries.append(str(item))

    all_summaries = "\n\n===BATCH SEPARATOR===\n\n".join(batch_summaries)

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
    if state.get("repo_description"):
        combined_text += f"Repository Description: {state.get('repo_description')}\n\n"
    
    # Add identified topics if available
    if state.get("identified_topics"):
        combined_text += "Identified Topics:\n"
        for topic in state.get("identified_topics"):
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
    """
    Generate a comprehensive codebase summary focused on textual relationships
    rather than using knowledge graph queries.
    
    This function creates documentation specifically designed for AI coding agents.
    """
    llm = state["llm"]
    repo_description = state.get("repo_description", "")
    repo_info = state.get("repo_info", {})
    identified_topics = state.get("identified_topics", [])
    batches = state.get("batches", [])
    global_summary = state.get("global_summary", "")
    
    # Repository context information
    repo_context = ""
    if repo_description:
        repo_context = f"Repository Description: {repo_description}\n\n"
    if repo_info:
        if isinstance(repo_info, dict):
            repo_context += (
                f"Repository Info: {repo_info.get('name', '')} ({repo_info.get('language', '')})\n"
                f"File count: {repo_info.get('file_count', 0)}\n\n"
            )
        else:
            logger.warning(f"repo_info is not a dictionary but {type(repo_info).__name__}")
    
    # Process batch information for a better understanding of the codebase
    batch_summaries = []
    for idx, batch in enumerate(batches):
        # Extract modules from the batch
        modules_in_batch = batch.get("modules", []) if isinstance(batch, dict) else []
        if modules_in_batch:
            batch_info = {
                "index": idx,
                "files": [m.get("file_path", "") for m in modules_in_batch],
                "summary": batch.get("summary", "")
            }
            batch_summaries.append(batch_info)
    
    # Topics information
    topics_text = ""
    if identified_topics:
        topics_text = "Identified Topics:\n\n"
        for i, t in enumerate(identified_topics, 1):
            topics_text += (
                f"{i}. {t.get('topic', 'Unknown')}:\n"
                f"   Summary: {t.get('summary', '')}\n"
                f"   Files: {', '.join(t.get('files', [])[:5])}\n\n"
            )
    
    # Get S3 bucket and repository information for documentation paths
    s3_bucket = os.environ.get("S3_BUCKET_NAME", "")
    repo_name = os.environ.get("REPO_NAME", "")
    repo_owner = os.environ.get("REPO_OWNER", "")
    
    # Documentation paths information
    doc_paths_info = f"""
## Documentation Locations

This high-level documentation provides an overview of the entire codebase. For more detailed information, refer to:

1. **File-level Documentation**
   - Location: {repo_name}/{repo_owner}/module/
   - Purpose: Detailed documentation of individual files, their purpose, and how they integrate with the rest of the codebase
   - Usage: Reference when you need to understand a specific file's implementation details, dependencies, and API

2. **Topic-wise Documentation**
   - Location: {repo_name}/{repo_owner}/topicwise/
   - Purpose: Functional documentation organized by logical topics/features rather than file structure
   - Usage: Reference when you need to understand a specific feature or component that spans multiple files

3. **AI Agent Usage Guide**
   - Contains best practices for AI agents interacting with this codebase
   - Use this guide to understand how to efficiently navigate and modify the codebase
"""

    # Build batch summary text
    batch_analysis = ""
    if batch_summaries:
        batch_analysis = "Batch Analysis:\n\n"
        for batch in batch_summaries:
            batch_idx = batch.get("index", 0)
            files = batch.get("files", [])
            summary = batch.get("summary", "")
            
            if files:
                file_examples = files[:5]
                file_str = ", ".join(file_examples)
                if len(files) > 5:
                    file_str += f", and {len(files) - 5} more files"
                
                batch_analysis += f"Batch {batch_idx + 1}: {file_str}\n"
                if summary:
                    batch_analysis += f"Summary: {summary}\n\n"
    
    # Create the prompt for generating the final summary
    prompt = f"""
{repo_context}Based on all the information provided, create a comprehensive codebase documentation guide for AI coding agents. 

This documentation MUST include the following sections:

## 1. Codebase Overview
Provide a concise 2-3 paragraph summary of the entire codebase's purpose and main functionality.

## 2. Key Components and Architecture
Create a structured breakdown of the main components, how they fit together, and their roles in the overall architecture.

## 3. File Structure Guide
Describe the organization of the codebase (folders and key files), explaining the purpose of main directories and how they relate to the overall architecture.

## 4. Where to Look
For each of the following common tasks, specify exactly where in the codebase an AI agent should look:
- Understanding the main business logic
- Finding API definitions and endpoints
- Identifying data models and schemas
- Locating utility functions and helpers
- Understanding the configuration system
- Finding tests and examples

## 5. Key Projects in the Codebase
List each major project/module with:
- A concise description
- Its key files and their purposes
- Any subtopics or subcomponents
- Technical considerations important for modifications

## 6. Component Relationships
IMPORTANT: Instead of a visual diagram, provide a clear textual description of how the major components interact.
Focus on key dependencies, data flows, and which components call or use each other.
Format this as a list of relationships (e.g., "Component A sends data to Component B", "Component C depends on Component D").

{doc_paths_info}

## 7. AI Agent Usage Guide
Provide specific instructions for AI coding agents on how to effectively use this documentation and the various documentation types when making code changes or additions.

Base your documentation on the following information:
{topics_text}
{batch_analysis}

Global Summaries:
{global_summary}
"""

    try:
        response = llm.invoke(prompt)
        final_summary_text = response.content
        state["final_summary"] = final_summary_text

        logger.info("Generated final aggregated summary with AI agent guidance.")
    except Exception as e:
        logger.error(f"Error generating final summary: {e}")
        # Fallback to global summary if there's an error
        state["final_summary"] = state.get("global_summary", "")

    return state


def generate_component_relationships(state: DocumentationState) -> DocumentationState:
    """
    Generates a textual representation of topic/component relationships,
    stores it in state["component_relationships_text"].
    """
    identified_topics = state.get("identified_topics", [])
    
    # Parse final summary for connections
    final_summary_text = state.get("final_summary", "")
    structured_summary = parse_final_summary(final_summary_text)
    codebase_doc = structured_summary.get("codebase_documentation", {})
    final_topics = codebase_doc.get("topics", [])
    final_connections = codebase_doc.get("topic_connections", [])

    # Build a set of topic names & subtopics
    all_topic_names = set()
    component_relationships = []

    # Process identified topics
    for t in identified_topics:
        all_topic_names.add(t["topic"])
        
        # Process subtopics
        for st in t.get("sub_topics", []):
            subname = st.get("sub_topic", "")
            if subname:
                all_topic_names.add(subname)
                component_relationships.append(f"- {t['topic']} contains {subname}")
        
        # Look for relationships based on file dependencies
        topic_files = set(t.get("files", []))
        for other_topic in identified_topics:
            if t["topic"] == other_topic["topic"]:
                continue
                
            other_files = set(other_topic.get("files", []))
            # Check for overlap or known relationships
            if topic_files.intersection(other_files):
                component_relationships.append(f"- {t['topic']} shares files with {other_topic['topic']}")

    # Process topics from final summary
    for t in final_topics:
        topic_name = t.get("topic", "")
        if topic_name:
            all_topic_names.add(topic_name)
        for st in t.get("sub_topics", []):
            subname = st.get("sub_topic", "")
            if subname:
                all_topic_names.add(subname)
                component_relationships.append(f"- {topic_name} contains {subname}")

    # Add connections from the final summary
    for ctext in final_connections:
        if ctext not in component_relationships:
            component_relationships.append(f"- {ctext}")
    
    # Extract relationships from the Component Relationships section in final_summary
    component_section_pattern = r"## (?:6\.|[Cc]omponent) [Rr]elationships\s+(.*?)(?:\n##|\Z)"
    component_section_match = re.search(component_section_pattern, final_summary_text, re.DOTALL)
    
    if component_section_match:
        component_section = component_section_match.group(1).strip()
        # Extract bullet points or relationship statements
        for line in component_section.split('\n'):
            line = line.strip()
            if line.startswith('-') or line.startswith('*'):
                relationship = line[1:].strip()
                if relationship and relationship not in component_relationships:
                    component_relationships.append(f"- {relationship}")
            elif ' ' in line and not line.startswith('#'):
                # Potential relationship statement
                relationship = line.strip()
                if relationship and relationship not in component_relationships:
                    component_relationships.append(f"- {relationship}")

    # Sort relationships for readability and remove duplicates
    component_relationships = sorted(list(set(component_relationships)))
    
    # Build the final component relationships text
    relationships_text = "# Component Relationships\n\n"
    relationships_text += "The following relationships between components have been identified in the codebase:\n\n"
    relationships_text += "\n".join(component_relationships)
    
    # Store in state
    state["component_relationships_text"] = relationships_text
    logger.info(f"Generated textual representation of {len(component_relationships)} component relationships")

    # For compatibility, store an empty string in mermaid_graph
    state["mermaid_graph"] = ""
    state["mermaid_image_url"] = ""

    return state


def enhance_markdown_with_relationships(state: DocumentationState) -> DocumentationState:
    """
    Creates a more detailed Markdown doc with the component relationships embedded,
    formatted specifically for AI agents with enhanced navigation and structure.
    Stored in state["enhanced_markdown"].
    """
    # Add diagnostic logging to help debug issues
    logger.info("Starting enhance_markdown_with_relationships function")
    
    try:
        final_summary_text = state.get("final_summary", "")
        logger.debug(f"Final summary text length: {len(final_summary_text)}")
        
        structured_summary = parse_final_summary(final_summary_text)
        if not isinstance(structured_summary, dict):
            logger.warning(f"structured_summary is not a dictionary but {type(structured_summary).__name__}")
            structured_summary = {}
            
        codebase_doc = structured_summary.get("codebase_documentation", {})
        if not isinstance(codebase_doc, dict):
            logger.warning(f"codebase_doc is not a dictionary but {type(codebase_doc).__name__}")
            codebase_doc = {}
            
        component_relationships_text = state.get("component_relationships_text", "")
        logger.debug(f"Component relationships text length: {len(component_relationships_text)}")

        # Get S3 bucket and repository information for documentation paths - get once and reuse
        s3_bucket_name = os.environ.get("S3_BUCKET_NAME", "")
        repo_name = os.environ.get("REPO_NAME", "")
        repo_owner = os.environ.get("REPO_OWNER", "")
        
        logger.debug(f"Environment variables: S3_BUCKET_NAME={s3_bucket_name}, REPO_NAME={repo_name}, REPO_OWNER={repo_owner}")
        
        # Get repo_info safely
        repo_info = state.get("repo_info", {})
        if not isinstance(repo_info, dict):
            logger.warning(f"repo_info is not a dictionary but {type(repo_info).__name__}")
            repo_info = {}
            
        metadata = {
            "repository": repo_info,
            "generated_at": state.get("timestamp", ""),
            "analyzed_modules_count": len(state.get("modules", [])),
            "batch_count": len(state.get("batches", [])),
            "s3_bucket_name": s3_bucket_name,
            "repo_name": repo_name,
            "repo_owner": repo_owner
        }
        
        # Ensure we have valid metadata
        logger.debug(f"Metadata: {metadata}")
    except Exception as e:
        logger.error(f"Error initializing enhance_markdown_with_relationships: {e}")
        # Create fallback values for the rest of the function
        final_summary_text = ""
        structured_summary = {}
        codebase_doc = {}
        component_relationships_text = ""
        s3_bucket_name = ""
        repo_name = ""
        repo_owner = ""
        metadata = {
            "repository": {},
            "generated_at": "",
            "analyzed_modules_count": 0,
            "batch_count": 0,
            "s3_bucket_name": "",
            "repo_name": "",
            "repo_owner": ""
        }

    # Build a custom markdown with the existing summary
    markdown = []
    markdown.append("# Codebase Documentation for AI Agents\n")

    # Create an AI-friendly table of contents
    markdown.append("## Table of Contents\n")
    markdown.append("1. [Metadata](#metadata)\n")
    markdown.append("2. [Codebase Overview](#codebase-overview)\n")
    markdown.append("3. [Key Components and Architecture](#key-components-and-architecture)\n")
    markdown.append("4. [File Structure Guide](#file-structure-guide)\n")
    markdown.append("5. [Where to Look](#where-to-look)\n")
    markdown.append("6. [Component Relationships](#component-relationships)\n")
    markdown.append("7. [Topics and Subtopics](#topics-and-subtopics)\n")  # Added specific section for topics/subtopics
    markdown.append("8. [Key Projects in the Codebase](#key-projects-in-the-codebase)\n")
    markdown.append("9. [Documentation Locations](#documentation-locations)\n")
    markdown.append("10. [AI Agent Usage Guide](#ai-agent-usage-guide)\n")
    if "unanswered_questions" in state and state["unanswered_questions"]:
        markdown.append("11. [Open Questions](#open-questions)\n")
    markdown.append("\n")

    # Add metadata
    if metadata:
        markdown.append("## Metadata\n")
        repo_info = metadata.get("repository", {})
        # Make sure repo_info is a dictionary before accessing it with get()
        if isinstance(repo_info, dict):
            markdown.append(f"**Repository:** {repo_info.get('name', 'Unknown')}\n")
            markdown.append(f"**Language:** {repo_info.get('language', 'Unknown')}\n")
            markdown.append(f"**Total Files:** {repo_info.get('file_count', 0)}\n")
        else:
            # Handle case where repo_info is not a dictionary
            markdown.append(f"**Repository:** Unknown\n")
            markdown.append(f"**Language:** Unknown\n")
            markdown.append(f"**Total Files:** Unknown\n")
            
        if "generated_at" in metadata:
            markdown.append(f"**Generated At:** {metadata['generated_at']}\n")
        if "analyzed_modules_count" in metadata:
            markdown.append(f"**Analyzed Modules:** {metadata['analyzed_modules_count']}\n")
        markdown.append("\n")

    # Add sections from the final summary
    sections = final_summary_text.split('##')
    
    # Process each section and add to markdown
    for section in sections[1:] if len(sections) > 1 else [final_summary_text]:
        section_text = section.strip()
        if section_text:
            # Add the section header back
            markdown.append(f"## {section_text}\n\n")
    
    # Add Topics and Subtopics section if not already present
    if not any("Topics and Subtopics" in section for section in sections):
        identified_topics = state.get("identified_topics", [])
        if identified_topics:
            markdown.append("## Topics and Subtopics\n\n")
            markdown.append("The codebase is organized around the following main topics and their subtopics:\n\n")
            
            for i, topic in enumerate(identified_topics, 1):
                topic_name = topic.get("topic", "Unknown Topic")
                topic_summary = topic.get("summary", "")
                topic_files = topic.get("files", [])
                
                markdown.append(f"### {i}. {topic_name}\n\n")
                markdown.append(f"{topic_summary}\n\n")
                
                if topic_files:
                    markdown.append("**Files:**\n\n")
                    for file in topic_files[:10]:
                        markdown.append(f"- `{file}`\n")
                    if len(topic_files) > 10:
                        markdown.append(f"- ... and {len(topic_files) - 10} more files\n")
                    markdown.append("\n")
                
                # Add subtopics for this topic
                subtopics = topic.get("sub_topics", [])
                if subtopics:
                    markdown.append("**Subtopics:**\n\n")
                    for j, subtopic in enumerate(subtopics, 1):
                        subtopic_name = subtopic.get("sub_topic", "Unknown Subtopic")
                        subtopic_summary = subtopic.get("summary", "")
                        subtopic_files = subtopic.get("files", [])
                        
                        markdown.append(f"#### {i}.{j} {subtopic_name}\n\n")
                        markdown.append(f"{subtopic_summary}\n\n")
                        
                        if subtopic_files:
                            markdown.append("**Files:**\n\n")
                            for file in subtopic_files[:5]:
                                markdown.append(f"- `{file}`\n")
                            if len(subtopic_files) > 5:
                                markdown.append(f"- ... and {len(subtopic_files) - 5} more files\n")
                            markdown.append("\n")
            
            markdown.append("\n")
    
    # Add the component relationships if it's not already included
    if not any("Component Relationships" in section for section in sections):
        markdown.append("## Component Relationships\n")
        if component_relationships_text:
            # Extract just the content, not the header
            content_start = component_relationships_text.find("The following")
            if content_start > 0:
                markdown.append(component_relationships_text[content_start:] + "\n\n")
            else:
                markdown.append(component_relationships_text + "\n\n")
        else:
            markdown.append("No component relationships information available.\n\n")

    # Generate a file structure visualization if it doesn't exist in the sections
    if not any("File Structure Guide" in section for section in sections):
        # Create a simple file structure visualization based on identified topics and their files
        topics = codebase_doc.get("topics", [])
        if topics:
            markdown.append("## File Structure Guide\n\n")
            markdown.append("This is a high-level overview of the codebase file structure based on the identified topics and their associated files:\n\n")
            markdown.append("```\n")
            
            # Get repository name from metadata safely
            repo_info = metadata.get("repository", {})
            repo_name = "codebase"
            if isinstance(repo_info, dict):
                repo_name = repo_info.get("name", "codebase")
            
            markdown.append(f"{repo_name}/\n")
            
            # Group files by directory
            dir_structure = {}
            for topic in topics:
                for file_path in topic.get("files", []):
                    parts = file_path.split('/')
                    current_dict = dir_structure
                    for i, part in enumerate(parts[:-1]):
                        if part not in current_dict:
                            current_dict[part] = {}
                        current_dict = current_dict[part]
                    
                    if parts[-1]:
                        if '_files' not in current_dict:
                            current_dict['_files'] = []
                        current_dict['_files'].append(parts[-1])
            
            # Function to print directory structure
            def print_dir(d, indent=1):
                result = []
                # First print directories
                for k, v in sorted(d.items()):
                    if k != '_files':
                        result.append("│   " * (indent-1) + "├── " + k + "/")
                        result.extend(print_dir(v, indent+1))
                
                # Then print files
                if '_files' in d:
                    for f in sorted(d['_files']):
                        result.append("│   " * (indent-1) + "├── " + f)
                
                return result
            
            # Print structure
            markdown.extend(print_dir(dir_structure))
            markdown.append("```\n\n")
            markdown.append("Note: This is a simplified view focusing on the most important files and directories.\n\n")

    # Add information about documentation locations if not already included
    if not any("Documentation Locations" in section for section in sections):
        markdown.append("## Documentation Locations\n\n")
        markdown.append("This high-level documentation provides an overview of the entire codebase. For more detailed information, refer to:\n\n")
        
        # Get repo information safely from environment or metadata - use completely unique variable names
        docs_s3_bucket = s3_bucket_name or "your-bucket"
        docs_repo_name = os.environ.get("REPO_NAME", "") or metadata.get("repo_name", "your-repo")
        docs_repo_owner = os.environ.get("REPO_OWNER", "") or metadata.get("repo_owner", "your-owner")
        
        # Ensure all values are strings to prevent "string indices must be integers" error
        if not isinstance(docs_s3_bucket, str):
            logger.warning(f"S3 bucket name is not a string but {type(docs_s3_bucket).__name__}, converting to string")
            docs_s3_bucket = str(docs_s3_bucket)
        if not isinstance(docs_repo_name, str):
            logger.warning(f"Repository name is not a string but {type(docs_repo_name).__name__}, converting to string")
            docs_repo_name = str(docs_repo_name)
        if not isinstance(docs_repo_owner, str):
            logger.warning(f"Repository owner is not a string but {type(docs_repo_owner).__name__}, converting to string")
            docs_repo_owner = str(docs_repo_owner)
        
        try:
            markdown.append(f"1. **File-level Documentation**\n")
            markdown.append(f"   - Location: s3://{docs_s3_bucket}/{docs_repo_owner}/{docs_repo_name}/module/\n")
            markdown.append(f"   - Purpose: Detailed documentation of individual files, their purpose, and how they integrate with the rest of the codebase\n")
            markdown.append(f"   - Usage: Reference when you need to understand a specific file's implementation details, dependencies, and API\n\n")
            markdown.append(f"2. **Topic-wise Documentation**\n")
            markdown.append(f"   - Location: s3://{docs_s3_bucket}/{docs_repo_owner}/{docs_repo_name}/topicwise/\n")
            markdown.append(f"   - Purpose: Functional documentation organized by logical topics/features rather than file structure\n")
            markdown.append(f"   - Usage: Reference when you need to understand a specific feature or component that spans multiple files\n\n")
            markdown.append(f"3. **Knowledge Graph**\n")
            markdown.append(f"   - Contains detailed code relationships and can be queried for specific information about dependencies, function calls, etc.\n")
            markdown.append(f"   - Especially useful for understanding cross-file relationships\n\n")
        except Exception as e:
            logger.error(f"Error adding documentation locations: {e}")
            # Add fallback documentation locations if there was an error
            markdown.append("Documentation locations could not be generated due to an error. Please check environment variables.\n\n")

    # Add AI Agent Usage Guide if not already included
    if not any("AI Agent Usage Guide" in section for section in sections):
        markdown.append("## AI Agent Usage Guide\n\n")
        markdown.append("As an AI coding agent, follow these guidelines when working with this codebase:\n\n")
        markdown.append("1. **Start with this high-level documentation** to understand the overall architecture\n")
        markdown.append("2. **For specific file details**, refer to the file-level documentation\n")
        markdown.append("3. **For feature or component understanding**, use the topic-wise documentation\n")
        markdown.append("4. **Follow the established patterns and conventions** described in this documentation\n")
        markdown.append("5. **Check the 'Where to Look' section** when tasked with specific types of changes\n")
        markdown.append("6. **Refer to the Key Projects section** to understand the purpose and responsibilities of each component\n")
        markdown.append("7. **Review the Topics and Subtopics section** to understand the hierarchical organization of the codebase\n")
        markdown.append("8. **Consider component relationships** to understand potential impacts of changes\n\n")

    # Add open questions section if available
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
    try:
        # Use unique variable names for the upload section to avoid confusion
        upload_bucket = os.environ.get("S3_BUCKET_NAME", "")
        upload_repo_name = os.environ.get("REPO_NAME", "")
        upload_repo_owner = os.environ.get("REPO_OWNER", "")
        cognito_user_id = os.getenv("COGNITO_USER_ID", "")

        # Ensure we have all required values and they are strings
        if not upload_bucket or not upload_repo_name or not upload_repo_owner:
            logger.warning("Missing required S3 upload information, skipping upload")
        elif not isinstance(upload_bucket, str) or not isinstance(upload_repo_name, str) or not isinstance(upload_repo_owner, str):
            logger.warning("S3 upload parameters must be strings, attempting to convert")
            upload_bucket = str(upload_bucket) 
            upload_repo_name = str(upload_repo_name)
            upload_repo_owner = str(upload_repo_owner)
            
            # Try the upload with converted strings
            s3_client = boto3.client("s3")
            # Change path from repo_name/repo_owner to repo_owner/repo_name
            md_key = f"{cognito_user_id}/{upload_repo_owner}/{upload_repo_name}/overall/enhanced_documentation.md"
            s3_client.put_object(
                Bucket=upload_bucket,
                Key=md_key,
                Body=state["enhanced_markdown"].encode("utf-8"),
                ContentType="text/markdown"
            )
            logger.info(f"Uploaded enhanced Markdown to s3://{upload_bucket}/{md_key}")
        else:
            # All parameters are valid
            s3_client = boto3.client("s3")
            # Change path from repo_name/repo_owner to repo_owner/repo_name
            md_key = f"{cognito_user_id}/{upload_repo_owner}/{upload_repo_name}/overall/enhanced_documentation.md"
            s3_client.put_object(
                Bucket=upload_bucket,
                Key=md_key,
                Body=state["enhanced_markdown"].encode("utf-8"),
                ContentType="text/markdown"
            )
            logger.info(f"Uploaded enhanced Markdown to s3://{upload_bucket}/{md_key}")
    except Exception as e:
        logger.error(f"Error uploading enhanced Markdown: {e}")

    return state


def store_summary(state: DocumentationState) -> DocumentationState:
    driver = state["driver"]
    final_summary_text = state.get("final_summary", "")
    enhanced_markdown = state.get("enhanced_markdown", "")
    component_relationships_text = state.get("component_relationships_text", "")

    structured_summary = parse_final_summary(final_summary_text)

    summary_query = """
    MERGE (ts:TOPICS_SUMMARY {id: 1})
    SET ts.summary = $final_summary,
        ts.markdown_summary = $markdown_summary,
        ts.enhanced_markdown = $enhanced_markdown,
        ts.component_relationships = $component_relationships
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

    try:
        with driver.session() as session:
            if not enhanced_markdown:
                # Ensure repo_info is a dictionary
                repo_info = state.get("repo_info", {})
                if not isinstance(repo_info, dict):
                    repo_info = {}
                    
                metadata = {
                    "repository": repo_info,
                    "generated_at": state.get("timestamp", ""),
                    "analyzed_modules_count": len(state.get("modules", [])),
                    "batch_count": len(state.get("batches", []))
                }
                markdown_summary = convert_summary_to_markdown(
                    final_summary_text,
                    metadata,
                    []  # Empty list for unanswered questions
                )
            else:
                markdown_summary = enhanced_markdown

            session.run(
                summary_query,
                final_summary=final_summary_text,
                markdown_summary=markdown_summary,
                enhanced_markdown=enhanced_markdown,
                component_relationships=component_relationships_text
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
                # Implementation for processing connections from structured_summary
                # This is simplified as it doesn't rely on topic_connections
                pass

        logger.info("Stored final summary, markdown, and component relationships in the KG.")
    except Exception as e:
        logger.error(f"Error storing summary in KG: {e}")
    return state


def upload_summary_to_s3(state: DocumentationState) -> DocumentationState:
    s3_bucket_name = os.environ.get("S3_BUCKET_NAME", "")
    repo_name = os.getenv("REPO_NAME", "")
    repo_owner = os.getenv("REPO_OWNER", "")
    cognito_user_id = os.getenv("COGNITO_USER_ID", "")
    
    if not s3_bucket_name:
        logger.error("S3_BUCKET_NAME not set. Skipping S3 upload.")
        return state

    # Fail gracefully if repo info is missing
    if not repo_name or not repo_owner:
        logger.warning("REPO_NAME or REPO_OWNER not set, skipping S3 upload")
        return state

    s3_client = boto3.client("s3")
    final_summary_text = state.get("final_summary", "")
    structured_summary = parse_final_summary(final_summary_text)
    component_relationships_text = state.get("component_relationships_text", "")

    # Ensure repo_info is a dictionary 
    repo_info = state.get("repo_info", {})
    if not isinstance(repo_info, dict):
        repo_info = {}
        
    metadata = {
        "repository": repo_info,
        "generated_at": state.get("timestamp", ""),
        "analyzed_modules_count": len(state.get("modules", [])),
        "batch_count": len(state.get("batches", []))
    }
    
    # Note: We no longer save the structured_summary to S3 here
    # It will be generated and saved after the interview in save_overall_documentation
    logger.info("Skipping upload of nested_topics_summary.json - will be generated after interview")
    
    # We'll still create markdown for the documentation
    md_content = convert_summary_to_markdown(
        final_summary_text,
        metadata,
        state.get("unanswered_questions", [])
    )
    
    # Change path to include cognito_user_id
    md_key = f"{cognito_user_id}/{repo_owner}/{repo_name}/overall/codebase_documentation.md"
    try:
        s3_client.put_object(
            Bucket=s3_bucket_name,
            Key=md_key,
            Body=md_content.encode("utf-8"),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded Markdown summary to s3://{s3_bucket_name}/{md_key}")
    except Exception as e:
        logger.error(f"Error uploading Markdown summary: {e}")
        
    # Upload component relationships text as a separate file
    if component_relationships_text:
        # Change path to include cognito_user_id
        rel_key = f"{cognito_user_id}/{repo_owner}/{repo_name}/overall/component_relationships.txt"
        try:
            s3_client.put_object(
                Bucket=s3_bucket_name,
                Key=rel_key,
                Body=component_relationships_text.encode("utf-8"),
                ContentType="text/plain"
            )
            logger.info(f"Uploaded component relationships to s3://{s3_bucket_name}/{rel_key}")
        except Exception as e:
            logger.error(f"Error uploading component relationships: {e}")

    return state
