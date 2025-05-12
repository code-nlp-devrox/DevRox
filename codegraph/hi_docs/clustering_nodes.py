import os
import logging
import json
from typing import Dict, Any, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from codegraph.codegraph.topological_order import CodeEmbeddingClusterer, FileRelevanceScorer
from codegraph.chatbot.src.bot.reflection_bot import get_bot
from codegraph.codegraph.config import get_provider_llm

from .types import DocumentationState
from .retrieval_helpers import get_filewise_documentation

logger = logging.getLogger(__name__)

def generate_topological_clusters(state: DocumentationState) -> DocumentationState:
    """
    Generate code clusters using topological ordering and smart selection of key files.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with clusters and key files
    """
    logger.info("Generating topological clusters and selecting key files")
    
    try:
        driver = state.get("driver")
        if not driver:
            logger.error("No Neo4j driver found in state")
            state["clusters"] = []
            state["total_clusters"] = 0
            state["total_subclusters"] = 0
            return state
        
        # Initialize clusterer
        try:
            clusterer = CodeEmbeddingClusterer(
                driver,
                eps=0.5,
                min_samples=3,
                reduced_dimensions=50,
                auto_tune_parameters=True
            )
            logger.info("Initialized CodeEmbeddingClusterer successfully")
        except Exception as e:
            logger.error(f"Error initializing CodeEmbeddingClusterer: {e}", exc_info=True)
            state["clusters"] = []
            state["total_clusters"] = 0
            state["total_subclusters"] = 0
            return state
        
        # Get language type for language-aware clustering
        language_type = state.get("language_info", {}).get("language_category", "python")
        logger.info(f"Using language type: {language_type} for clustering")
        
        # Generate hierarchical clusters
        logger.info("Generating hierarchical clusters")
        clusters = clusterer.smart_hierarchical_clustering()
        
        # Debug log to verify clusters were created
        logger.info(f"Generated {len(clusters)} clusters from smart_hierarchical_clustering")
        
        if not clusters:
            logger.warning("No clusters generated. Falling back to relevance-based selection")
            file_scorer = FileRelevanceScorer(driver)
            relevance_scores = file_scorer.compute_file_scores()
            
            # Get top files by relevance
            sorted_files = sorted(relevance_scores.items(), key=lambda x: x[1], reverse=True)
            top_files = sorted_files[:40]  # Use top 40 files as fallback
            
            # Create a single cluster with these files
            clusters = {"0": [file_path for file_path, _ in top_files]}
            logger.info(f"Created fallback cluster with {len(clusters['0'])} files")
        
        # Select key files using smart selection
        logger.info("Selecting key files from clusters")
        key_files_by_cluster = clusterer.get_key_files_per_cluster(
            n_base=3,              # At least 3 files per cluster 
            scaling_factor=0.2,    # Scale based on relevance weight
            relevance_threshold=0.8 # Select all files from clusters with score >= 80% of top score
        )
        
        # Debug log to verify key files were selected
        logger.info(f"Selected key files for {len(key_files_by_cluster)} clusters")
        
        # Organize clusters and subclusters
        top_clusters = {}
        subclusters = {}
        
        for cluster_id in clusters:
            if "." in cluster_id:  # This is a subcluster (e.g., "0.1")
                parent_id = cluster_id.split(".", 1)[0]
                if parent_id not in subclusters:
                    subclusters[parent_id] = []
                subclusters[parent_id].append(cluster_id)
            else:  # This is a top-level cluster
                top_clusters[cluster_id] = clusters[cluster_id]
        
        # Create a structured representation of the clusters
        structured_clusters = []
        
        for cluster_id in sorted(top_clusters.keys(), key=lambda x: float(x) if x.replace('.', '', 1).isdigit() else float('inf')):
            cluster_files = clusters[cluster_id]
            
            # Get key files for this cluster
            key_files = key_files_by_cluster.get(cluster_id, [])
            key_file_paths = [file_path for file_path, _ in key_files]
            
            # Create cluster entry
            cluster_entry = {
                "cluster_id": cluster_id,
                "files": cluster_files,
                "key_files": key_file_paths,
                "subclusters": []
            }
            
            # Add subclusters if any
            if cluster_id in subclusters:
                for subcluster_id in sorted(subclusters[cluster_id], key=lambda x: float(x.split(".", 1)[1]) if x.split(".", 1)[1].replace('.', '', 1).isdigit() else float('inf')):
                    subcluster_files = clusters[subcluster_id]
                    
                    # Get key files for this subcluster
                    subcluster_key_files = key_files_by_cluster.get(subcluster_id, [])
                    subcluster_key_file_paths = [file_path for file_path, _ in subcluster_key_files]
                    
                    # Create subcluster entry
                    subcluster_entry = {
                        "cluster_id": subcluster_id,
                        "files": subcluster_files,
                        "key_files": subcluster_key_file_paths
                    }
                    
                    cluster_entry["subclusters"].append(subcluster_entry)
            
            structured_clusters.append(cluster_entry)
        
        # Update state with clusters
        state["clusters"] = structured_clusters
        state["total_clusters"] = len(top_clusters)
        state["total_subclusters"] = sum(len(subclusters.get(cid, [])) for cid in top_clusters)
        
        logger.info(f"Generated {state['total_clusters']} clusters and {state['total_subclusters']} subclusters")
        logger.info(f"State now contains 'clusters' key with {len(state['clusters'])} entries")
        
        return state
    except Exception as e:
        logger.error(f"Error generating topological clusters: {e}", exc_info=True)
        state["clusters"] = []
        state["total_clusters"] = 0
        state["total_subclusters"] = 0
        return state

def summarize_code_clusters(state: DocumentationState) -> DocumentationState:
    """
    Summarize code clusters and subclusters using reflection bot.
    For files with filewise documentation, combine reflection bot summary with docs from Neo4j.
    Processes subclusters concurrently with max_workers=3 for better performance.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with cluster summaries
    """
    logger.info("Summarizing code clusters and subclusters")
    logger.info(f"State keys: {list(state.keys())}")
    
    try:
        driver = state.get("driver")
        if not driver:
            logger.error("No Neo4j driver found in state")
            # Don't overwrite existing identified_topics if they exist
            if "identified_topics" not in state:
                state["identified_topics"] = []
            return state
            
        # Ensure clusters exist in state - preserve existing identified_topics on errors
        clusters = state.get("clusters", [])
        if not clusters:
            logger.warning("No clusters found in state, cannot summarize code clusters")
            logger.warning(f"State contains these keys: {list(state.keys())}")
            # Don't overwrite existing identified_topics if they exist
            if not state.get("identified_topics"):
                logger.info("Creating a default topic from repository info as fallback")
                try:
                    # Create a single default topic from repository information
                    repo_info = state.get("repo_info", {})
                    repo_name = repo_info.get("name", "Unknown Repository")
                    repo_description = state.get("repo_description", "")
                    
                    default_topic = {
                        "topic": f"Overview of {repo_name}",
                        "summary": f"This is a default summary created because no clusters were found.\n\n{repo_description}",
                        "files": [],
                        "sub_topics": []
                    }
                    state["identified_topics"] = [default_topic]
                    logger.info("Created default topic as fallback")
                except Exception as fallback_error:
                    logger.error(f"Error creating default topic: {fallback_error}")
                    state["identified_topics"] = []
            return state
        
        logger.info(f"Found {len(clusters)} clusters in state")
        
        # Get the reflection bot
        try:
            reflection_bot = get_bot()
        except Exception as bot_error:
            logger.error(f"Error initializing reflection bot: {bot_error}")
            # Preserve existing data and return state
            if not state.get("identified_topics"):
                state["identified_topics"] = []
            return state
        
        # Helper function to process a single subcluster
        def process_subcluster(subcluster, cluster_idx, subcluster_idx=None):
            try:
                # Validate subcluster data
                if not isinstance(subcluster, dict):
                    logger.error(f"Invalid subcluster format: expected dict but got {type(subcluster)}")
                    return None
                    
                subcluster_id = subcluster.get("cluster_id", f"unknown-{cluster_idx}")
                subcluster_files = subcluster.get("files", [])
                subcluster_key_files = subcluster.get("key_files", [])
                
                if not subcluster_key_files:
                    logger.warning(f"Subcluster {subcluster_id} has no key files, using regular files")
                    # Fallback to using regular files if key files are missing
                    subcluster_key_files = subcluster_files[:min(5, len(subcluster_files))]
                    if not subcluster_key_files:
                        logger.warning(f"Subcluster {subcluster_id} has no files at all, skipping")
                        return None
                
                log_prefix = "  " if subcluster_idx is not None else ""
                log_identifier = f"subcluster {subcluster_id}" if subcluster_idx is not None else f"cluster {subcluster_id}"
                logger.info(f"{log_prefix}Processing {log_identifier} with {len(subcluster_key_files)} key files")
                
                # Check if any key files have filewise documentation
                filewise_docs = get_filewise_documentation(driver, subcluster_key_files)
                
                # Create a prompt for the reflection bot
                query = f"Summarize the purpose and functionality of these files as a cohesive component: {', '.join(subcluster_key_files)}"
                
                # Get summary from reflection bot
                reflection_summary = reflection_bot.analyze(query)
                
                # If we have filewise documentation, combine it with the reflection summary
                if filewise_docs:
                    logger.info(f"{log_prefix}Found filewise documentation for {len(filewise_docs)} files in {log_identifier}")
                    
                    # Create a combined content of reflection summary and filewise docs
                    combined_content = f"Reflection Bot Summary:\n{reflection_summary}\n\nFile-level Documentation:\n"
                    
                    for file_path, doc in filewise_docs.items():
                        combined_content += f"\n--- {file_path} ---\n{doc}\n"
                    
                    # Use LLM to create a synthesized summary
                    prompt = f"""
                    You are analyzing a group of related code files. Below you have:
                    1. A high-level summary of the files as a component
                    2. Detailed documentation for some of the individual files
                    
                    Create a comprehensive summary of this code component that:
                    - Explains the overall purpose and functionality
                    - Describes how the files work together
                    - Incorporates the detailed file-level information
                    - Mentions specific implementation details from the file documentation
                    
                    {combined_content}
                    """
                    
                    # Get final summary using LLM
                    llm = state.get("llm")
                    if llm:
                        response = llm.invoke(prompt)
                        final_summary = response.content
                    else:
                        logger.warning(f"No LLM found in state, using reflection summary only")
                        final_summary = reflection_summary
                else:
                    # If no filewise docs, just use the reflection summary
                    final_summary = reflection_summary
                
                # Create topic structure based on whether this is a cluster or subcluster
                if subcluster_idx is not None:
                    # This is a subcluster
                    subtopic_name = f"Subcomponent {cluster_idx+1}.{subcluster_idx+1}"
                    return {
                        "sub_topic": subtopic_name,
                        "summary": final_summary,
                        "files": subcluster_files
                    }
                else:
                    # This is a standalone cluster
                    topic_name = f"Component {cluster_idx+1}"
                    return {
                        "topic": topic_name,
                        "summary": final_summary,
                        "files": subcluster_files,
                        "sub_topics": []  # No subclusters
                    }
            except Exception as e:
                logger.error(f"Error processing {'subcluster' if subcluster_idx is not None else 'cluster'} {subcluster.get('cluster_id', 'unknown')}: {e}")
                # Return minimal valid structure instead of None to avoid breaking the process
                if subcluster_idx is not None:
                    return {
                        "sub_topic": f"Subcomponent {cluster_idx+1}.{subcluster_idx+1}",
                        "summary": "Error processing this subcomponent.",
                        "files": subcluster.get("files", [])
                    }
                else:
                    return {
                        "topic": f"Component {cluster_idx+1}",
                        "summary": "Error processing this component.",
                        "files": subcluster.get("files", []),
                        "sub_topics": []
                    }
        
        # Helper function to process a cluster with subclusters
        def process_parent_cluster(cluster, cluster_idx, subtopics):
            try:
                # Validate cluster data
                if not isinstance(cluster, dict):
                    logger.error(f"Invalid cluster format: expected dict but got {type(cluster)}")
                    return {
                        "topic": f"Component {cluster_idx+1}",
                        "summary": "Error processing this component due to invalid format.",
                        "files": [],
                        "sub_topics": subtopics or []
                    }
                    
                # Now create a summary for the entire cluster
                if not subtopics:
                    logger.warning(f"No subtopics available for cluster index {cluster_idx}")
                    return {
                        "topic": f"Component {cluster_idx+1}",
                        "summary": "This component has no valid subcomponents to summarize.",
                        "files": cluster.get("files", []),
                        "sub_topics": []
                    }
                    
                # Create a prompt for the full cluster based on subcluster summaries
                subtopic_summaries = "\n\n".join([
                    f"Subcomponent {cluster_idx+1}.{j+1}:\n{subtopic.get('summary', 'No summary available')}" 
                    for j, subtopic in enumerate(subtopics)
                ])
                
                prompt = f"""
                You are analyzing a component of a codebase with multiple subcomponents.
                Create a concise summary of the overall component based on these subcomponent descriptions:
                
                {subtopic_summaries}
                
                Your summary should:
                - Identify the overall purpose and functionality of this component
                - Explain how the subcomponents relate to each other
                - Highlight the most important aspects of this code component
                """
                
                # Get cluster summary using LLM
                llm = state.get("llm")
                if llm:
                    response = llm.invoke(prompt)
                    summary = response.content
                else:
                    logger.warning(f"No LLM found in state, creating basic summary")
                    summary = f"Component with {len(subtopics)} subcomponents. See subcomponent details for functionality."
                
                return {
                    "topic": f"Component {cluster_idx+1}",
                    "summary": summary,
                    "files": cluster.get("files", []),
                    "sub_topics": subtopics
                }
            except Exception as e:
                logger.error(f"Error processing parent cluster {cluster.get('cluster_id', 'unknown')}: {e}")
                # Return minimal valid structure with existing subtopics
                return {
                    "topic": f"Component {cluster_idx+1}",
                    "summary": "Error generating summary for this component.",
                    "files": cluster.get("files", []),
                    "sub_topics": subtopics or []
                }
        
        # Create structured topics
        structured_topics = []
        
        # Process all clusters
        for i, cluster in enumerate(clusters):
            cluster_id = cluster.get("cluster_id", str(i))
            cluster_files = cluster.get("files", [])
            
            logger.info(f"Processing cluster {cluster_id}")
            
            # Check if cluster has subclusters
            if cluster.get("subclusters"):
                # Create a thread pool to process subclusters concurrently
                subtopics = []
                futures = []
                
                with ThreadPoolExecutor(max_workers=3) as executor:
                    # Submit subcluster processing tasks
                    for j, subcluster in enumerate(cluster["subclusters"]):
                        future = executor.submit(process_subcluster, subcluster, i, j)
                        futures.append((future, j))
                    
                    # Collect results as they complete
                    for future, j in futures:
                        try:
                            subtopic = future.result()
                            if subtopic:
                                subtopics.append(subtopic)
                                logger.info(f"Completed processing subcluster {j+1} for cluster {cluster_id}")
                        except Exception as e:
                            logger.error(f"Error in subcluster processing future {j}: {e}")
                            # Add minimal valid structure to ensure we have something
                            subtopics.append({
                                "sub_topic": f"Subcomponent {i+1}.{j+1}",
                                "summary": "Error processing this subcomponent.",
                                "files": []
                            })
                
                # Sort subtopics by their index to maintain order
                subtopics.sort(key=lambda x: int(x["sub_topic"].split('.')[-1]))
                
                # Process the parent cluster with all subtopics
                if subtopics:
                    cluster_topic = process_parent_cluster(cluster, i, subtopics)
                    if cluster_topic:
                        structured_topics.append(cluster_topic)
                        logger.info(f"Added cluster {cluster_id} with {len(subtopics)} subclusters")
            else:
                # No subclusters - just process the cluster itself as a standalone
                cluster_topic = process_subcluster(cluster, i)
                if cluster_topic:
                    structured_topics.append(cluster_topic)
                    logger.info(f"Added standalone cluster {cluster_id}")
        
        # Update state with identified topics
        # Preserve any existing topics if they exist (prepend new ones)
        existing_topics = state.get("identified_topics", [])
        combined_topics = structured_topics + existing_topics
        
        # Deduplicate by topic name if needed
        seen_topics = set()
        deduplicated_topics = []
        
        for topic in combined_topics:
            topic_name = topic.get("topic", "")
            if topic_name not in seen_topics:
                deduplicated_topics.append(topic)
                seen_topics.add(topic_name)
        
        state["identified_topics"] = deduplicated_topics
        logger.info(f"Created {len(structured_topics)} structured topics, final count: {len(deduplicated_topics)}")
        
        return state
    except Exception as e:
        logger.error(f"Error summarizing code clusters: {e}", exc_info=True)
        # Don't overwrite existing identified_topics if they exist
        if "identified_topics" not in state:
            state["identified_topics"] = []
        return state 