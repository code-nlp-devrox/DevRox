import os
import logging
import json
from typing import Dict, Any, List, Optional, Callable
from neo4j import GraphDatabase
from langchain_core.language_models import BaseLLM

from .types import DocumentationState
from .retrieval_helpers import get_repository_info

logger = logging.getLogger(__name__)

# Driver management functions
def with_neo4j_driver(state: DocumentationState, func: Callable, *args, **kwargs) -> DocumentationState:
    """
    Wrapper function to safely add Neo4j driver to state before function execution
    and remove it after execution to prevent serialization issues.
    
    Args:
        state: The current documentation state
        func: The function to execute with the driver
        *args, **kwargs: Additional arguments to pass to the function
        
    Returns:
        Updated state with driver removed
    """
    # Store Neo4j connection info
    neo4j_uri = state.get("neo4j_uri")
    neo4j_user = state.get("neo4j_username")
    neo4j_password = state.get("neo4j_password")
    
    # Create a driver for this function call
    driver = None
    try:
        logger.info("Creating Neo4j driver for function execution")
        driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_user, neo4j_password)
        )
    except Exception as e:
        logger.error(f"Failed to create Neo4j driver: {e}")
        raise ValueError(f"Could not create Neo4j driver: {e}")
    
    if not driver:
        raise ValueError("Neo4j driver could not be created")
        
    try:
        # Create a new state dictionary without modifying the original
        updated_state = dict(state)
        updated_state["driver"] = driver
        
        # Execute the function with the driver
        result_state = func(updated_state, *args, **kwargs)
        
        # Process the result state
        if isinstance(result_state, dict):
            # Create a new dict to avoid modifying the original
            final_state = dict(result_state)
            
            # Make sure the driver is removed
            if "driver" in final_state:
                del final_state["driver"]
                
            return final_state
        else:
            logger.warning(f"Function {func.__name__} returned non-dict state: {type(result_state)}")
            return result_state
    except Exception as e:
        logger.error(f"Error executing {func.__name__} with Neo4j driver: {e}")
        # Create a copy of state without the driver
        error_state = dict(state)
        error_state["error"] = f"Error in {func.__name__}: {str(e)}"
        return error_state
    finally:
        # Always close the driver when done
        if driver:
            try:
                driver.close()
                logger.info("Closed Neo4j driver after function execution")
            except Exception as e:
                logger.error(f"Error closing Neo4j driver: {e}")

def load_repository_info(state: DocumentationState) -> DocumentationState:
    """
    Load repository information from Neo4j.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with repository information
    """
    def _load_repository_info(state_with_driver: DocumentationState) -> DocumentationState:
        logger.info("Loading repository information")
        
        # Get driver from state
        driver = state_with_driver.get("driver")
        
        # Ensure driver is available
        if not driver:
            error_msg = "Neo4j driver not available in state"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        try:
            # Get repository info
            repo_info = get_repository_info(driver)
            
            if not repo_info:
                logger.warning("No repository information found in Neo4j")
                raise ValueError("Required repository information not found in Neo4j database")
            
            # Set language information
            language = repo_info.get("language", "")
            if not language:
                raise ValueError("Language information not found in Neo4j repository data")
                
            language_category = "javascript" if language.lower() in ["javascript", "typescript"] else "python"
            
            # Update state
            state_with_driver["repo_info"] = repo_info
            state_with_driver["language_info"] = {
                "language": language,
                "language_category": language_category
            }
            
            logger.info(f"Loaded repository info from Neo4j: {repo_info.get('name', 'unknown')} ({language})")
            
            return state_with_driver
        except Exception as e:
            error_msg = f"Error loading repository information from Neo4j: {e}"
            logger.error(error_msg)
            raise ValueError(error_msg)
    
    # Execute with Neo4j driver
    return with_neo4j_driver(state, _load_repository_info)

def load_modules(state: DocumentationState) -> DocumentationState:
    """
    Load modules from Neo4j.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with module information
    """
    def _load_modules(state_with_driver: DocumentationState) -> DocumentationState:
        logger.info("Loading modules from Neo4j")
        
        # Get driver from state
        driver = state_with_driver.get("driver")
        
        # Ensure driver is available
        if not driver:
            error_msg = "Neo4j driver not available in state"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        try:
            # Get modules
            with driver.session() as session:
                query = """
                MATCH (m:MODULE)
                RETURN id(m) AS id, m.file_path AS file_path
                """
                result = session.run(query)
                
                modules = []
                for record in result:
                    modules.append({
                        "id": record["id"],
                        "file_path": record["file_path"]
                    })
            
            # Verify modules were found
            if not modules:
                raise ValueError("No modules found in Neo4j database")
            
            # Update state
            state_with_driver["modules"] = modules
            
            logger.info(f"Loaded {len(modules)} modules from Neo4j")
            
            return state_with_driver
        except Exception as e:
            error_msg = f"Error loading modules from Neo4j: {e}"
            logger.error(error_msg)
            raise ValueError(error_msg)
    
    # Execute with Neo4j driver
    return with_neo4j_driver(state, _load_modules)

def generate_final_summary(state: DocumentationState) -> DocumentationState:
    """
    Generate a comprehensive final summary of the codebase from the identified topics.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with final summary
    """
    try:
        # Get the identified topics
        identified_topics = state.get("identified_topics", [])
        repo_info = state.get("repo_info", {})
        
        if not identified_topics:
            logger.warning("No identified topics found for final summary generation")
            state["final_summary"] = "No topics were identified for summarization."
            return state
        
        # Get the LLM
        llm = state.get("llm")
        
        # Get repository information
        repo_name = repo_info.get("name", "")
        repo_language = repo_info.get("language", "")
        repo_description = state.get("repo_description", os.getenv("REPO_DESCRIPTION", ""))
        
        # Build topic information for the prompt
        topics_context = ""
        for topic in identified_topics:
            topic_name = topic.get("topic", "")
            topic_summary = topic.get("summary", "")
            
            # For clusters with subclusters, we might have an empty summary due to our new approach
            if topic_summary:
                topics_context += f"\n## {topic_name}\n{topic_summary}\n"
            else:
                # Check if this topic has subclusters
                subtopics = topic.get("sub_topics", [])
                if subtopics:
                    topics_context += f"\n## {topic_name}\nThis component has {len(subtopics)} subcomponents described below.\n"
                else:
                    # Fallback for topics with no summary and no subtopics
                    topics_context += f"\n## {topic_name}\nA component of the system.\n"
            
            # Add subtopics if any - always include all subcluster information
            subtopics = topic.get("sub_topics", [])
            for subtopic in subtopics:
                subtopic_name = subtopic.get("sub_topic", "")
                subtopic_summary = subtopic.get("summary", "")
                
                # Only add if the subtopic has a summary
                if subtopic_summary:
                    topics_context += f"\n### {subtopic_name}\n{subtopic_summary}\n"
        
        # Log warning if topics_context is empty
        if not topics_context.strip():
            logger.warning("No content available for overall documentation")
            # Create a minimal fallback context
            topics_context = "No detailed component information available. Please refer to the codebase directly."
        
        # Create the prompt for final documentation
        prompt = f"""
        As a technical documentation expert, your task is to create comprehensive documentation for the {repo_name} codebase written in {repo_language}.
        
        Repository Description: {repo_description}
        
        Based on the following component summaries, create a well-structured technical documentation that:
        1. Provides a clear overview of the entire codebase and its purpose
        2. Identifies the major high-level components (NOT more than 8)
        3. Explains how each component serves specific user/customer needs
        4. Describes relationships and interactions between these components
        5. Would help a new developer understand the value and architecture of the system
        
        DEDICATED COMPONENT INTERACTIONS SECTION:
        Include a section titled "## Component Interactions and Integration Points" that provides:
        - A detailed explanation of how the major components work together
        - The data flow between different parts of the system
        - Dependencies and coupling patterns between modules
        - Common integration patterns used throughout the codebase
        
        Component Information:
        {topics_context}
        
        Please structure your documentation with:
        - A title
        - Introduction and overview
        - Architecture and design
        - Component descriptions (as functional areas with their subtopics)
        - Component Interactions and Integration Points section
        - Conclusion
        
        Use markdown formatting for better readability.
        """
        
        # Generate the final summary
        response = llm.invoke(prompt)
        final_summary = response.content
        
        # Update state
        state["final_summary"] = final_summary
        
        logger.info("Generated final summary")
        
        return state
    except Exception as e:
        logger.error(f"Error generating final summary: {e}")
        # Don't overwrite existing final_summary if it exists
        if "final_summary" not in state:
            state["final_summary"] = "Error generating summary."
        return state

def generate_component_relationships(state: DocumentationState) -> DocumentationState:
    """
    Generate relationships between components based on file dependencies.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with component relationships
    """
    def _generate_component_relationships(state_with_driver: DocumentationState) -> DocumentationState:
        logger.info("Generating component relationships")
        
        try:
            driver = state_with_driver["driver"]
            identified_topics = state_with_driver.get("identified_topics", [])
            
            if not identified_topics:
                logger.warning("No identified topics for relationship generation")
                state_with_driver["component_relationships"] = []
                state_with_driver["component_relationships_text"] = ""
                return state_with_driver
            
            # Build a map of files to topics
            file_to_topic = {}
            for topic in identified_topics:
                topic_name = topic.get("topic", "")
                files = topic.get("files", [])
                
                for file_path in files:
                    file_to_topic[file_path] = topic_name
                
                # Also include files from subtopics
                for subtopic in topic.get("sub_topics", []):
                    subfiles = subtopic.get("files", [])
                    for file_path in subfiles:
                        file_to_topic[file_path] = topic_name
            
            # Get file dependencies from Neo4j
            with driver.session() as session:
                query = """
                MATCH (source:MODULE)-[r:DEPENDS_ON]->(target:MODULE)
                RETURN source.file_path AS source_file, target.file_path AS target_file, 
                       count(r) AS weight
                """
                result = session.run(query)
                
                # Build component relationships
                component_relationships = []
                for record in result:
                    source_file = record["source_file"]
                    target_file = record["target_file"]
                    weight = record["weight"]
                    
                    # Map files to topics
                    source_topic = file_to_topic.get(source_file)
                    target_topic = file_to_topic.get(target_file)
                    
                    # Only include relationships between different topics
                    if source_topic and target_topic and source_topic != target_topic:
                        component_relationships.append({
                            "source": source_topic,
                            "target": target_topic,
                            "weight": weight
                        })
            
            # Aggregate relationships between the same topics
            aggregated_relationships = {}
            for rel in component_relationships:
                source = rel["source"]
                target = rel["target"]
                weight = rel["weight"]
                
                key = f"{source}:{target}"
                if key in aggregated_relationships:
                    aggregated_relationships[key]["weight"] += weight
                else:
                    aggregated_relationships[key] = {
                        "source": source,
                        "target": target,
                        "weight": weight
                    }
            
            # Convert to list and sort by weight
            final_relationships = list(aggregated_relationships.values())
            final_relationships.sort(key=lambda x: x["weight"], reverse=True)
            
            # Generate text description of component relationships
            relationships_text = ""
            if final_relationships:
                relationships_text = "## Component Relationships\n\n"
                relationships_text += "The following component relationships have been identified based on code dependencies:\n\n"
                
                for rel in final_relationships[:10]:  # Limit to top 10 relationships
                    source = rel["source"]
                    target = rel["target"]
                    weight = rel["weight"]
                    relationships_text += f"- **{source}** depends on **{target}** (weight: {weight})\n"
            
            # Update state
            state_with_driver["component_relationships"] = final_relationships
            state_with_driver["component_relationships_text"] = relationships_text
            
            logger.info(f"Generated {len(final_relationships)} component relationships")
            
            return state_with_driver
        except Exception as e:
            logger.error(f"Error generating component relationships: {e}")
            state_with_driver["component_relationships"] = []
            state_with_driver["component_relationships_text"] = ""
            return state_with_driver
    
    return with_neo4j_driver(state, _generate_component_relationships)

def enhance_markdown_with_relationships(state: DocumentationState) -> DocumentationState:
    """
    Enhance the markdown with component relationships.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with enhanced markdown
    """
    try:
        # Get the final summary and component relationships
        final_summary = state.get("final_summary", "")
        component_relationships_text = state.get("component_relationships_text", "")
        
        if not final_summary:
            logger.warning("No final summary to enhance")
            return state
        
        # Determine if we should add relationships
        if component_relationships_text:
            # Check if a Component Interactions section already exists
            interactions_section_present = "## Component Interactions" in final_summary
            
            if interactions_section_present:
                # Try to find where to insert the relationships
                if "## Conclusion" in final_summary:
                    # Insert before conclusion
                    enhanced_markdown = final_summary.replace("## Conclusion", f"{component_relationships_text}\n\n## Conclusion")
                else:
                    # Append to the end
                    enhanced_markdown = f"{final_summary}\n\n{component_relationships_text}"
            else:
                # Append to the end
                enhanced_markdown = f"{final_summary}\n\n{component_relationships_text}"
        else:
            # No relationships to add
            enhanced_markdown = final_summary
        
        # Update state
        state["enhanced_markdown"] = enhanced_markdown
        
        logger.info("Enhanced markdown with component relationships")
        
        return state
    except Exception as e:
        logger.error(f"Error enhancing markdown with relationships: {e}")
        # Use the final summary as a fallback
        state["enhanced_markdown"] = state.get("final_summary", "")
        return state

def store_summary(state: DocumentationState) -> DocumentationState:
    """
    Store the summary in Neo4j and locally as JSON.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state after storing the summary
    """
    try:
        # Create Neo4j driver
        neo4j_uri = state.get("neo4j_uri")
        neo4j_user = state.get("neo4j_username")
        neo4j_password = state.get("neo4j_password")
        
        driver = None
        try:
            driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        except Exception as e:
            logger.error(f"Error creating Neo4j driver: {e}")
        
        if driver:
            try:
                # Get values from state
                final_summary_text = state.get("final_summary", "")
                enhanced_markdown = state.get("enhanced_markdown", "")
                
                # Store in Neo4j
                with driver.session() as session:
                    query = """
                    MATCH (r:REPOSITORY)
                    SET r.high_level_documentation = $doc
                    RETURN r
                    """
                    session.run(query, {"doc": enhanced_markdown or final_summary_text})
                    logger.info("Stored summary in Neo4j")
            except Exception as e:
                logger.error(f"Error storing summary in Neo4j: {e}")
            finally:
                driver.close()

        # Store locally as JSON
        try:
            # Ensure output directory exists
            os.makedirs("outputs", exist_ok=True)
            
            # Get values from state
            markdown = state.get("enhanced_markdown", state.get("final_summary", ""))
            timestamp = state.get("timestamp", "")
            component_text = state.get("component_relationships_text", "")
            repo_info = state.get("repo_info", {})
            
            with open("outputs/high_level_summary.json", "w") as f:
                json.dump({
                    "markdown": markdown,
                    "timestamp": timestamp,
                    "component_relationships_text": component_text,
                    "repo_info": repo_info
                }, f, indent=2)
                logger.info("Stored summary locally as JSON")
        except Exception as e:
            logger.error(f"Error storing summary locally: {e}")
    
    except Exception as e:
        logger.error(f"Unexpected error in store_summary: {e}", exc_info=True)
        
    # Always return the state, even if there were errors
    return state

def upload_summary_to_s3(state: DocumentationState) -> DocumentationState:
    """
    Upload the summary to S3.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state after uploading the summary
    """
    try:
        import boto3
        
        # Get documentation markdown content
        markdown = state.get("enhanced_markdown", state.get("final_summary", ""))
        
        if not markdown:
            logger.warning("No markdown content to upload to S3")
            return state
        
        # Get repository information
        repo_owner = os.getenv("REPO_OWNER", "")
        repo_name = os.getenv("REPO_NAME", "")
        cognito_user_id = os.getenv("COGNITO_USER_ID", "")
        
        if not all([repo_owner, repo_name, cognito_user_id]):
            logger.warning("Missing repository information for S3 upload")
            return state
        
        # Create S3 client
        s3_client = boto3.client('s3')
        bucket = os.getenv("S3_BUCKET_NAME", "")
        
        if not bucket:
            logger.warning("S3_BUCKET_NAME not set, cannot upload documentation")
            return state
        
        # Create MDC content with additional documentation info
        mdc_content = f"""---
description: High-level documentation for the codebase
globs: 
alwaysApply: true
---

{markdown}
"""
        
        # Paths for MDC and MD files
        mdc_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/overall/overall_documentation.mdc"
        md_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/overall/overall_documentation.md"
        
        # Upload MDC file
        s3_client.put_object(
            Bucket=bucket,
            Key=mdc_path,
            Body=mdc_content.encode('utf-8'),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded overall documentation in MDC format to S3: {mdc_path}")
        
        # Upload MD file for humans
        s3_client.put_object(
            Bucket=bucket,
            Key=md_path,
            Body=markdown.encode('utf-8'),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded overall documentation in MD format to S3: {md_path}")
        
        # Save the component relationships separately if available
        component_interactions = state.get("component_relationships_text", "")
        if component_interactions and len(component_interactions) > 100:
            interactions_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/overall/component_interactions.mdc"
            
            # Add a custom header for component interactions
            interactions_content = f"""---
description: Component interactions and integration details
globs: 
alwaysApply: true
---

# Component Interactions and Integration Points

{component_interactions}
"""
            s3_client.put_object(
                Bucket=bucket,
                Key=interactions_path,
                Body=interactions_content.encode('utf-8'),
                ContentType="text/markdown"
            )
            logger.info(f"Uploaded component interactions to S3: {interactions_path}")
            
        # Create structured summary for JSON
        topics_structure = []
        for topic in state.get("identified_topics", []):
            topic_name = topic.get("topic", "")
            topic_summary = topic.get("summary", "")
            topic_files = topic.get("files", [])
            
            topic_entry = {
                "name": topic_name,
                "summary": topic_summary,
                "files": topic_files,
                "subtopics": []
            }
            
            # Add subtopics
            subtopics = topic.get("sub_topics", [])
            for subtopic in subtopics:
                subtopic_name = subtopic.get("sub_topic", "")
                subtopic_summary = subtopic.get("summary", "")
                subtopic_files = subtopic.get("files", [])
                
                subtopic_entry = {
                    "name": subtopic_name,
                    "summary": subtopic_summary,
                    "files": subtopic_files
                }
                
                topic_entry["subtopics"].append(subtopic_entry)
            
            topics_structure.append(topic_entry)
            
        # Create structured summary
        repo_description = state.get("repo_description", os.getenv("REPO_DESCRIPTION", ""))
        structured_summary = {
            "codebase_documentation": {
                "overall_summary": markdown,
                "topics": state.get("identified_topics", []),
                "component_interactions": component_interactions
            },
            "metadata": {
                "repository": {
                    "name": repo_name,
                    "owner": repo_owner,
                    "description": repo_description
                },
                "generated_at": state.get("timestamp", "")
            }
        }
        
        # Save structured summary to state
        state["structured_summary"] = structured_summary
        
        # Upload structured summary as JSON
        json_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/overall/nested_topics_summary.json"
        s3_client.put_object(
            Bucket=bucket,
            Key=json_path,
            Body=json.dumps(structured_summary, indent=2).encode("utf-8"),
            ContentType="application/json"
        )
        logger.info(f"Uploaded structured summary to S3: {json_path}")
        
        return state
    except Exception as e:
        logger.error(f"Error uploading summary to S3: {e}")
        return state 