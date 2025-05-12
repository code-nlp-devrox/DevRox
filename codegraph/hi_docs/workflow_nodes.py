import os
import logging
import json
from typing import Dict, Any, List, Optional, Callable
from neo4j import GraphDatabase
from langchain_core.language_models import BaseLLM

from .types import DocumentationState
from .retrieval_helpers import get_repository_info, get_module_info

logger = logging.getLogger(__name__)

# Helper function for state validation
def validate_state_transitions(state_before: DocumentationState, state_after: DocumentationState) -> DocumentationState:
    """
    Validates that critical state keys are preserved between state transitions.
    This ensures important data like clusters and counts don't get lost.
    
    Args:
        state_before: State before operation
        state_after: State after operation
        
    Returns:
        Corrected state with preserved key values
    """
    if not isinstance(state_before, dict) or not isinstance(state_after, dict):
        return state_after
        
    # Critical keys that must be preserved
    critical_keys = ["clusters", "total_clusters", "total_subclusters", "identified_topics"]
    
    for key in critical_keys:
        if key in state_before and key not in state_after:
            logger.warning(f"STATE TRANSITION ERROR: Key '{key}' was lost during state transition")
            # Copy the key to the current state to ensure continuity
            state_after[key] = state_before[key]
            logger.info(f"Auto-fixed by copying '{key}' from previous state")
        elif key in state_before and key in state_after:
            # For collection types, check if they're empty in current state but not in previous
            if isinstance(state_before[key], (list, dict)) and isinstance(state_after[key], (list, dict)):
                if state_before[key] and not state_after[key]:
                    logger.warning(f"STATE TRANSITION ERROR: Key '{key}' became empty during state transition")
                    # Copy the key to the current state to ensure continuity
                    state_after[key] = state_before[key]
                    logger.info(f"Auto-fixed by copying non-empty '{key}' from previous state")
            
            # Check for counts that may have been reset
            if key in ["total_clusters", "total_subclusters"] and state_before[key] > 0 and state_after[key] == 0:
                logger.warning(f"STATE TRANSITION ERROR: Count '{key}' was reset to zero")
                state_after[key] = state_before[key]
                logger.info(f"Auto-fixed by restoring '{key}' count to {state_before[key]}")
    
    return state_after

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
    
    # Skip if no driver available
    if not driver:
        error_msg = "Neo4j driver could not be created"
        logger.error(error_msg)
        raise ValueError(error_msg)
        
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
            
            # Apply state transition validation
            final_state = validate_state_transitions(updated_state, final_state)
            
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
    
    Raises:
        ValueError: If Neo4j driver is not available
    """
    def _load_repository_info(state_with_driver: DocumentationState) -> DocumentationState:
        logger.info("Loading repository information")
        
        # Get driver from state
        driver = state_with_driver.get("driver")
        
        # Ensure driver is available - no fallbacks
        if not driver:
            error_msg = "Neo4j driver not available in state. Cannot proceed without Neo4j."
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
    
    Raises:
        ValueError: If Neo4j driver is not available
    """
    def _load_modules(state_with_driver: DocumentationState) -> DocumentationState:
        logger.info("Loading modules from Neo4j")
        
        # Get driver from state
        driver = state_with_driver.get("driver")
        
        # Ensure driver is available - no fallbacks
        if not driver:
            error_msg = "Neo4j driver not available in state. Cannot proceed without Neo4j."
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
            state_with_driver["total_modules"] = len(modules)
            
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
    Includes a section for questions that need clarification.
    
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
        
        # Create a prompt for final documentation
        repo_name = repo_info.get("name", "")
        repo_language = repo_info.get("language", "")
        
        # Get REPO_DESCRIPTION from environment or state
        repo_description = state.get("repo_description", os.getenv("REPO_DESCRIPTION", ""))
        if repo_description:
            logger.info(f"Using repository description from environment: {repo_description[:50]}...")
        
        # Extract existing high-level documentation if available
        existing_doc = repo_info.get("high_level_doc", "")
        existing_doc_context = f"\nExisting Documentation:\n{existing_doc}" if existing_doc else ""
        
        # Build topic information for the prompt
        topics_context = ""
        for topic in identified_topics:
            topic_name = topic.get("topic", "")
            topic_summary = topic.get("summary", "")
            
            topics_context += f"\n## {topic_name}\n{topic_summary}\n"
            
            # Add subtopics if any
            subtopics = topic.get("sub_topics", [])
            for subtopic in subtopics:
                subtopic_name = subtopic.get("sub_topic", "")
                subtopic_summary = subtopic.get("summary", "")
                
                topics_context += f"\n### {subtopic_name}\n{subtopic_summary}\n"
        
        # Add repository description to the prompt context
        repo_description_context = f"\nRepository Description:\n{repo_description}" if repo_description else ""
        
        # Update the prompt to include the repository description
        prompt = f"""
        As a technical documentation expert, your task is to create comprehensive documentation for the {repo_name} codebase written in {repo_language}.
        
        {repo_description_context}
        
        Based on the following component summaries, create a well-structured technical documentation that:
        1. Provides a clear overview of the entire codebase and its purpose
        2. Identifies 4-8 major high-level product capabilities or components (NOT more than 8)
        3. Explains how each product capability solves specific user/customer needs
        4. Describes relationships and interactions between these capabilities
        5. Would help a new developer understand the value and architecture of the system
        6. INCLUDES A SECTION TITLED "Questions Needing Clarification" with exactly 5 specific questions focused on how different components in the codebase tie together
        
        IMPORTANT GUIDELINES FOR IDENTIFYING TOPICS:
        - Focus on PRODUCT CAPABILITIES rather than code organization
        - Group related functionality into cohesive, value-oriented features
        - Organize around what the software DOES for users, not how the code is structured
        - Name topics based on their business purpose, not technical implementation
        - Include 1-3 subtopics under each main topic to explain key technical components
        - For each topic and subtopic, clearly list the relevant files
        
        DEDICATED COMPONENT INTERACTIONS SECTION:
        You MUST include a prominent section titled "## Component Interactions and Integration Points" that provides:
        - A detailed explanation of how the major components work together
        - The data flow between different parts of the system
        - API boundaries and interface points between components
        - Dependencies and coupling patterns between modules
        - Common integration patterns used throughout the codebase
        - Sequence of operations for key processes that span multiple components
        
        For the "Questions Needing Clarification" section:
        - FOCUS EXCLUSIVELY ON HOW COMPONENTS INTERACT AND INTEGRATE with each other
        - Ask about data flow between components (how information passes between modules)
        - Ask about coupling patterns and dependency management between components
        - Ask about integration points and interfaces between major subsystems
        - Ask about architectural boundaries and how they're enforced
        - Ask about potential bottlenecks in component interactions
        - These questions will be used for further interviews with codebase experts
        
        {existing_doc_context}
        
        Component Information:
        {topics_context}
        
        Please structure your documentation with:
        - A title
        - Introduction and overview
        - Architecture and design
        - Component descriptions (as 4-8 main product capabilities with 1-3 subtopics each)
        - Component Interactions and Integration Points (detailed section on how components work together)
        - Questions Needing Clarification (with exactly 5 specific questions about component interactions and relationships)
        - Conclusion
        
        Use markdown formatting for better readability.
        """
        
        # Generate the final summary
        response = llm.invoke(prompt)
        final_summary = response.content
        
        # Update state
        state["final_summary"] = final_summary
        
        # Extract questions for later use in the interview
        try:
            questions_section = extract_clarification_questions(final_summary)
            if questions_section:
                state["clarification_questions"] = questions_section
                logger.info(f"Extracted clarification questions for interview: {len(questions_section)} questions")
        except Exception as e:
            logger.error(f"Error extracting clarification questions: {e}")
            # Don't overwrite existing clarification questions if they exist
            if "clarification_questions" not in state:
                state["clarification_questions"] = []
        
        # Create topics structure for JSON export
        topics_structure = []
        
        for topic in identified_topics:
            topic_name = topic.get("topic", "")
            topic_summary = topic.get("summary", "")
            topic_files = topic.get("files", [])
            
            topic_entry = {
                "name": topic_name,
                "summary": topic_summary,
                "files": topic_files,
                "subtopics": []
            }
            
            # Add subtopics if any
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
        
        # Update state with topics structure
        state["topics_structure"] = topics_structure
        
        logger.info("Generated final summary with clarification questions")
        
        return state
    except Exception as e:
        logger.error(f"Error generating final summary: {e}")
        # Don't overwrite existing final_summary if it exists
        if "final_summary" not in state:
            state["final_summary"] = "Error generating summary."
        return state

def extract_clarification_questions(final_summary):
    """
    Extract clarification questions from the final summary.
    
    Args:
        final_summary: The final summary text
        
    Returns:
        List of questions or empty list if none found
    """
    import re
    
    # Try different section title formats
    patterns = [
        r"#+\s*Questions\s+Needing\s+Clarification.*?\n(.*?)(?:#+|\Z)",
        r"#+\s*Questions\s+for\s+Clarification.*?\n(.*?)(?:#+|\Z)",
        r"#+\s*Questions.*?\n(.*?)(?:#+|\Z)",
        r"Questions\s+Needing\s+Clarification:?.*?\n(.*?)(?:#+|\Z)"
    ]
    
    for pattern in patterns:
        match = re.search(pattern, final_summary, re.DOTALL)
        if match:
            questions_text = match.group(1).strip()
            
            # Extract numbered or bulleted questions
            questions = []
            for line in questions_text.split('\n'):
                line = line.strip()
                if re.match(r'^[\d\.\-\*]+\s+', line):  # Matches numbers, bullets, etc.
                    questions.append(line)
            
            if questions:
                return questions
    
    return []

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
                return state_with_driver
            
            # Build a mapping of files to topics and subtopics
            file_to_topic = {}
            topic_index = {}
            
            for i, topic in enumerate(identified_topics):
                topic_name = topic.get("topic", f"Component {i+1}")
                topic_files = topic.get("files", [])
                
                topic_index[topic_name] = {
                    "index": i,
                    "subtopics": {}
                }
                
                # Map files to this topic
                for file_path in topic_files:
                    file_to_topic[file_path] = {
                        "topic": topic_name,
                        "subtopic": None
                    }
                
                # Process subtopics
                subtopics = topic.get("sub_topics", [])
                for j, subtopic in enumerate(subtopics):
                    subtopic_name = subtopic.get("sub_topic", f"Subcomponent {i+1}.{j+1}")
                    subtopic_files = subtopic.get("files", [])
                    
                    topic_index[topic_name]["subtopics"][subtopic_name] = j
                    
                    # Map files to this subtopic
                    for file_path in subtopic_files:
                        file_to_topic[file_path] = {
                            "topic": topic_name,
                            "subtopic": subtopic_name
                        }
            
            # Query for file dependencies
            with driver.session() as session:
                query = """
                MATCH (m1:MODULE)-[:DEPENDS_ON]->(m2:MODULE)
                RETURN m1.file_path AS source, m2.file_path AS target
                """
                result = session.run(query)
                
                dependencies = []
                for record in result:
                    dependencies.append({
                        "source": record["source"],
                        "target": record["target"]
                    })
            
            # Convert file dependencies to component relationships
            component_relationships = []
            
            for dep in dependencies:
                source_file = dep["source"]
                target_file = dep["target"]
                
                source_mapping = file_to_topic.get(source_file)
                target_mapping = file_to_topic.get(target_file)
                
                if source_mapping and target_mapping:
                    source_topic = source_mapping["topic"]
                    source_subtopic = source_mapping["subtopic"]
                    
                    target_topic = target_mapping["topic"]
                    target_subtopic = target_mapping["subtopic"]
                    
                    # Skip self-dependencies
                    if source_topic == target_topic and source_subtopic == target_subtopic:
                        continue
                    
                    # Create relationship entry
                    relationship = {
                        "source": {
                            "topic": source_topic,
                            "subtopic": source_subtopic,
                            "topic_index": topic_index[source_topic]["index"]
                        },
                        "target": {
                            "topic": target_topic,
                            "subtopic": target_subtopic,
                            "topic_index": topic_index[target_topic]["index"]
                        }
                    }
                    
                    if source_subtopic:
                        relationship["source"]["subtopic_index"] = topic_index[source_topic]["subtopics"][source_subtopic]
                    
                    if target_subtopic:
                        relationship["target"]["subtopic_index"] = topic_index[target_topic]["subtopics"][target_subtopic]
                    
                    component_relationships.append(relationship)
            
            # Update state
            state_with_driver["component_relationships"] = component_relationships
            
            logger.info(f"Generated {len(component_relationships)} component relationships")
            
            return state_with_driver
        except Exception as e:
            logger.error(f"Error generating component relationships: {e}")
            state_with_driver["component_relationships"] = []
            return state_with_driver
    
    # Execute with Neo4j driver
    return with_neo4j_driver(state, _generate_component_relationships)

def enhance_markdown_with_relationships(state: DocumentationState) -> DocumentationState:
    """
    Enhance the Markdown documentation with component relationship information.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with enhanced documentation
    """
    logger.info("Enhancing documentation with relationship information")
    
    try:
        final_summary = state.get("final_summary", "")
        component_relationships = state.get("component_relationships", [])
        
        if not component_relationships:
            logger.warning("No component relationships to enhance documentation with")
            return state
        
        # Get the LLM
        llm = state.get("llm")
        
        # Create a summary of component relationships
        relationship_summary = "Component Relationships:\n"
        
        for rel in component_relationships:
            source = rel["source"]
            target = rel["target"]
            
            source_desc = source["topic"]
            if source.get("subtopic"):
                source_desc += f" / {source['subtopic']}"
                
            target_desc = target["topic"]
            if target.get("subtopic"):
                target_desc += f" / {target['subtopic']}"
                
            relationship_summary += f"- {source_desc} → {target_desc}\n"
        
        # Create the enhancement prompt
        prompt = f"""
        You have a codebase documentation and additional information about component relationships.
        
        Enhance the documentation to include these component relationships in a way that:
        1. Maintains the existing structure and information
        2. Adds a relationships section or enhances the architecture section
        3. Describes how components interact with each other
        4. Makes the documentation more useful for understanding the codebase
        
        Original Documentation:
        {final_summary}
        
        {relationship_summary}
        
        Please provide the enhanced documentation in markdown format.
        """
        
        # Generate the enhanced documentation
        response = llm.invoke(prompt)
        enhanced_summary = response.content
        
        # Update state
        state["enhanced_summary"] = enhanced_summary
        
        logger.info("Enhanced documentation with relationship information")
        
        return state
    except Exception as e:
        logger.error(f"Error enhancing documentation: {e}")
        state["enhanced_summary"] = state.get("final_summary", "")
        return state

def store_summary(state: DocumentationState) -> DocumentationState:
    """
    Store the final summary and generated data to the filesystem.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with file paths
    """
    logger.info("Storing summary and generated data")
    
    try:
        output_dir = state.get("output_dir", "output")
        repo_info = state.get("repo_info", {})
        repo_name = repo_info.get("name", "unknown_repo")
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Store topics structure as JSON
        topics_structure = state.get("topics_structure", [])
        topics_file_path = os.path.join(output_dir, f"{repo_name}_topics.json")
        
        with open(topics_file_path, "w") as f:
            json.dump(topics_structure, f, indent=2)
        
        # Store final summary as Markdown
        final_summary = state.get("final_summary", "")
        summary_file_path = os.path.join(output_dir, f"{repo_name}_summary.md")
        
        with open(summary_file_path, "w") as f:
            f.write(final_summary)
        
        # Store enhanced summary as Markdown if available
        enhanced_summary = state.get("enhanced_summary")
        if enhanced_summary:
            enhanced_file_path = os.path.join(output_dir, f"{repo_name}_enhanced_summary.md")
            
            with open(enhanced_file_path, "w") as f:
                f.write(enhanced_summary)
        
        # Update state with file paths
        state["topics_file_path"] = topics_file_path
        state["summary_file_path"] = summary_file_path
        
        if enhanced_summary:
            state["enhanced_file_path"] = enhanced_file_path
        
        logger.info(f"Stored summary to {summary_file_path} and topics to {topics_file_path}")
        
        return state
    except Exception as e:
        logger.error(f"Error storing summary: {e}")
        return state

def upload_summary_to_s3(state: DocumentationState) -> DocumentationState:
    """
    Upload summary files to S3 if S3 bucket is configured.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with upload information
    """
    logger.info("Checking if upload to S3 is requested")
    
    try:
        s3_bucket = state.get("s3_bucket")
        
        # Also check environment variable if not in state
        if not s3_bucket:
            s3_bucket = os.getenv("S3_BUCKET_NAME")
        
        if not s3_bucket:
            logger.info("No S3 bucket configured, skipping upload")
            return state
        
        logger.info(f"Uploading summary files to S3 bucket: {s3_bucket}")
        
        # Import boto3 only when needed
        try:
            import boto3
        except ImportError:
            logger.error("boto3 not installed, cannot upload to S3")
            return state
        
        # Get file paths
        topics_file_path = state.get("topics_file_path")
        summary_file_path = state.get("summary_file_path")
        enhanced_file_path = state.get("enhanced_file_path")
        
        # Get S3 key prefix
        repo_info = state.get("repo_info", {})
        repo_name = repo_info.get("name", "unknown_repo")
        s3_key_prefix = f"{repo_name}/"
        
        # Initialize S3 client
        s3_client = boto3.client("s3")
        
        # Upload topics JSON
        if topics_file_path:
            topics_key = s3_key_prefix + os.path.basename(topics_file_path)
            s3_client.upload_file(topics_file_path, s3_bucket, topics_key)
            logger.info(f"Uploaded topics JSON to s3://{s3_bucket}/{topics_key}")
            
            # Update state with S3 key
            state["s3_topics_key"] = topics_key
        
        # Upload summary Markdown
        if summary_file_path:
            summary_key = s3_key_prefix + os.path.basename(summary_file_path)
            s3_client.upload_file(summary_file_path, s3_bucket, summary_key)
            logger.info(f"Uploaded summary Markdown to s3://{s3_bucket}/{summary_key}")
            
            # Update state with S3 key
            state["s3_summary_key"] = summary_key
        
        # Upload enhanced summary Markdown if available
        if enhanced_file_path:
            enhanced_key = s3_key_prefix + os.path.basename(enhanced_file_path)
            s3_client.upload_file(enhanced_file_path, s3_bucket, enhanced_key)
            logger.info(f"Uploaded enhanced summary Markdown to s3://{s3_bucket}/{enhanced_key}")
            
            # Update state with S3 key
            state["s3_enhanced_key"] = enhanced_key
        
        logger.info("S3 upload complete")
        
        return state
    except Exception as e:
        logger.error(f"Error uploading to S3: {e}")
        # Important - return the state even on error to ensure state is preserved
        return state

# Add to the state initialization code
state["s3_bucket"] = os.getenv("S3_BUCKET_NAME") 