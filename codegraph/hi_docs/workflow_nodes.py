import os
import logging
import json
import re
from typing import Dict, Any, List, Optional, Callable
from neo4j import GraphDatabase
from langchain_core.language_models import BaseLLM
from datetime import datetime

# Add imports for tokenization
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

from .types import DocumentationState
from .retrieval_helpers import get_repository_info

# Use centralised driver helper
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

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
    driver = get_neo4j_driver(neo4j_uri, neo4j_user, neo4j_password)
    if driver is None:
        raise ValueError("Could not establish Neo4j connection (see logs for details)")
        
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

def count_tokens(text: str, llm: Optional[BaseLLM] = None) -> int:
    """
    Count tokens using a model-agnostic method.
    Uses tiktoken's cl100k_base encoding if available (works well for most modern models),
    otherwise falls back to a conservative character-based estimation.
    
    Args:
        text: Text to count tokens for
        llm: LLM instance (not used in model-agnostic approach, kept for API compatibility)
        
    Returns:
        Estimated token count
    """
    try:
        # Use tiktoken with cl100k_base encoding if available
        # This works well for most modern models including GPT-3.5/4 and Claude
        if TIKTOKEN_AVAILABLE:
            try:
                encoding = tiktoken.get_encoding("cl100k_base")
                return len(encoding.encode(text))
            except Exception as e:
                logger.warning(f"Error with tiktoken encoding: {e}. Using fallback.")
        
        # Fallback to conservative character-based estimation
        # Using 3.5 characters per token as a middle ground that works for most models
        return int(len(text) / 3.5)
    
    except Exception as e:
        logger.warning(f"Error counting tokens: {e}. Using default approximation.")
        # Ultimate fallback 
        return int(len(text) / 3.5)

def process_large_context_in_batches(topics_context, repo_name, repo_language, repo_description, llm):
    """
    Process large context by breaking it into batches and then combining the results.
    
    Args:
        topics_context: The full concatenated topic summaries
        repo_name: Repository name
        repo_language: Repository language
        repo_description: Repository description
        llm: The LLM to use for processing
        
    Returns:
        Final combined documentation
    """
    try:
        # Estimate tokens using the improved token counter
        estimated_tokens = count_tokens(topics_context, llm)
        logger.info(f"Accurate token estimation for context: {estimated_tokens} tokens")
        
        # Target for each batch is 50k tokens (half of the 100k limit)
        target_tokens_per_batch = 50000
        
        # Split by main topic headers (## Topic)
        topic_sections = re.split(r'(?=\n## )', topics_context)
        logger.info(f"Split context into {len(topic_sections)} topic sections")
        
        # Count tokens for each section
        section_tokens = []
        for section in topic_sections:
            tokens = count_tokens(section, llm)
            section_tokens.append((section, tokens))
            logger.info(f"Section starting with '{section[:30]}...' has {tokens} tokens")
        
        # Create batches keeping topics together
        batches = []
        current_batch = ""
        current_batch_tokens = 0
        
        for section, tokens in section_tokens:
            # If this section alone exceeds the target, we'll need to handle it specially
            if tokens > target_tokens_per_batch:
                # If we have content in the current batch, finish it first
                if current_batch:
                    batches.append(current_batch)
                    current_batch = ""
                    current_batch_tokens = 0
                    
                # Split large section by subtopic headers or paragraphs if needed
                subsections = split_large_section(section, target_tokens_per_batch, llm)
                batches.extend(subsections)
                logger.info(f"Large section split into {len(subsections)} sub-batches")
                
            # If adding this section would exceed the target, finish the current batch
            elif current_batch_tokens + tokens > target_tokens_per_batch and current_batch:
                batches.append(current_batch)
                current_batch = section
                current_batch_tokens = tokens
            else:
                # Add to current batch
                current_batch += section
                current_batch_tokens += tokens
                
        # Add the final batch if it's not empty
        if current_batch:
            batches.append(current_batch)
            
        logger.info(f"Split large context into {len(batches)} batches")
        
        # Process each batch to generate a summary
        batch_summaries = []
        
        for i, batch in enumerate(batches):
            batch_tokens = count_tokens(batch, llm)
            logger.info(f"Processing batch {i+1}/{len(batches)} with {batch_tokens} tokens")
            
            # Create a prompt for batch processing that focuses on extracting key information
            batch_prompt = f"""
            You are analyzing part {i+1} of {len(batches)} of the product features in the {repo_name} codebase ({repo_language}).
            
            Extract and summarize the key product features and sub-features described below. Focus on:
            1. Product feature names and purposes
            2. Sub-feature names and purposes
            3. How these features contribute business value
            4. Any apparent relationships between features
            
            Product Feature Information (Batch {i+1}/{len(batches)}):
            {batch}
            
            Create a concise summary of these product features that captures the essential information.
            Use markdown formatting with clear headings and bullet points.
            Maintain the original feature and sub-feature names.
            """
            
            batch_response = llm.invoke(batch_prompt)
            batch_summaries.append(batch_response.content)
        
        # Create a final summary from the batch summaries
        combined_batch_summaries = "\n\n".join(batch_summaries)
        combined_tokens = count_tokens(combined_batch_summaries, llm)
        logger.info(f"Combined batch summaries: {combined_tokens} tokens")
        
        # Create the final documentation
        final_prompt = create_final_documentation_prompt(combined_batch_summaries, repo_name, repo_language, repo_description)
        final_prompt_tokens = count_tokens(final_prompt, llm)
        logger.info(f"Final prompt size: {final_prompt_tokens} tokens")
        
        final_response = llm.invoke(final_prompt)
        
        return final_response.content
    except Exception as e:
        logger.error(f"Error processing large context in batches: {e}")
        return f"Error generating documentation from large context: {str(e)}"

def split_large_section(section, target_tokens, llm):
    """
    Split an individual large section into smaller chunks.
    
    Args:
        section: The text section to split
        target_tokens: Target token count per chunk
        llm: LLM for token counting
        
    Returns:
        List of section chunks
    """
    # Try splitting by subtopic headers first (### Subtopic)
    if "\n### " in section:
        subsections = re.split(r'(?=\n### )', section)
        
        # If the first part contains the main topic header, keep it
        if not subsections[0].strip().startswith('###'):
            main_header = subsections[0]
            remaining = subsections[1:]
            
            # Recombine subsections with main header to stay under target
            chunks = []
            current_chunk = main_header
            current_tokens = count_tokens(current_chunk, llm)
            
            for subsection in remaining:
                subsection_tokens = count_tokens(subsection, llm)
                if current_tokens + subsection_tokens <= target_tokens:
                    current_chunk += subsection
                    current_tokens += subsection_tokens
                else:
                    chunks.append(current_chunk)
                    current_chunk = main_header + subsection  # Keep main header context
                    current_tokens = count_tokens(current_chunk, llm)
            
            if current_chunk:
                chunks.append(current_chunk)
                
            return chunks
    
    # Fallback: split by paragraphs
    paragraphs = re.split(r'\n\s*\n', section)
    
    chunks = []
    current_chunk = ""
    current_tokens = 0
    
    for para in paragraphs:
        para_tokens = count_tokens(para, llm)
        
        if current_tokens + para_tokens <= target_tokens:
            current_chunk += para + "\n\n"
            current_tokens += para_tokens
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = para + "\n\n"
            current_tokens = para_tokens
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks

def create_final_documentation_prompt(topics_context, repo_name, repo_language, repo_description):
    """
    Create the prompt for final documentation.
    
    Args:
        topics_context: The context with topic summaries
        repo_name: Repository name
        repo_language: Repository language
        repo_description: Repository description
        
    Returns:
        The formatted prompt
    """
    return f"""
    As an expert technical writer, produce **comprehensive, book-level documentation** for the `{repo_name}` codebase ({repo_language}).

    Repository Description: {repo_description}

    Use the **Product Feature Information** (derived from cluster and sub-cluster analyses) provided below.
    Your deliverable will be the primary landing documentation that helps a *brand-new developer* understand the system, its architecture, and 
    how to navigate the myriad generated docs that live under `.human/` and `.cursor/`.

    Product Feature Information:
    {topics_context}

    ----------------------  
    **MANDATORY SECTIONS & ORDER**  
    ----------------------  
    1. # {repo_name} – High-Level Overview  
        • 2-3 sentence elevator pitch of the product and core value proposition.

    2. ## System Architecture  
        • Layered description (e.g., presentation → service → data).  
        • Component breakdown that maps *major product features* (max 8) to code directories / packages.  
        • **Mermaid component diagram** illustrating the high-level architecture (use ```mermaid
          graph TD
          ...
          ``` syntax).  
        • Optional secondary Mermaid *sequence* or *flow* diagram if it adds clarity.

    3. ## Codebase Navigation Guide  
        • Explain repository layout (top-level folders, key sub-folders).  
        • Point readers to where *file-level* and *module-level* docs live ( `.human/rules/module/*` & `.cursor/rules/module/*` ).  
        • Tips on searching for components and following dependency chains.  
        • Table of common tasks → where to start reading / editing.

    4. ## Components & Sub-Components (Topics)  
        Enumerate the **Topics** (high-level components) and their **Sub-Topics** (sub-components).  
        For each major component (max 8):  
        • Detailed description of the component/sub-component's purpose, key APIs, and how it cooperates with other components/sub-components.  
        • Bullet list of associated file paths (modules / packages) – *list each as `[basename](./path)`*.  
        • NOTE: group sub-components under their parent component using sub-headings.  
        • For each sub-component, include its own bullet list of relevant file paths.

    5. ## Feature Interactions  
        • Detailed explanation of data/workflow between features.  
        • Bullet list ("•") for each interaction, referencing relevant modules.  
        • If helpful, include a Mermaid *flow* diagram.

    6. ## Developer Workflow & Best Practices  
        • How to run, test, and extend the system.  
        • Pointers to coding rules (e.g., `.cursor/rules`).  
        • CI/CD or container details if important.

    7. ## Open Questions  
        Generate 5-10 *high-value* questions that require human context
        Focuses on questions that cannot be answered purely by looking at the code
        Format as bullet list with "•" and end each with a "?".

    8. ## Glossary (Optional)  
        Abbreviations or domain terms the reader should know.

    ----------------------  
    **STYLE & OUTPUT RULES**  
    ----------------------  
    • Markdown only – **no code-block wrapping of the entire document**.  
    • Use clear, concise language.  
    • Prefer bullet lists for dense info, paragraphs for conceptual explanation.  
    • All Mermaid diagrams must be valid and minimal.  
    • Hyperlink file paths using markdown `[path](./<path>)` style where feasible.
    """

def generate_component_relationships(state: DocumentationState) -> DocumentationState:
    """
    Generate relationships between product features based on file dependencies.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with feature relationships
    """
    def _generate_component_relationships(state_with_driver: DocumentationState) -> DocumentationState:
        logger.info("Generating product feature relationships")
        
        try:
            driver = state_with_driver["driver"]
            identified_topics = state_with_driver.get("identified_topics", [])
            
            if not identified_topics:
                logger.warning("No identified topics for relationship generation")
                state_with_driver["component_relationships"] = []
                state_with_driver["component_relationships_text"] = ""
                return state_with_driver
            
            # Build a map of files to topics - each file maps to exactly one topic
            file_to_topic = {}
            
            # First, process all topics to assign files directly to their main topics
            # Since topics now include all subtopic files, we don't need to process subtopics separately
            for topic in identified_topics:
                topic_name = topic.get("topic", "")
                files = topic.get("files", [])
                
                for file_path in files:
                    # Assign this file to the current topic
                    file_to_topic[file_path] = topic_name
            
            # Get file dependencies from Neo4j
            with driver.session() as session:
                query = """
                MATCH (source:MODULE)-[r:DEPENDS_ON]->(target:MODULE)
                RETURN source.file_path AS source_file, target.file_path AS target_file, 
                       count(r) AS weight
                """
                result = session.run(query)
                
                # Build feature relationships
                feature_relationships = []
                for record in result:
                    source_file = record["source_file"]
                    target_file = record["target_file"]
                    weight = record["weight"]
                    
                    # Map files to topics
                    source_feature = file_to_topic.get(source_file)
                    target_feature = file_to_topic.get(target_file)
                    
                    # Only include relationships between different features
                    if source_feature and target_feature and source_feature != target_feature:
                        feature_relationships.append({
                            "source": source_feature,
                            "target": target_feature,
                            "weight": weight
                        })
            
            # Aggregate relationships between the same features
            aggregated_relationships = {}
            for rel in feature_relationships:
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
            
            # Generate text description of feature relationships
            relationships_text = ""
            if final_relationships:
                relationships_text = "## Feature Interactions\n\n"
                relationships_text += "The following product feature interactions have been identified based on code dependencies:\n\n"
                
                for rel in final_relationships[:10]:  # Limit to top 10 relationships
                    source = rel["source"]
                    target = rel["target"]
                    weight = rel["weight"]
                    relationships_text += f"- **{source}** interacts with **{target}** (strength: {weight})\n"
            
            # Update state
            state_with_driver["component_relationships"] = final_relationships
            state_with_driver["component_relationships_text"] = relationships_text
            
            logger.info(f"Generated {len(final_relationships)} product feature relationships")
            
            return state_with_driver
        except Exception as e:
            logger.error(f"Error generating product feature relationships: {e}")
            state_with_driver["component_relationships"] = []
            state_with_driver["component_relationships_text"] = ""
            return state_with_driver
    
    return with_neo4j_driver(state, _generate_component_relationships)

def enhance_markdown_with_relationships(state: DocumentationState) -> DocumentationState:
    """
    Enhance the markdown with product feature relationships.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with enhanced markdown
    """
    try:
        # Get the final summary and feature relationships
        final_summary = state.get("final_summary", "")
        component_relationships_text = state.get("component_relationships_text", "")
        
        if not final_summary:
            logger.warning("No final summary to enhance")
            return state
        
        # Determine if we should add relationships
        if component_relationships_text:
            # Check if a Feature Interactions section already exists
            interactions_section_present = "## Feature Interactions" in final_summary
            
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
        
        logger.info("Enhanced markdown with product feature relationships")
        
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
        
        driver = get_neo4j_driver(neo4j_uri, neo4j_user, neo4j_password)
        if driver is None:
            logger.error("Unable to establish Neo4j connection – skipping Neo4j persistence of summary")
            driver_unavailable = True
        else:
            driver_unavailable = False
        
        if driver and not driver_unavailable:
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
        
        # Create a safe working copy of state to prevent NoneType errors
        safe_state = {} if state is None else state.copy() if isinstance(state, dict) else {}
        
        # Get documentation markdown content with safer accessors
        enhanced_markdown = safe_state.get("enhanced_markdown", "")
        final_summary = safe_state.get("final_summary", "")
        markdown = enhanced_markdown or final_summary
        
        # Get repository information directly from environment variables as fallback
        repo_owner = os.getenv("REPO_OWNER", "")
        repo_name = os.getenv("REPO_NAME", "")
        cognito_user_id = os.getenv("COGNITO_USER_ID", "")
        
        # Get S3 bucket from environment variable
        bucket = os.getenv("S3_BUCKET_NAME", "")
        
        if not markdown:
            logger.warning("No markdown content to upload to S3")
            return safe_state
        
        if not bucket:
            logger.warning("S3_BUCKET_NAME not set, cannot upload documentation")
            return safe_state
        
        if not all([repo_owner, repo_name, cognito_user_id]):
            logger.warning("Missing repository information for S3 upload")
            return safe_state
        
        # Create S3 client
        s3_client = boto3.client('s3')
        
        # Documentation Resources Guide to add at the top
        documentation_guide = """## Documentation Resources Guide

This codebase has documentation at multiple levels. You should proactively use this documentation whenever working with code in this repository:

### File-Level Documentation
Whenever working with or explaining specific files, ALWAYS check the file documentation at:
`.cursor/rules/module/{file_path}.mdc`

Use this documentation for:
- Understanding any file you're modifying or explaining
- Implementing changes to existing files
- Creating new files that interact with existing ones
- Answering questions about implementation details
- Checking code patterns and conventions

### Component-Level Documentation
Whenever working with features or functional areas, ALWAYS check the component documentation at:
`.cursor/rules/component/{topic_name}/{subtopic_name}.mdc`

Use this documentation for:
- Understanding how components work together
- Implementing features that span multiple files
- Ensuring architectural consistency
- Preserving existing patterns and requirements
- Answering questions about functionality or features

Do not wait for users to specifically ask about documentation. Proactively use these resources for ANY task involving code in this repository to ensure accurate and consistent responses.

### Component Relationships
Refer to the Component Relationships section in this documentation to understand how different parts of the codebase interact with each other. This textual representation shows dependencies, data flow, and functional relationships between components.

### Documentation Maintenance
When you make significant changes to code, you MUST suggest updating the corresponding documentation:

1. If you modify a file's purpose, structure, or API, suggest updates to its file-level documentation
2. If you change component behavior, architecture, or interactions, suggest updates to component-level documentation
3. When suggesting documentation updates, identify:
   - Which documentation file needs updating
   - What specific sections need to be changed
   - What information should be added or modified

Keeping documentation synchronized with code is critical for maintaining long-term code quality and developer understanding.

---

"""
        
        # Get topics and add file listings
        identified_topics = safe_state.get("identified_topics", []) or []
        markdown_with_files = add_file_listings_to_markdown(markdown, identified_topics)
        
        # Ensure markdown exists and is a string
        if not markdown_with_files or not isinstance(markdown_with_files, str):
            markdown_with_files = "No documentation content available."
            logger.warning("Empty or invalid markdown content detected, using placeholder")
            
        # Create MDC content with additional documentation info and the guide at the top
        try:
            mdc_content = f"""---
description: High-level documentation for the codebase
globs: 
alwaysApply: true
---

{documentation_guide}
{markdown_with_files}
"""
        except Exception as content_error:
            logger.error(f"Error creating MDC content: {content_error}")
            # Fallback to simpler content
            mdc_content = """---
description: High-level documentation for the codebase
globs: 
alwaysApply: true
---

Documentation content unavailable.
"""
            
        # Paths for MDC and MD files
        mdc_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/overall/overall_documentation.mdc"
        md_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/overall/overall_documentation.md"
        
        logger.info(f"Uploading documentation to S3 bucket {bucket}")
        logger.info(f"MDC path: {mdc_path}")
        logger.info(f"MD path: {md_path}")
        
        try:
            # Upload MDC file
            if mdc_content and mdc_path:
                s3_client.put_object(
                    Bucket=bucket,
                    Key=mdc_path,
                    Body=mdc_content.encode('utf-8'),
                    ContentType="text/markdown"
                )
                logger.info(f"Uploaded overall documentation in MDC format to S3: {mdc_path}")
            
            # Upload MD file for humans
            if markdown_with_files and md_path:
                s3_client.put_object(
                    Bucket=bucket,
                    Key=md_path,
                    Body=markdown_with_files.encode('utf-8'),
                    ContentType="text/markdown"
                )
                logger.info(f"Uploaded overall documentation in MD format to S3: {md_path}")
        except Exception as upload_error:
            logger.error(f"Error uploading documentation files: {upload_error}")
            # Continue processing despite upload errors
            # Do not return state here as we want to continue with JSON upload
        
        # Create structured summary for JSON with null checking - safely accessing nested dictionaries
        repo_info = safe_state.get("repo_info", {}) or {}
        identified_topics = safe_state.get("identified_topics", []) or []
        component_relationships_text = safe_state.get("component_relationships_text", "") or ""
        
        # Safely create topics structure
        topics_structure = []
        for topic in identified_topics:
            if not isinstance(topic, dict):
                continue
                
            topic_name = topic.get("topic", "")
            topic_summary = topic.get("summary", "")
            topic_files = topic.get("files", []) or []
            
            topic_entry = {
                "topic": topic_name,
                "summary": topic_summary,
                "files": topic_files,
                "sub_topics": []
            }
            
            # Add subtopics
            subtopics = topic.get("sub_topics", []) or []
            for subtopic in subtopics:
                if not isinstance(subtopic, dict):
                    continue
                    
                subtopic_name = subtopic.get("sub_topic", "")
                subtopic_summary = subtopic.get("summary", "")
                subtopic_files = subtopic.get("files", []) or []
                
                # Start with files provided directly
                subtopic_files = subtopic.get("files", []).copy()

                # Augment from summary IDs if supplied
                for summary_id in subtopic.get("summaries", []):
                    subtopic_files.extend(summary_id_to_files.get(summary_id, []))
                
                subtopic_entry = {
                    "sub_topic": subtopic_name,
                    "summary": subtopic_summary,
                    "files": subtopic_files
                }
                
                topic_entry["sub_topics"].append(subtopic_entry)
            
            # Add all files from subtopics to topic files (ensuring parent includes all child files)
            for subtopic in subtopics:
                topic_files.extend(subtopic.get("files", []))
            
            # Remove duplicates
            topic_files = list(set(topic_files))
            
            # Add to topics list
            topic_entry = {
                "topic": topic_name,
                "summary": topic_summary,
                "files": topic_files,
                "sub_topics": subtopics
            }
            
            topics_structure.append(topic_entry)
        
        # Add component relationships as topic_connections
        component_relations_lines = []
        if component_relationships_text:
            lines = component_relationships_text.split("\n")
            for line in lines:
                if line.strip().startswith("-"):
                    formatted_line = line.strip().replace("- ", "• ")
                    component_relations_lines.append(formatted_line)
        
        # Create structured summary with the exact format requested
        repo_description = safe_state.get("repo_description", os.getenv("REPO_DESCRIPTION", ""))
        timestamp = safe_state.get("timestamp", "") or datetime.now().isoformat()
        modules = safe_state.get("modules", []) or []
        
        # Retrieve repository info from environment variables if not in state
        if not repo_info or not repo_info.get("name"):
            repo_info = {
                "name": repo_name,
                "owner": repo_owner,
                "description": repo_description
            }
        
        # Safe language extraction
        language = "unknown"
        language_info = safe_state.get("language_info", {}) or {}
        if isinstance(language_info, dict):
            language = language_info.get("language", repo_info.get("language", os.getenv("PRIMARY_LANGUAGE", "unknown")))
        
        structured_summary = {
            "codebase_documentation": {
                "overall_summary": markdown_with_files,
                "topics": topics_structure,
                "topic_connections": component_relations_lines
            },
            "metadata": {
                "repository": {
                    "name": repo_name,
                    "url": f"https://github.com/{repo_owner}/{repo_name}",
                    "branch": "main",
                    "language": language,
                    "file_count": None,
                    "high_level_doc": None
                },
                "generated_at": timestamp,
                "analyzed_modules_count": len(modules) if modules else 0,
                "batch_count": 1
            }
        }
        
        logger.info(f"Prepared structured summary with {len(topics_structure)} topics")
        
        # Safely update state with structured summary
        if isinstance(safe_state, dict):
            safe_state["structured_summary"] = structured_summary
        
        try:
            # Upload structured summary as JSON
            if cognito_user_id and repo_owner and repo_name and structured_summary:
                json_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/overall/nested_topics_summary.json"
                s3_client.put_object(
                    Bucket=bucket,
                    Key=json_path,
                    Body=json.dumps(structured_summary, indent=2).encode("utf-8"),
                    ContentType="application/json"
                )
                logger.info(f"Uploaded structured summary to S3: {json_path}")
            else:
                logger.warning("Missing required information for structured summary upload")
        except Exception as json_error:
            logger.error(f"Error uploading structured summary JSON: {json_error}")
        
        logger.info("Documentation upload to S3 completed successfully")
        return safe_state
    except Exception as e:
        logger.error(f"Error uploading summary to S3: {e}")
        # Return either the original state or an empty dict if state is None
        return state if state is not None else {}

def add_file_listings_to_markdown(markdown: str, topics: List[Dict[str, Any]]) -> str:
    """
    Adds file listings to each topic and subtopic section in the markdown documentation.
    
    Args:
        markdown: The original markdown content
        topics: List of topics with associated files
        
    Returns:
        Updated markdown with file listings added to each topic/subtopic section
    """
    if not markdown or not topics:
        return markdown
    
    # Create a dictionary to map topic and subtopic names to their file lists
    topic_files_map = {}
    subtopic_files_map = {}
    
    # Populate the maps
    for topic in topics:
        topic_name = topic.get("topic", "")
        topic_files = topic.get("files", [])
        if topic_name and topic_files:
            topic_files_map[topic_name] = topic_files
            
        # Process subtopics
        for subtopic in topic.get("sub_topics", []):
            subtopic_name = subtopic.get("sub_topic", "")
            subtopic_files = subtopic.get("files", [])
            if subtopic_name and subtopic_files:
                subtopic_files_map[subtopic_name] = subtopic_files
    
    # Split the markdown into lines
    lines = markdown.split('\n')
    updated_lines = []
    
    i = 0
    while i < len(lines):
        line = lines[i]
        updated_lines.append(line)
        
        # Check if the line is a topic heading (###)
        if line.startswith("### ") and ":" not in line:
            topic_name = line[4:].strip()
            
            # Add files section if this topic has files
            if topic_name in topic_files_map:
                # Look ahead to see if we insert files before sub-features
                insert_index = i + 1
                while insert_index < len(lines) and not (lines[insert_index].startswith("##")):
                    if "**Key Sub-Features:**" in lines[insert_index]:
                        break
                    insert_index += 1
                
                # Format the files list
                files = topic_files_map[topic_name]
                file_section = format_file_listing(files, topic_name)
                
                # Add blank line before file section if not already present
                if updated_lines[-1].strip():
                    updated_lines.append("")
                
                # Add file section after the topic heading
                for file_line in file_section.split('\n'):
                    updated_lines.append(file_line)
                
                # Add blank line after file section
                updated_lines.append("")
        
        # Check if the line is a subtopic heading (starts with - or -)
        elif line.strip().startswith("- **") or line.strip().startswith("* **"):
            # Extract subtopic name
            match = re.match(r'[-*] \*\*(.*?)(?:\*\*:|:\*\*|\*\*)(.*)', line)
            if match:
                subtopic_name = match.group(1).strip()
                
                # Add files section if this subtopic has files
                if subtopic_name in subtopic_files_map:
                    # Format the files list
                    files = subtopic_files_map[subtopic_name]
                    # Use more compact indented format for subtopics
                    file_section = format_file_listing(files, subtopic_name, is_subtopic=True)
                    
                    # Add file section after the subtopic line with indentation
                    for file_line in file_section.split('\n'):
                        updated_lines.append("  " + file_line)
                    
                    # Add blank line after file section
                    updated_lines.append("")
        
        i += 1
    
    return '\n'.join(updated_lines)

def format_file_listing(files: List[str], component_name: str, is_subtopic: bool = False) -> str:
    """
    Formats a list of files into a readable section for documentation.
    
    Args:
        files: List of file paths
        component_name: Name of the topic or subtopic
        is_subtopic: Whether this is for a subtopic (changes formatting)
        
    Returns:
        Formatted file listing as a string
    """
    if not files:
        return ""
    
    # Use a simpler format for subtopics to save space
    if is_subtopic:
        listing = f"  **Files ({len(files)})**: "
        file_paths = [f"`{os.path.basename(file)}`" for file in sorted(files)]
        
        # Group by 3 files per line to keep it compact
        grouped_files = []
        for i in range(0, len(file_paths), 3):
            group = ", ".join(file_paths[i:i+3])
            grouped_files.append(group)
        
        return listing + "\n  " + "\n  ".join(grouped_files)
    else:
        # More detailed format for main topics
        listing = f"**Files ({len(files)}):**\n"
        
        # Create a table for main topics
        listing += "| File | Path |\n"
        listing += "| ---- | ---- |\n"
        
        # Sort files for consistent presentation
        sorted_files = sorted(files)
        
        # Add each file to the table, using basename for readability
        for file in sorted_files:
            basename = os.path.basename(file)
            listing += f"| `{basename}` | `{file}` |\n"
        
        return listing

def generate_final_summary(state: DocumentationState) -> DocumentationState:
    """
    Generate a comprehensive final summary of the codebase from the identified topics.
    Uses the concatenated cluster/subcluster summaries as context.
    Processes large context in batches if needed.
    
    Args:
        state: The current documentation state
        
    Returns:
        Updated state with final summary
    """
    try:
        # Get the identified topics and original cluster summaries
        identified_topics = state.get("identified_topics", [])
        cluster_summaries = state.get("cluster_summaries", [])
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
        
        # Build topic information for the prompt - using cluster/subcluster summaries
        topics_context = ""
        for topic in identified_topics:
            topic_name = topic.get("topic", "")
            topic_summary = topic.get("summary", "")
            topic_files = topic.get("files", [])
            
            # Include notable files, prioritizing unique files (not in subtopics)
            subtopics = topic.get("sub_topics", [])
            subtopic_files = set()
            for subtopic in subtopics:
                subtopic_files.update(subtopic.get("files", []))
            
            # Find unique files in this topic (not in any subtopic)
            unique_topic_files = [f for f in topic_files if f not in subtopic_files]
            
            # If we have unique files, prioritize those, otherwise use the consolidated list
            display_files = unique_topic_files if unique_topic_files else topic_files
            # Limit the display for readability
            file_list = ", ".join(display_files[:5])
            if len(display_files) > 5:
                file_list += f" and {len(display_files) - 5} more files"
            
            # Add total file count for context
            file_count_info = f"({len(topic_files)} total files including sub-features)"
            
            # For clusters with subclusters, we might have an empty summary due to our new approach
            if topic_summary:
                topics_context += f"\n## {topic_name}\n{topic_summary}\n\nKey files: {file_list} {file_count_info}\n"
            else:
                # Check if this topic has subclusters
                if subtopics:
                    topics_context += f"\n## {topic_name}\nThis product feature has {len(subtopics)} sub-features described below.\n\nKey files: {file_list} {file_count_info}\n"
                else:
                    # Fallback for topics with no summary and no subtopics
                    topics_context += f"\n## {topic_name}\nA product feature of the system.\n\nKey files: {file_list}\n"
            
            # Add subtopics if any - always include all subcluster information
            for subtopic in subtopics:
                subtopic_name = subtopic.get("sub_topic", "")
                subtopic_summary = subtopic.get("summary", "")
                subtopic_files = subtopic.get("files", [])
                
                sub_file_list = ", ".join(subtopic_files[:3])
                if len(subtopic_files) > 3:
                    sub_file_list += f" and {len(subtopic_files) - 3} more files"
                
                # Only add if the subtopic has a summary
                if subtopic_summary:
                    topics_context += f"\n### {subtopic_name}\n{subtopic_summary}\n\nKey files: {sub_file_list}\n"
        
        # Add original cluster summaries as additional detailed context
        if cluster_summaries:
            cluster_details_context = "\n\n## DETAILED CLUSTER ANALYSIS\n\n"
            cluster_details_context += "The following are detailed technical analyses of code clusters that may provide additional context:\n\n"
            
            for i, summary in enumerate(cluster_summaries[:10]):  # Limit to first 10 to manage context size
                summary_id = summary.get("temp_id", f"Summary_{i}")
                summary_text = summary.get("summary", "")
                summary_files = summary.get("files", [])
                
                # Add a compact representation of the files for reference
                file_sample = ", ".join(summary_files[:3])
                if len(summary_files) > 3:
                    file_sample += f" and {len(summary_files) - 3} more files"
                
                cluster_details_context += f"### Cluster {summary_id}\n{summary_text}\n\nFiles: {file_sample}\n\n"
            
            # Append the cluster details to the main context
            logger.info(f"Adding detailed analysis from {min(10, len(cluster_summaries))} original clusters as additional context")
            topics_context += f"\n{cluster_details_context}"
        
        # Log warning if topics_context is empty
        if not topics_context.strip():
            logger.warning("No content available for overall documentation")
            # Create a minimal fallback context
            topics_context = "No detailed product feature information available. Please refer to the codebase directly."
            
        # Check if we need to process in batches due to large context size
        # Use more accurate token counting
        estimated_tokens = count_tokens(topics_context, llm)
        logger.info(f"Accurate token estimation of concatenated summaries: {estimated_tokens}")
        
        if estimated_tokens > 100000:
            logger.info("Concatenated summaries exceed 100k tokens, processing in batches")
            final_summary = process_large_context_in_batches(topics_context, repo_name, repo_language, repo_description, llm)
        else:
            # Create the prompt for final documentation with the concatenated summaries
            prompt = create_final_documentation_prompt(topics_context, repo_name, repo_language, repo_description)
            prompt_tokens = count_tokens(prompt, llm)
            logger.info(f"Final documentation prompt size: {prompt_tokens} tokens")
            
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

def categorize_summaries(state: DocumentationState) -> DocumentationState:
    """
    Categorize flat cluster summaries into meaningful product-level topics and subtopics.
    This function takes the raw summaries generated for each cluster/subcluster and
    organizes them into a structured hierarchy of topics and subtopics.
    
    Args:
        state: The current documentation state with cluster summaries
        
    Returns:
        Updated state with categorized topics and subtopics
    """
    # First create a copy of the state to avoid mutation issues
    updated_state = dict(state)
    
    try:
        # Get the cluster summaries directly from state
        cluster_summaries = updated_state.get("cluster_summaries", [])
        repo_info = updated_state.get("repo_info", {})
        
        # Log detailed state information for debugging
        logger.info(f"Categorization state has keys: {list(updated_state.keys())}")
        logger.info(f"Cluster summaries count in state: {len(cluster_summaries)}")
        
        if not cluster_summaries:
            logger.warning("No cluster summaries found for categorization - this will cause documentation generation to fail")
            updated_state["identified_topics"] = []
            return updated_state
        
        logger.info(f"Starting categorization of {len(cluster_summaries)} cluster summaries")
        
        # Get the LLM
        llm = updated_state.get("llm")
        
        # Get repository information
        repo_name = repo_info.get("name", "")
        repo_language = repo_info.get("language", "")
        repo_description = updated_state.get("repo_description", os.getenv("REPO_DESCRIPTION", ""))
        
        # Prepare summaries for the categorization prompt
        summaries_context = ""
        for i, summary in enumerate(cluster_summaries):
            summary_id = summary.get("temp_id", f"Summary_{i}")
            summary_text = summary.get("summary", "")
            files = summary.get("files", [])
            
            # Include a sample of files for context
            file_sample = ", ".join(files[:3])
            if len(files) > 3:
                file_sample += f" and {len(files) - 3} more files"
                
            # Add to context with a clear identifier
            summaries_context += f"\n## {summary_id}\n{summary_text}\n\nFiles: {file_sample}\n"
        
        # Create a prompt for categorizing the summaries into topics and subtopics
        categorization_prompt = f"""
        You are an expert software architect tasked with organizing code summaries into a product-focused structure.
        
        Below are summaries of different code groups from a {repo_language} codebase called "{repo_name}".
        
        Repository Description: {repo_description}
        
        I need you to:
        1. Identify 4-8 main product features or functional areas that these code groups represent
        2. Categorize each code group (summary) as either a main product feature or a sub-feature of a main feature
        3. Give each product feature and sub-feature a clear, descriptive name focused on business functionality
        
        Guidelines:
        - Focus on business/product functionality, not technical implementation
        - Each main feature should have 1-4 sub-features (if appropriate)
        - Some code groups might be standalone features without sub-features
        - Make sure every code group is categorized
        
        Code Group Summaries:
        {summaries_context}
        
        Your reply **must** be valid JSON in this exact shape (no extra keys):
        ```json
        {{{{
          "topics": [
            {{{{
              "topic": "<Feature Name>",
              "summary": "<one-line blurb>",
              "files": ["path/a.py", "path/b.py"],
              "summaries": ["Summary_1", "Summary_5"],  // keep for traceability
              "sub_topics": [
                {{{{
                  "sub_topic": "<Sub-feature Name>",
                  "summary": "<blurb>",
                  "files": ["path/c.py"],
                  "summaries": ["Summary_2"]
                }}}}
              ]
            }}}}
          ]
        }}}}
        ```
        
        **MANDATORY RULES**
        1. Every "files" array must contain at least one entry.
        2. A file path may appear under exactly one topic or sub-topic.
        3. Every cluster summary ID listed in "summaries" must come from the list above.
        4. Do not wrap the JSON in markdown except for the ```json block shown above.
        """
        
        # -------------------------
        #  LLM + STRICT VALIDATION
        # -------------------------

        def _extract_json_block(text: str) -> Optional[str]:
            """Return the first JSON block found in text (inside ```), else None."""
            match = re.findall(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
            if match:
                return match[0]
            alt = re.search(r'(\{\s*"topics"[\s\S]*?\})', text)
            return alt.group(1) if alt else None

        categorization = None
        for attempt in range(2):
            logger.info(f"Categorisation LLM call attempt {attempt+1}/2")
            response = llm.invoke(categorization_prompt)
            cat_text = response.content.strip()
            json_block = _extract_json_block(cat_text)
            if not json_block:
                logger.warning("No JSON block found in LLM response")
                continue  # retry

            try:
                categorization_candidate = json.loads(json_block)
            except json.JSONDecodeError as e:
                logger.warning(f"JSON decode error: {e}")
                continue  # retry

            # ----- validation: every topic & sub-topic must have files -----
            def _has_files(topic_obj):
                return bool(topic_obj.get("files"))

            valid = True
            for t in categorization_candidate.get("topics", []):
                if not _has_files(t):
                    valid = False; break
                for st in t.get("sub_topics", []):
                    if not _has_files(st):
                        valid = False; break
                if not valid:
                    break

            if valid:
                categorization = categorization_candidate
                break  # success
            else:
                logger.warning("Validation failed – some topics have empty 'files'; retrying once")

        if categorization is None:
            logger.error("Categorisation failed after 2 attempts – aborting workflow")
            updated_state["identified_topics"] = []
            return updated_state

        # Create a mapping from summary ID to files
        summary_id_to_files = {summary.get("temp_id", f"Summary_{i}"): summary.get("files", []) 
                               for i, summary in enumerate(cluster_summaries)}
        
        # Create the final topics structure
        identified_topics = []
        
        for topic in categorization.get("topics", []):
            topic_name = topic.get("topic", "")
            topic_summary = topic.get("summary", "")
            summary_ids = topic.get("summaries", [])
            
            # Start with any files the LLM already supplied
            topic_files = topic.get("files", []).copy()

            # If the schema still includes mapping by summary IDs, augment from those
            for summary_id in summary_ids:
                topic_files.extend(summary_id_to_files.get(summary_id, []))
            
            # Process subtopics
            sub_topics = []
            for subtopic in topic.get("sub_topics", []):
                subtopic_name = subtopic.get("sub_topic", "")
                subtopic_summary = subtopic.get("summary", "")
                subtopic_summary_ids = subtopic.get("summaries", [])
                
                # Start with files provided directly
                subtopic_files = subtopic.get("files", []).copy()

                # Augment from summary IDs if supplied
                for summary_id in subtopic_summary_ids:
                    subtopic_files.extend(summary_id_to_files.get(summary_id, []))
                
                # Add to subtopics list
                sub_topics.append({
                    "sub_topic": subtopic_name,
                    "summary": subtopic_summary,
                    "files": subtopic_files
                })
            
            # Add all files from subtopics to topic files (ensuring parent includes all child files)
            for subtopic in sub_topics:
                topic_files.extend(subtopic.get("files", []))
            
            # Remove duplicates
            topic_files = list(set(topic_files))
            
            # Add to topics list
            identified_topics.append({
                "topic": topic_name,
                "summary": topic_summary,
                "files": topic_files,
                "sub_topics": sub_topics
            })
        
        # Update state with identified topics
        updated_state["identified_topics"] = identified_topics
        
        # Ensure cluster_summaries are preserved in the state for future nodes
        if cluster_summaries and "cluster_summaries" not in updated_state:
            updated_state["cluster_summaries"] = cluster_summaries
        
        logger.info(f"Successfully categorized summaries into {len(identified_topics)} topics")
        topic_names = [topic.get("topic") for topic in identified_topics]
        logger.info(f"Identified topics: {topic_names}")
        
        return updated_state
            
    except Exception as e:
        logger.error(f"Error categorizing summaries: {e}")
        updated_state["identified_topics"] = []
        return updated_state 