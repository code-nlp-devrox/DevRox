import logging
from datetime import datetime
import boto3
import os
import json
import time
import concurrent.futures
import gc
import sys
import psutil
from langgraph.graph import StateGraph, START, END
from codegraph.codegraph.config import get_openai_llm, get_llm, get_provider_llm
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import re
import copy
from langgraph.checkpoint.memory import MemorySaver
from neo4j import GraphDatabase

# Import the node functions and the DocumentationState
from .types import DocumentationState
from .workflow_nodes import (
    load_repository_info,
    load_modules,
    generate_final_summary,
    generate_component_relationships,
    enhance_markdown_with_relationships,
    store_summary,
    upload_summary_to_s3,
)
from .clustering_nodes import (
    generate_topological_clusters,
    summarize_code_clusters,
)
# Import the reflection bot for the interview process
from codegraph.chatbot.src.bot.reflection_bot import get_bot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# Memory monitoring utilities
def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    return memory_info.rss / (1024 * 1024)  # Convert to MB

def log_memory_usage(label="Current"):
    """Log current memory usage"""
    memory_mb = get_memory_usage()
    logger.info(f"MEMORY: {label} - {memory_mb:.2f} MB")

def memory_monitored(func):
    """Decorator to monitor memory before and after a function execution"""
    def wrapper(state, *args, **kwargs):
        function_name = func.__name__
        logger.info(f"Starting {function_name}...")
        log_memory_usage(f"Before {function_name}")
        
        # Force garbage collection before execution
        gc.collect()
        
        # Execute the function
        result = func(state, *args, **kwargs)
        
        # Force garbage collection after execution
        gc.collect()
        log_memory_usage(f"After {function_name}")
        logger.info(f"Completed {function_name}")
        
        return result
    return wrapper

# Content trimming utilities
def trim_large_content(state, max_length=100000):
    """Trim large text content in state to reduce memory usage"""
    if not isinstance(state, dict):
        return state
    
    # Keys that might contain large text that can be trimmed after use
    large_text_keys = [
        "code_content", "raw_code", "cluster_code", "module_code",
        "interview_transcript", "raw_cluster_data"
    ]
    
    # Create a new dict to avoid modifying the original
    trimmed_state = {}
    
    # Process the state dictionary
    for key, value in state.items():
        if key in large_text_keys and isinstance(value, str) and len(value) > max_length:
            # Trim large text after it's been processed
            trimmed_state[key] = f"[TRIMMED] Content was {len(value)} characters"
            logger.info(f"Trimmed large content in key: {key}")
        elif isinstance(value, dict):
            # Recursively process nested dictionaries
            trimmed_state[key] = trim_large_content(value, max_length)
        elif isinstance(value, list):
            # Recursively process items in lists
            trimmed_state[key] = [
                trim_large_content(item, max_length) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            # Keep other values unchanged
            trimmed_state[key] = value
    
    return trimmed_state

# Custom function to clean Neo4j drivers from state
def clean_neo4j_drivers(state):
    """Remove Neo4j driver objects from state to prevent serialization errors."""
    if not isinstance(state, dict):
        return state
        
    clean_state = {}
    for k, v in state.items():
        # Skip Neo4j driver objects - check by key and by object type
        if k == "driver" or k == "driver_instance" or (
            isinstance(v, object) and 
            getattr(v, "__class__", None) and 
            "Neo4j" in str(v.__class__.__name__)
        ):
            continue
            
        # Recursively clean lists and dicts
        if isinstance(v, dict):
            clean_state[k] = clean_neo4j_drivers(v)
        elif isinstance(v, list):
            clean_state[k] = [
                clean_neo4j_drivers(item) if isinstance(item, (dict, list)) else item
                for item in v
            ]
        else:
            clean_state[k] = v
            
    return clean_state

# Custom checkpoint saver that automatically cleans Neo4j drivers
class DriverSafeMemorySaver(MemorySaver):
    """
    A MemorySaver that automatically removes Neo4j driver objects before saving.
    """
    def __init__(self):
        super().__init__()
        
    def put(self, *args, **kwargs):
        """Override put to clean Neo4j drivers before saving.
        
        This method accepts variable arguments to match the parent class signature,
        which might change across LangGraph versions.
        """
        # Extract the values from args or kwargs
        # The checkpoint value is typically the second argument (args[1])
        value = args[1] if len(args) > 1 else None
        
        # Clean Neo4j drivers from the checkpoint value if it exists
        if value and hasattr(value, "checkpoint") and value.checkpoint:
            # Convert to dict to manipulate
            if isinstance(value.checkpoint, dict) and "channel_values" in value.checkpoint:
                channel_values = value.checkpoint["channel_values"]
                # Clean Neo4j drivers and trim large content
                clean_values = clean_neo4j_drivers(channel_values)
                # Trim large content to reduce memory usage
                clean_values = trim_large_content(clean_values)
                # Update the checkpoint
                value.checkpoint["channel_values"] = clean_values
        
        # Force garbage collection before saving
        gc.collect()       
        
        # Call parent implementation with same arguments
        return super().put(*args, **kwargs)


def verify_state_transition(node_name, prev_state, curr_state):
    """
    Verifies critical state keys are correctly passed between nodes.
    Especially useful for debugging LangGraph state transitions.
    
    Args:
        node_name: Name of the current node
        prev_state: Previous state
        curr_state: Current state
    """
    if prev_state is None or curr_state is None:
        return
        
    # Critical keys that should be preserved between nodes
    critical_keys = ["clusters", "total_clusters", "total_subclusters"]
    
    for key in critical_keys:
        if key in prev_state and key not in curr_state:
            logger.warning(f"STATE TRANSITION ERROR: Key '{key}' was in previous state but missing in current state at node '{node_name}'")
            # Copy the key to the current state to ensure continuity
            curr_state[key] = prev_state[key]
            logger.info(f"Auto-fixed by copying '{key}' from previous state")
        elif key in prev_state and key in curr_state:
            # For collection types, check if they're empty in current state but not in previous
            if isinstance(prev_state[key], (list, dict)) and isinstance(curr_state[key], (list, dict)):
                if prev_state[key] and not curr_state[key]:
                    logger.warning(f"STATE TRANSITION ERROR: Key '{key}' was non-empty in previous state but empty in current state at node '{node_name}'")
                    # Copy the key to the current state to ensure continuity
                    curr_state[key] = prev_state[key]
                    logger.info(f"Auto-fixed by copying non-empty '{key}' from previous state")


def update_doc_status(status_table, cognito_user_id, update_dict):
    """
    Updates the documentation status in DynamoDB.
    
    Args:
        status_table: DynamoDB table object 
        cognito_user_id: User ID (COGNITO_USER_ID)
        update_dict: Dictionary of attributes to update
    """
    try:
        # Reserved keywords in DynamoDB
        reserved_keywords = {
            'error', 'status', 'condition', 'update', 'action', 'time', 
            'attribute', 'name', 'type', 'values', 'key', 'size'
        }
        
        # Process the update dictionary to handle reserved keywords
        processed_update_dict = {}
        for key, value in update_dict.items():
            # If key is a reserved keyword, rename it to avoid conflicts
            if key.lower() in reserved_keywords:
                new_key = f"{key}_attr"
                logger.info(f"Renamed reserved DynamoDB keyword '{key}' to '{new_key}'")
                processed_update_dict[new_key] = value
            else:
                processed_update_dict[key] = value
        
        # Build the update expression
        update_expression = "SET updatedAt = :updatedAt"
        expression_values = {
            ":updatedAt": datetime.utcnow().isoformat() + 'Z'
        }
        
        # Define expression attribute names for special characters and reserved keywords
        expression_names = {}
        
        # Add each update item to the expression
        for key, value in processed_update_dict.items():
            # Create a safe attribute name for all keys to be consistent
            safe_key = f"#{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"
            update_expression += f", {safe_key} = :{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"
            expression_names[safe_key] = key
            expression_values[f":{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"] = value
        
        # Update the record
        update_params = {
            "Key": {
                'COGNITO_USER_ID': cognito_user_id
            },
            "UpdateExpression": update_expression,
            "ExpressionAttributeValues": expression_values,
            "ExpressionAttributeNames": expression_names  # Always include expression names
        }
            
        status_table.update_item(**update_params)
        logger.info(f"Updated documentation status for {cognito_user_id}: {processed_update_dict}")
    except Exception as e:
        logger.error(f"Error updating documentation status: {e}", exc_info=True)


def load_language_info():
    """
    Load language information from environment variables.
    
    Returns:
        dict: Language information including primary_language and language_category
    """
    import os
    
    # Try to use direct environment variables
    primary_language = os.getenv("PRIMARY_LANGUAGE", "unknown")
    language_category = os.getenv("LANGUAGE_CATEGORY", "unknown")
    
    logger.info(f"Using language information: {primary_language} (category: {language_category})")
    return {
        "primary_language": primary_language,
        "language_category": language_category
    }


class DocumentationWorkflow:
    def __init__(self, repo_description: str = "", batch_token_limit: int = 50000, language_info: dict = None, provider: str = None):
        """
        Initialize the high-level documentation workflow.
        
        This workflow generates comprehensive documentation of the codebase at a high level,
        designed specifically to help AI coding agents understand the project structure,
        architecture, and where to find relevant code for specific tasks.
        
        The documentation includes:
        - Overall codebase purpose and structure
        - File organization and key components
        - Topic-based organization of functionality
        - Component relationships and dependencies
        - Guide for where to look for specific types of code
        - Information about other documentation types (file-level and topic-wise)
        
        Args:
            repo_description: Description of the repository
            batch_token_limit: Token limit for processing batches (reduced to improve memory usage)
            language_info: Optional language information dict. If None, will be loaded from environment
            provider: LLM provider to use (anthropic, openai, google, or None to use default)
        """
        # Set up the LLM and driver
        # Initialize both small and large LLMs for different complexity tasks
        self.small_llm = get_provider_llm(use_large_model=False)
        self.large_llm = get_provider_llm(use_large_model=True)
        from neo4j import GraphDatabase
        from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
        self.driver = GraphDatabase.driver(
            NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
        )

        # Log memory usage at startup
        log_memory_usage("Workflow initialization")

        # Reduced default batch token limit to prevent memory issues
        self.batch_token_limit = batch_token_limit
        self.repo_description = repo_description
        self.timestamp = None
        self.provider = provider
        
        # Set up documentation status tracking
        self.cognito_user_id = os.getenv("COGNITO_USER_ID", "")
        self.doc_status_timestamp = os.getenv("DOC_STATUS_TIMESTAMP")
        self.status_table = None
        
        # Setup DynamoDB for status tracking
        if self.cognito_user_id:
            try:
                # Initialize DynamoDB status table
                dynamodb = boto3.resource('dynamodb')
                self.status_table = dynamodb.Table("docsWorkflowStatus")
                
                # Update status to PROCESSING for overall stage
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'overallDocsStatus': 'PROCESSING'
                })
                logger.info(f"Updated overall documentation status to PROCESSING")
            except Exception as e:
                logger.error(f"Error setting up documentation status tracking: {e}")
                self.status_table = None
        
        # Set language information
        if language_info is None:
            self.language_info = load_language_info()
        else:
            self.language_info = language_info
            
        # Adjust batch token limit for JavaScript if necessary
        if self.language_info.get("language_category") == "javascript":
            # JavaScript often has more modular files, so we might need smaller batches
            logger.info("Adjusting batch token limit for JavaScript")
            self.batch_token_limit = int(batch_token_limit * 0.7)
            
        # Initialize the main documentation generation graph
        self.graph = self._build_graph()
        
        # Initialize the interview graph
        self.interview_graph = self._build_interview_graph()
        
        # Final GC after initialization
        gc.collect()
        log_memory_usage("After workflow initialization")

    def _build_graph(self) -> StateGraph:
        """
        Build the main documentation generation graph.
        """
        from langgraph.checkpoint.memory import MemorySaver

        # Create a checkpoint saver that's safe for Neo4j driver
        memory_saver = DriverSafeMemorySaver()
        
        builder = StateGraph(DocumentationState)
        
        # Add all the nodes with proper typing
        builder.add_node("load_repository_info", memory_monitored(load_repository_info))
        builder.add_node("load_modules", memory_monitored(load_modules))
        
        # Replace batch processing with topological clustering and summarization
        builder.add_node("generate_topological_clusters", memory_monitored(generate_topological_clusters))
        builder.add_node("summarize_code_clusters", memory_monitored(summarize_code_clusters))
        
        # Keep existing nodes for final summary generation and storage
        builder.add_node("generate_final_summary", memory_monitored(generate_final_summary))
        builder.add_node("generate_component_relationships", memory_monitored(generate_component_relationships))
        builder.add_node("enhance_markdown_with_relationships", memory_monitored(enhance_markdown_with_relationships))
        builder.add_node("store_summary", memory_monitored(store_summary))
        builder.add_node("upload_summary_to_s3", memory_monitored(upload_summary_to_s3))

        # Set up edges for the new workflow
        builder.add_edge(START, "load_repository_info")
        builder.add_edge("load_repository_info", "load_modules")
        builder.add_edge("load_modules", "generate_topological_clusters")
        builder.add_edge("generate_topological_clusters", "summarize_code_clusters")
        builder.add_edge("summarize_code_clusters", "generate_final_summary")
        builder.add_edge("generate_final_summary", "generate_component_relationships")
        builder.add_edge("generate_component_relationships", "enhance_markdown_with_relationships")
        builder.add_edge("enhance_markdown_with_relationships", "store_summary")
        builder.add_edge("store_summary", "upload_summary_to_s3")
        builder.add_edge("upload_summary_to_s3", END)

        # Compile with checkpoint configuration
        return builder.compile(checkpointer=memory_saver)

    def _build_interview_graph(self) -> StateGraph:
        """
        Build the interview graph between technical writer and codebase expert.
        """
        from langgraph.checkpoint.memory import MemorySaver

        # Create a checkpoint saver that's safe for Neo4j driver
        memory_saver = DriverSafeMemorySaver()
        
        builder = StateGraph(DocumentationState)
        
        # Add nodes with memory monitoring
        builder.add_node("generate_question", memory_monitored(self._generate_question))
        builder.add_node("answer_question", memory_monitored(self._answer_question))
        builder.add_node("generate_report", memory_monitored(self._generate_interview_report))
        builder.add_node("generate_enhanced_report", memory_monitored(self._generate_enhanced_report))
        
        # Set up edges
        builder.add_edge(START, "generate_question")
        builder.add_edge("generate_question", "answer_question")
        builder.add_edge("generate_report", "generate_enhanced_report")
        builder.add_edge("generate_enhanced_report", END)
        
        # Add conditional edge for interview loop
        builder.add_conditional_edges(
            "answer_question",
            self._should_continue_interview,
            {
                "continue": "generate_question",
                "complete": "generate_report"
            }
        )
        
        # Compile with checkpoint configuration
        return builder.compile(checkpointer=memory_saver)

    def run(self) -> dict:
        """
        Run the high-level documentation workflow.
        Uses LangGraph's proper checkpoint and state management 
        to ensure robustness during long-running processes.
        
        Returns:
            The final state containing all documentation products
        """
        # Log starting memory usage
        log_memory_usage("At workflow start")
        gc.collect()
        
        self.timestamp = datetime.now().isoformat()
        
        # Create a thread ID for this specific run
        run_id = f"hi_docs_{self.timestamp.replace(':', '-')}"
        
        # Create a configurable object for checkpoint management
        config = {"configurable": {"thread_id": run_id}}
        
        # Initialize the base state with required values
        initial_state: DocumentationState = {
            "neo4j_uri": os.getenv("NEO4J_URI", ""),
            "neo4j_username": os.getenv("NEO4J_USER", ""),
            "neo4j_password": os.getenv("NEO4J_PASSWORD", ""),
            "llm": self.small_llm,
            "batch_token_limit": self.batch_token_limit,
            "repo_description": self.repo_description,
            "timestamp": self.timestamp,
            "language_info": self.language_info,
            "modules": [],
            "batches": [],
            "batch_summaries": [],
            "clusters": [],
            "total_clusters": 0,
            "total_subclusters": 0,
            "global_summary": "",
            "final_summary": "",
            "repo_info": {},
            "messages": [],
            "current_topic": "",
            "current_files": [],
            "identified_topics": [],
            "component_relationships": [],
            "component_relationships_text": "",
            "enhanced_markdown": "",
            "interview_messages": [],
            "interview_question_count": 0,
            "interview_report": "",
            "enhanced_report": "",
            "clarification_questions": [],
            "current_question_index": 0,
            "structured_summary": {},
            "topics_subtopics_json": {},
            "output_dir": "output",
            "topics_file_path": "",
            "summary_file_path": "",
            "enhanced_file_path": "",
            "s3_bucket": "",
            "s3_topics_key": "",
            "s3_summary_key": "",
            "s3_enhanced_key": "",
            # LangGraph will automatically handle the RemainingSteps field
            # when we use the @managed decorator or when it's in TypedDict
        }

        # Log language information
        logger.info(f"Starting documentation workflow for {self.language_info.get('primary_language')} codebase")
        
        # For JavaScript, add specific guidance
        if self.language_info.get("language_category") == "javascript":
            initial_state["messages"].append({
                "role": "system", 
                "content": "This is a JavaScript/TypeScript codebase. Pay special attention to module exports/imports, "
                          "component structures, and framework patterns. Remember that JavaScript/TypeScript projects "
                          "tend to have more modular file structures and may use various module systems."
            })

        try:
            # Run the main documentation workflow with proper error handling
            logger.info("Running main documentation workflow...")
            
            try:
                # Force garbage collection before major operation
                gc.collect()
                log_memory_usage("Before main workflow")
                
                # Use MemorySaver for reliable checkpointing
                memory_saver = DriverSafeMemorySaver()
                self.graph = StateGraph(DocumentationState)
                
                # Add all the nodes with proper typing
                self.graph.add_node("load_repository_info", memory_monitored(load_repository_info))
                self.graph.add_node("load_modules", memory_monitored(load_modules))
                
                # Replace batch processing with topological clustering and summarization
                self.graph.add_node("generate_topological_clusters", memory_monitored(generate_topological_clusters))
                self.graph.add_node("summarize_code_clusters", memory_monitored(summarize_code_clusters))
                
                # Keep existing nodes for final summary generation and storage
                self.graph.add_node("generate_final_summary", memory_monitored(generate_final_summary))
                self.graph.add_node("generate_component_relationships", memory_monitored(generate_component_relationships))
                self.graph.add_node("enhance_markdown_with_relationships", memory_monitored(enhance_markdown_with_relationships))
                self.graph.add_node("store_summary", memory_monitored(store_summary))
                self.graph.add_node("upload_summary_to_s3", memory_monitored(upload_summary_to_s3))

                # Set up edges for the new workflow
                self.graph.add_edge(START, "load_repository_info")
                self.graph.add_edge("load_repository_info", "load_modules")
                self.graph.add_edge("load_modules", "generate_topological_clusters")
                self.graph.add_edge("generate_topological_clusters", "summarize_code_clusters")
                self.graph.add_edge("summarize_code_clusters", "generate_final_summary")
                self.graph.add_edge("generate_final_summary", "generate_component_relationships")
                self.graph.add_edge("generate_component_relationships", "enhance_markdown_with_relationships")
                self.graph.add_edge("enhance_markdown_with_relationships", "store_summary")
                self.graph.add_edge("store_summary", "upload_summary_to_s3")
                self.graph.add_edge("upload_summary_to_s3", END)
                
                # Compile with checkpoint configuration
                compiled_graph = self.graph.compile(checkpointer=memory_saver)
                
                # Run the workflow
                final_state = compiled_graph.invoke(initial_state, config)
                logger.info("Main documentation workflow completed successfully!")
                
                # Trim large content fields that are no longer needed
                final_state = trim_large_content(final_state)
                gc.collect()
                log_memory_usage("After main workflow")
                
            except Exception as e:
                logger.error(f"Error during main documentation workflow: {e}", exc_info=True)
                
                # Try to recover the last valid state
                try:
                    memory_saver = DriverSafeMemorySaver()
                    compiled_graph = self.graph.compile(checkpointer=memory_saver)
                    last_state = compiled_graph.get_state(config)
                    if last_state and last_state.values:
                        logger.info("Recovered last valid state from checkpoint")
                        final_state = last_state.values
                        # Trim large content fields that are no longer needed
                        final_state = trim_large_content(final_state)
                    else:
                        logger.error("Could not recover state from checkpoint")
                        final_state = initial_state
                except Exception as recovery_error:
                    logger.error(f"Error recovering state: {recovery_error}")
                
                # Update status to FAILED
                if self.status_table and self.cognito_user_id:
                    update_doc_status(self.status_table, self.cognito_user_id, {
                        'overallDocsStatus': 'FAILED',
                        'error_message': f'Error during documentation workflow: {str(e)}'
                    })
                    
                # If we couldn't generate documentation, return early
                if not final_state.get("final_summary"):
                    # Make sure no drivers are in the state
                    final_clean_state = clean_neo4j_drivers(final_state)
                    return final_clean_state
            
            # Create a separate thread ID for the interview process
            interview_id = f"{run_id}_interview"
            interview_config = {"configurable": {"thread_id": interview_id}}
            
            # Now, run the interview workflow with its own checkpoint
            logger.info("Starting interview process...")
            
            try:
                # Force garbage collection before interview stage
                gc.collect()
                log_memory_usage("Before interview process")
                
                # Setup interview graph with memory saver
                memory_saver = DriverSafeMemorySaver()
                self.interview_graph = StateGraph(DocumentationState)
                
                # Add nodes with memory monitoring
                self.interview_graph.add_node("generate_question", memory_monitored(self._generate_question))
                self.interview_graph.add_node("answer_question", memory_monitored(self._answer_question))
                self.interview_graph.add_node("generate_report", memory_monitored(self._generate_interview_report))
                self.interview_graph.add_node("generate_enhanced_report", memory_monitored(self._generate_enhanced_report))
                
                # Set up edges
                self.interview_graph.add_edge(START, "generate_question")
                self.interview_graph.add_edge("generate_question", "answer_question")
                self.interview_graph.add_edge("generate_report", "generate_enhanced_report")
                self.interview_graph.add_edge("generate_enhanced_report", END)
                
                # Add conditional edge for interview loop
                self.interview_graph.add_conditional_edges(
                    "answer_question",
                    self._should_continue_interview,
                    {
                        "continue": "generate_question",
                        "complete": "generate_report"
                    }
                )
                
                # Compile with checkpoint configuration
                compiled_interview_graph = self.interview_graph.compile(checkpointer=memory_saver)
                
                # Clean the final state before interview, removing large text fields no longer needed
                clean_final_state = trim_large_content(clean_neo4j_drivers(final_state))
                gc.collect()
                
                # Run interview process
                interview_state = compiled_interview_graph.invoke(clean_final_state, interview_config)
                logger.info("Interview process completed successfully!")
                log_memory_usage("After interview process")
                
                final_state = interview_state
                
            except Exception as e:
                logger.error(f"Error during interview process: {e}", exc_info=True)
                
                # Try to recover the last valid interview state
                try:
                    memory_saver = DriverSafeMemorySaver()
                    compiled_interview_graph = self.interview_graph.compile(checkpointer=memory_saver)
                    last_interview_state = compiled_interview_graph.get_state(interview_config)
                    if last_interview_state and last_interview_state.values:
                        logger.info("Recovered last valid interview state from checkpoint")
                        # Only update specific interview-related fields to preserve main documentation
                        for key in ["interview_report", "enhanced_report", "clarification_questions"]:
                            if key in last_interview_state.values:
                                final_state[key] = last_interview_state.values[key]
                except Exception as recovery_error:
                    logger.error(f"Error recovering interview state: {recovery_error}")
            
            # Free up memory
            gc.collect()
            log_memory_usage("Before saving enhanced report")
            
            # Save the enhanced report
            try:
                if final_state and "enhanced_report" in final_state and final_state["enhanced_report"]:
                    # Update the enhanced_markdown to use the enhanced report
                    final_state["enhanced_markdown"] = final_state["enhanced_report"]
                    
                    # Call save_overall_documentation with the updated state
                    save_overall_documentation(final_state)
                    logger.info("Saved enhanced report as overall documentation")
                elif final_state and "final_summary" in final_state and final_state["final_summary"]:
                    # Fallback to final_summary if enhanced_report is not available
                    final_state["enhanced_markdown"] = final_state["final_summary"]
                    
                    # Call save_overall_documentation with the updated state
                    save_overall_documentation(final_state)
                    logger.info("Saved final summary as overall documentation (fallback)")
                else:
                    # Create a minimal fallback documentation if nothing else is available
                    repo_info = final_state.get("repo_info", {})
                    repo_name = repo_info.get("name", "Unknown Repository")
                    repo_desc = final_state.get("repo_description", "")
                    
                    fallback_doc = f"""# {repo_name} Documentation
                    
This is an automatically generated documentation for the {repo_name} codebase.

## Overview
{repo_desc}

## Repository Information
{json.dumps(repo_info, indent=2)}

## Documentation Note
The automated documentation process encountered issues and could only generate limited information.
Please refer to the repository code for more details.
"""
                    
                    final_state["enhanced_markdown"] = fallback_doc
                    final_state["final_summary"] = fallback_doc
                    
                    # Call save_overall_documentation with the fallback
                    save_overall_documentation(final_state)
                    logger.info("Saved fallback documentation")
            except Exception as e:
                logger.error(f"Error saving enhanced report: {e}")
            
            # Update status to COMPLETED for overall stage
            if self.status_table and self.cognito_user_id:
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'overallDocsStatus': 'COMPLETED'
                })
                logger.info("Updated overall documentation status to COMPLETED")
            
            # Free memory before triggering next stage
            gc.collect()
            log_memory_usage("Before triggering topicwise documentation")
            
            # Trigger topicwise documentation workflow after overall is complete
            try:
                trigger_topicwise_documentation(
                    repo_name=os.getenv("REPO_NAME", ""),
                    repo_owner=os.getenv("REPO_OWNER", ""),
                    provider=self.provider
                )
                logger.info("Triggered topicwise documentation workflow")
            except Exception as e:
                logger.error(f"Error triggering topicwise documentation: {e}")
                
                # Update error status but don't change overall status (it was still completed)
                if self.status_table and self.cognito_user_id:
                    update_doc_status(self.status_table, self.cognito_user_id, {
                        'error_message': f"Error triggering topicwise documentation: {str(e)}"
                    })
            
            # Make sure the state is clean before returning and trim any remaining large content
            final_clean_state = trim_large_content(clean_neo4j_drivers(final_state))
            
            # Final garbage collection
            gc.collect()
            log_memory_usage("At workflow completion")
            
            return final_clean_state
            
        except Exception as e:
            import traceback
            logger.error(f"Critical error during documentation workflow: {str(e)}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            # Update status to FAILED
            if self.status_table and self.cognito_user_id:
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'overallDocsStatus': 'FAILED',
                    'error_message': f"Critical error during documentation workflow: {str(e)}"
                })
                logger.info("Updated overall documentation status to FAILED")
            
            # Make sure initial state is clean before returning
            clean_initial_state = clean_neo4j_drivers(initial_state)
            return clean_initial_state

    def close(self):
        """Close the Neo4j driver connection."""
        if hasattr(self, 'driver') and self.driver:
            try:
                self.driver.close()
                logger.info("Neo4j driver connection closed successfully")
            except Exception as e:
                logger.error(f"Error closing Neo4j driver: {e}")
        
        # Force garbage collection when closing
        gc.collect()


def trigger_topicwise_documentation(repo_name, repo_owner, provider=None):
    """
    Trigger the topicwise documentation Fargate task.
    
    Args:
        repo_name: Name of the repository
        repo_owner: Owner of the repository
        provider: LLM provider to use
    """
    logger.info("Triggering topicwise documentation Fargate task")
    
    # Get cognito user ID for status tracking
    cognito_user_id = os.getenv("COGNITO_USER_ID", "")
    
    ecs_client = boto3.client('ecs')
    try:
        # Setup environment variables for the Fargate task
        env_vars = [
            {'name': 'REPO_NAME', 'value': str(repo_name)},
            {'name': 'REPO_OWNER', 'value': str(repo_owner)},
            {'name': 'PROVIDER', 'value': str(provider) if provider else ""},
            {'name': 'NEO4J_URI', 'value': os.getenv("NEO4J_URI", "")},
            {'name': 'NEO4J_USER', 'value': os.getenv("NEO4J_USER", "")},
            {'name': 'NEO4J_PASSWORD', 'value': os.getenv("NEO4J_PASSWORD", "")},
            {'name': 'OPENAI_API_KEY', 'value': os.getenv("OPENAI_API_KEY", "")},
            {'name': 'ANTHROPIC_API_KEY', 'value': os.getenv("ANTHROPIC_API_KEY", "")},
            {'name': 'GOOGLE_API_KEY', 'value': os.getenv("GOOGLE_API_KEY", "")},
            {'name': 'PINECONE_API_KEY', 'value': os.getenv("PINECONE_API_KEY", "")},
            {'name': 'PINECONE_ENV', 'value': os.getenv("PINECONE_ENV", "")},
            {'name': 'PINECONE_INDEX', 'value': os.getenv("PINECONE_INDEX", "")},
            {'name': 'S3_BUCKET_NAME', 'value': os.getenv("S3_BUCKET_NAME", "")},
            {'name': 'COGNITO_USER_ID', 'value': cognito_user_id}
        ]
            
        # Add provider if it's specified
        if provider:
            env_vars.append({'name': 'PROVIDER', 'value': provider})
            
        # Trigger the task without needing to capture its output
        ecs_client.run_task(
            cluster='topicwise_documentation-cluster',
            launchType='FARGATE',
            taskDefinition='topicwise_documentation:4',
            count=1,
            overrides={
                'containerOverrides': [
                    {
                        'name': 'topicwise_documentation',
                        'environment': env_vars
                    }
                ]
            },
            networkConfiguration={
                'awsvpcConfiguration': {
                    'subnets': ['subnet-05cd1403c6634fc9b'],
                    'securityGroups': ['sg-0a6053ef4e73fef20'],
                    'assignPublicIp': 'ENABLED'
                }
            }
        )
        logger.info("Topicwise documentation Fargate task triggered successfully.")
        
        # Update topicAndSubtopicStatus to PROCESSING if status tracking is enabled
        if cognito_user_id:
            try:
                # Initialize DynamoDB status table
                dynamodb = boto3.resource('dynamodb')
                status_table = dynamodb.Table("docsWorkflowStatus")
                
                # Update status to PROCESSING for topic&subtopic stage
                update_doc_status(status_table, cognito_user_id, {
                    'topicAndSubtopicStatus': 'PROCESSING'
                })
                logger.info("Updated topic & subtopic documentation status to PROCESSING")
            except Exception as e:
                logger.error(f"Error updating topic & subtopic status: {e}")
    except Exception as task_error:
        logger.error("Error triggering topicwise documentation Fargate task: %s", task_error, exc_info=True)


def store_summary(state: DocumentationState) -> DocumentationState:
    """Store the summary in Neo4j and also locally as JSON."""
    try:
        # Safely access driver from state
        driver = None
        if isinstance(state, dict) and "driver" in state:
            driver = state["driver"]
        
        if not driver:
            logger.warning("Neo4j driver not found in state - skipping Neo4j storage")
        else:
            # Get values from state with defensive programming
            final_summary_text = ""
            enhanced_markdown = ""
            try:
                final_summary_text = state.get("final_summary", "")
                enhanced_markdown = state.get("enhanced_markdown", "")
            except Exception as e:
                logger.error(f"Error accessing state values: {e}")
            
            # Store in Neo4j
            try:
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

        # Store locally as JSON
        try:
            import json
            import os
            
            # Ensure directory exists
            os.makedirs("outputs", exist_ok=True)
            
            # Get values with defensive programming
            markdown = ""
            timestamp = ""
            component_text = ""
            repo_info = {}
            
            if isinstance(state, dict):
                markdown = state.get("enhanced_markdown", state.get("final_summary", ""))
                timestamp = state.get("timestamp", "")
                component_text = state.get("component_relationships_text", "")
                
                # Safely get repo_info, ensuring it's a dictionary
                repo_info_val = state.get("repo_info", {})
                if isinstance(repo_info_val, dict):
                    repo_info = repo_info_val
                else:
                    logger.warning(f"repo_info is not a dictionary but {type(repo_info_val).__name__}")
                    repo_info = {}
            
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
            
        # Save overall documentation in MDC and MD formats
        try:
            # Call the function to generate and save overall documentation
            save_overall_documentation(state)
        except Exception as e:
            logger.error(f"Error saving overall documentation: {e}")
    
    except Exception as e:
        logger.error(f"Unexpected error in store_summary: {e}", exc_info=True)
        
    # Always return the state, even if there were errors
    return state

def save_overall_documentation(state: DocumentationState):
    """
    Generate and save overall documentation in both MDC and MD formats.
    Also saves the topics/subtopics JSON for use in other documentation processes.
    
    MDC format (for AI tools): repo_owner/repo_name/.cursor/rules/overall/overall_documentation.mdc
    MD format (for humans): repo_owner/repo_name/.human/rules/overall/overall_documentation.md
    """
    import os
    import boto3
    import json
    
    # Get repository information
    repo_owner = os.getenv("REPO_OWNER", "")
    repo_name = os.getenv("REPO_NAME", "")
    repo_description = os.getenv("REPO_DESCRIPTION", "")
    cognito_user_id = os.getenv("COGNITO_USER_ID", "")
    
    if not repo_owner or not repo_name:
        logger.warning("REPO_OWNER or REPO_NAME not set, cannot save overall documentation")
        return
    
    # Get the summary content
    markdown_content = ""
    interview_report = ""
    enhanced_report = ""
    structured_summary = None
    
    try:
        if isinstance(state, dict):
            markdown_content = state.get("enhanced_markdown", state.get("final_summary", ""))
            interview_report = state.get("interview_report", "")
            enhanced_report = state.get("enhanced_report", "")
            structured_summary = state.get("topics_subtopics_json", state.get("structured_summary"))
        else:
            logger.error(f"State is not a dictionary but {type(state).__name__}")
            markdown_content = "Documentation content not available"
            interview_report = ""
            enhanced_report = ""
    except Exception as e:
        logger.error(f"Error retrieving markdown content: {e}")
        markdown_content = "Documentation content not available"
        interview_report = ""
        enhanced_report = ""
    
    if not markdown_content:
        logger.warning("No content available for overall documentation")
        return
    
    try:
        # Add information about filewise and topicwise documentation to the MDC content
        mdc_content_additional = f"""
## Documentation Resources Guide

This codebase has documentation at multiple levels. You should proactively use this documentation whenever working with code in this repository:

### File-Level Documentation
Whenever working with or explaining specific files, ALWAYS check the file documentation at:
`.cursor/rules/module/{{file_path}}.mdc`

Use this documentation for:
- Understanding any file you're modifying or explaining
- Implementing changes to existing files
- Creating new files that interact with existing ones
- Answering questions about implementation details
- Checking code patterns and conventions

### Component-Level Documentation
Whenever working with features or functional areas, ALWAYS check the component documentation at:
`.cursor/rules/component/{{topic_name}}/{{subtopic_name}}.mdc`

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
        
        # Create the MDC content with header and additional documentation info
        mdc_content = f"""---
description: {repo_description}
globs: 
alwaysApply: true
---

{mdc_content_additional}
{markdown_content}
"""
        
        # Paths for MDC and MD files
        mdc_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/overall/overall_documentation.mdc"
        md_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/overall/overall_documentation.md"
        
        # Initialize S3 client
        s3_client = boto3.client('s3')
        bucket = os.getenv("S3_BUCKET_NAME", "")
        
        if not bucket:
            logger.warning("S3_BUCKET_NAME not set, cannot upload overall documentation")
            return
        
        # Upload MDC file
        s3_client.put_object(
            Bucket=bucket,
            Key=mdc_path,
            Body=mdc_content.encode('utf-8'),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded overall documentation in MDC format to S3: {mdc_path}")
        
        # Upload MD file without the additional info - keep it clean for humans
        s3_client.put_object(
            Bucket=bucket,
            Key=md_path,
            Body=markdown_content.encode('utf-8'),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded overall documentation in MD format to S3: {md_path}")
        
        # Save the topics/subtopics JSON
        json_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/overall/nested_topics_summary.json"
        
        # If we have a structured summary, use it directly
        if structured_summary:
            try:
                s3_client.put_object(
                    Bucket=bucket,
                    Key=json_path,
                    Body=json.dumps(structured_summary, indent=2).encode("utf-8"),
                    ContentType="application/json"
                )
                logger.info(f"Uploaded nested_topics_summary.json from structured summary: s3://{bucket}/{json_path}")
            except Exception as e:
                logger.error(f"Error uploading structured summary JSON: {e}")
        else:
            # If no structured summary, generate one from the enhanced report
            try:
                # Import helper function
                from codegraph.hi_docs.helpers import parse_final_summary
                
                # Generate the structured summary based on the enhanced report
                if enhanced_report:
                    # Parse the enhanced report to extract topics, connections, and overall summary
                    structured_summary = parse_final_summary(enhanced_report)
                    
                    # Add additional information
                    if "codebase_documentation" in structured_summary:
                        structured_summary["interview_report"] = interview_report
                        structured_summary["enhanced_documentation"] = enhanced_report
                        
                        # Add metadata
                        metadata = {
                            "repository": {
                                "name": repo_name,
                                "owner": repo_owner,
                                "description": repo_description
                            },
                            "generated_at": datetime.now().isoformat(),
                            "interview_completed_at": datetime.now().isoformat(),
                            "has_interview": True
                        }
                        structured_summary["metadata"] = metadata
                        
                        # Get identified_topics from state if available
                        if isinstance(state, dict) and "identified_topics" in state:
                            # If we couldn't extract topics from the enhanced report, use the ones from state
                            if not structured_summary["codebase_documentation"].get("topics"):
                                structured_summary["codebase_documentation"]["topics"] = state["identified_topics"]
                                logger.info("Used topics from state as fallback")
                        
                        # Get component_relationships from state if available
                        if isinstance(state, dict) and "component_relationships_text" in state:
                            structured_summary["component_relationships"] = state["component_relationships_text"]
                        
                        # Upload the JSON
                        s3_client.put_object(
                            Bucket=bucket,
                            Key=json_path,
                            Body=json.dumps(structured_summary, indent=2).encode("utf-8"),
                            ContentType="application/json"
                        )
                        logger.info(f"Generated and uploaded nested_topics_summary.json with interview results: s3://{bucket}/{json_path}")
                    else:
                        logger.warning("Could not extract codebase_documentation structure from enhanced report")
                else:
                    logger.warning("No enhanced report available for generating nested_topics_summary.json")
            except Exception as e:
                logger.error(f"Error generating and uploading nested_topics_summary.json: {e}", exc_info=True)
        
    except Exception as e:
        logger.error(f"Error saving overall documentation: {e}", exc_info=True)


def extract_clarification_questions(final_summary):
    # ... existing code ...
    
    # Fallback: If no questions found with bullets/numbers, try to find any sentences ending with question marks
    if not questions:
        question_pattern = r'([^.!?]+\?\s*)'
        possible_questions = re.findall(question_pattern, questions_text)
        questions = [q.strip() for q in possible_questions if len(q.strip()) > 10]
    
    return questions


if __name__ == "__main__":
    # Load environment variables
    load_dotenv()
    
    # Get environment variables
    repo_name = os.getenv("REPO_NAME", "")
    repo_owner = os.getenv("REPO_OWNER", "")
    repo_description = os.getenv("REPO_DESCRIPTION", "")
    provider = os.getenv("PROVIDER")
    
    if not repo_name or not repo_owner:
        logger.error("REPO_NAME and REPO_OWNER environment variables must be set")
        exit(1)
    
    logger.info("=== Starting High-Level Documentation Generation ===")
    logger.info(f"Repository: {repo_owner}/{repo_name}")
    if provider:
        logger.info(f"Using LLM provider: {provider}")
    
    # Create and run the documentation workflow
    workflow = None
    try:
        workflow = DocumentationWorkflow(repo_description=repo_description, provider=provider)
        
        # Print debug info about the workflow
        logger.info("DocumentationWorkflow initialized")
        
        # Run the workflow with comprehensive error handling
        try:
            final_state = workflow.run()
            logger.info("Documentation workflow completed successfully!")
            
            # Validate final state
            if isinstance(final_state, dict):
                # Log success indicators
                if "final_summary" in final_state and final_state["final_summary"]:
                    logger.info("Final summary generated successfully")
                if "enhanced_markdown" in final_state and final_state["enhanced_markdown"]:
                    logger.info("Enhanced markdown generated successfully")
                if "component_relationships_text" in final_state and final_state["component_relationships_text"]:
                    logger.info("Component relationships generated successfully")
                
                # Check for repo_info format
                if "repo_info" in final_state:
                    repo_info = final_state["repo_info"]
                    if not isinstance(repo_info, dict):
                        logger.warning(f"repo_info is not a dictionary but {type(repo_info).__name__}")
            else:
                logger.warning(f"Final state is not a dictionary but {type(final_state).__name__}")
            
            # After high-level documentation is complete, trigger topicwise documentation
            trigger_topicwise_documentation(repo_name, repo_owner, provider)
        except Exception as e:
            import traceback
            logger.error(f"Critical error during documentation workflow: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            print(f"Error during documentation workflow: {e}")
    except Exception as e:
        logger.error(f"Error initializing documentation workflow: {e}")
        print(f"Error initializing documentation workflow: {e}")
    finally:
        # Make sure to close the Neo4j connection
        if workflow:
            try:
                workflow.close()
                logger.info("Neo4j connection closed")
            except Exception as e:
                logger.error(f"Error closing Neo4j connection: {e}")
    
    logger.info("=== Documentation Generation Process Completed ===")
