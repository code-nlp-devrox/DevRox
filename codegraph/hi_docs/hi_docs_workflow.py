import logging
from datetime import datetime
import os
import json
import gc
import boto3
from langgraph.graph import StateGraph, START, END
from codegraph.codegraph.config import get_provider_llm
from dotenv import load_dotenv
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
    categorize_summaries,
)
from .clustering_nodes import (
    generate_topological_clusters,
    summarize_code_clusters,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

def log_memory_usage(label="Current"):
    """Log current memory usage"""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / (1024 * 1024)  # Convert to MB
        logger.info(f"MEMORY: {label} - {memory_mb:.2f} MB")
    except Exception as e:
        logger.error(f"Error logging memory usage: {e}")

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

def update_doc_status(cognito_user_id: str, update_dict: dict):
    """Generic status updater used by multiple workflows to keep DynamoDB record in sync.

    Args:
        cognito_user_id: The user identifier (partition key).
        update_dict: Dictionary of attribute names → values to set. Each call automatically
                     updates the `updatedAt` timestamp as well.
    """
    if not cognito_user_id or not isinstance(cognito_user_id, str):
        logger.warning("update_doc_status called with empty/invalid cognito_user_id")
        return

    try:
        dynamodb = boto3.resource('dynamodb')
        status_table = dynamodb.Table("docsWorkflowStatus")

        # Always add updatedAt timestamp
        update_dict = update_dict.copy()
        update_dict['updatedAt'] = datetime.utcnow().isoformat() + 'Z'

        # Build UpdateExpression
        update_expression_parts = []
        expr_attr_values = {}
        expr_attr_names = {}

        for k, v in update_dict.items():
            safe_key = k
            # # and . not allowed directly in expression names
            if any(c in k for c in ['.', '#']):
                placeholder = f"#{k.replace('.', '_').replace('#', '_')}"
                expr_attr_names[placeholder] = k
                safe_key = placeholder
            update_expression_parts.append(f"{safe_key} = :{k}")
            expr_attr_values[f":{k}"] = v

        update_expression = "SET " + ", ".join(update_expression_parts)

        update_params = {
            "Key": {"COGNITO_USER_ID": cognito_user_id},
            "UpdateExpression": update_expression,
            "ExpressionAttributeValues": expr_attr_values,
        }
        if expr_attr_names:
            update_params["ExpressionAttributeNames"] = expr_attr_names

        status_table.update_item(**update_params)
        logger.info(f"Updated documentation status for {cognito_user_id}: {update_dict}")
    except Exception as e:
        logger.error(f"Error updating documentation status: {e}", exc_info=True)

def load_language_info():
    """Load language information from environment variables"""
    primary_language = os.getenv("PRIMARY_LANGUAGE", "unknown")
    language_category = os.getenv("LANGUAGE_CATEGORY", "unknown")
    
    logger.info(f"Using language information: {primary_language} (category: {language_category})")
    return {
        "primary_language": primary_language,
        "language_category": language_category
    }

class DocumentationWorkflow:
    def __init__(self, repo_description: str = "", provider: str = None):
        """
        Initialize the high-level documentation workflow.
        
        Args:
            repo_description: Description of the repository
            provider: LLM provider to use (anthropic, openai, google, or None to use default)
        """
        # ----------------------------------------------------------------------------------
        # Determine which provider to use and make it globally available for get_provider_llm
        # ----------------------------------------------------------------------------------
        # Priority order:
        #   1. Explicit `provider` argument
        #   2. Existing PROVIDER env var
        #   3. DEFAULT_LLM_PROVIDER env var
        #   4. Fallback to "anthropic"
        #
        # We set os.environ["PROVIDER"] early so that any subsequent calls to
        # get_provider_llm() within this process will pick up the correct value.
        # ----------------------------------------------------------------------------------
        self.provider = (provider or os.getenv("PROVIDER") or os.getenv("DEFAULT_LLM_PROVIDER", "anthropic")).lower()

        # Persist choice to environment for downstream utility functions
        os.environ["PROVIDER"] = self.provider

        logger.info(f"Using '{self.provider}' provider for documentation workflow")

        # ------------------------------------------------------------------
        # Initialize LLMs
        # ------------------------------------------------------------------
        # We still create both variants, but for this workflow we want to use
        # the *large* model for every step (clustering, categorization, final
        # summary, etc.).  Therefore we simply alias `small_llm` to point to
        # the same large-model instance so that any node that relies on the
        # "small" LLM transparently receives the larger context window.

        self.large_llm = get_provider_llm(use_large_model=True)
        self.small_llm = self.large_llm  # <-- force large model everywhere

        logger.info("Initialized large LLM (used for all workflow steps)")
        
        # Get Neo4j connection parameters
        from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
        self.neo4j_uri = NEO4J_URI
        self.neo4j_user = NEO4J_USER
        self.neo4j_password = NEO4J_PASSWORD

        # Log memory usage at startup
        log_memory_usage("Workflow initialization")
        
        # Get REPO_DESCRIPTION from environment if not provided
        if not repo_description:
            repo_description = os.getenv("REPO_DESCRIPTION", "")
        
        self.repo_description = repo_description
        self.timestamp = datetime.utcnow().isoformat()
        
        # Set up user tracking
        self.cognito_user_id = os.getenv("COGNITO_USER_ID", "")
        
        # Set language information
        self.language_info = load_language_info()
        
        # Store cluster summaries directly in the object
        self.cluster_summaries = []
        
        # Initialize the graph
        self.graph = self._build_graph()
        
        # Final GC after initialization
        gc.collect()
        log_memory_usage("After workflow initialization")

    def _build_graph(self) -> StateGraph:
        """Build the main documentation generation graph"""
        from langgraph.checkpoint.memory import MemorySaver

        # Create a checkpoint saver without unsupported parameters
        memory_saver = MemorySaver()
        
        builder = StateGraph(DocumentationState)

        # Add all the nodes
        builder.add_node("load_repository_info", memory_monitored(load_repository_info))
        builder.add_node("load_modules", memory_monitored(load_modules))
        builder.add_node("generate_topological_clusters", memory_monitored(generate_topological_clusters))
        builder.add_node("summarize_code_clusters", memory_monitored(summarize_code_clusters))
        builder.add_node("categorize_summaries", memory_monitored(categorize_summaries))
        
        # Create a wrapper for generate_final_summary that uses the large LLM
        def generate_final_summary_with_large_llm(state):
            # Ensure cluster_summaries are available
            if not state.get("cluster_summaries") and hasattr(self, "cluster_summaries") and self.cluster_summaries:
                state["cluster_summaries"] = self.cluster_summaries
                logger.info(f"Restored {len(self.cluster_summaries)} cluster summaries from workflow object")
                
            # Save the original LLM
            original_llm = state.get("llm")
            # Replace with large LLM for final summary generation
            state["llm"] = self.large_llm
            logger.info("Using large LLM for final documentation generation")
            # Generate final summary
            state = generate_final_summary(state)
            # Restore original LLM if needed for later steps
            state["llm"] = original_llm
            return state
            
        # Use the wrapper for final summary generation
        builder.add_node("generate_final_summary", memory_monitored(generate_final_summary_with_large_llm))
        builder.add_node("generate_component_relationships", memory_monitored(generate_component_relationships))
        builder.add_node("enhance_markdown_with_relationships", memory_monitored(enhance_markdown_with_relationships))
        builder.add_node("store_summary", memory_monitored(store_summary))
        builder.add_node("upload_summary_to_s3", memory_monitored(upload_summary_to_s3))

        # Set up edges for the workflow
        builder.add_edge(START, "load_repository_info")
        builder.add_edge("load_repository_info", "load_modules")
        builder.add_edge("load_modules", "generate_topological_clusters")
        builder.add_edge("generate_topological_clusters", "summarize_code_clusters")
        builder.add_edge("summarize_code_clusters", "categorize_summaries")
        builder.add_edge("categorize_summaries", "generate_final_summary")
        builder.add_edge("generate_final_summary", "generate_component_relationships")
        builder.add_edge("generate_component_relationships", "enhance_markdown_with_relationships")
        builder.add_edge("enhance_markdown_with_relationships", "store_summary")
        builder.add_edge("store_summary", "upload_summary_to_s3")
        builder.add_edge("upload_summary_to_s3", END)

        # Compile with checkpoint configuration
        return builder.compile(checkpointer=memory_saver)

    def run(self) -> dict:
        """
        Run the high-level documentation workflow.
            
        Returns:
            The final state containing all documentation products
        """
        # Log starting memory usage
        log_memory_usage("At workflow start")
        gc.collect()
        
        # Create a thread ID for this specific run
        run_id = f"hi_docs_{self.timestamp.replace(':', '-')}"
        
        # Create a configurable object for checkpoint management
        config = {
            "configurable": {
                "thread_id": run_id,
                # Removing potentially unsupported parameters
            }
        }
        
        # Update status to processing
        if self.cognito_user_id:
            update_doc_status(self.cognito_user_id, {
                'docGenJobStatus': 'PROCESSING',
                'overallDocsStatus': 'PROCESSING'
            })
        
        # Initialize the base state with required values
        initial_state = {
            "neo4j_uri": self.neo4j_uri,
            "neo4j_username": self.neo4j_user,
            "neo4j_password": self.neo4j_password,
            "llm": self.large_llm,  # Use large LLM for all operations
            "repo_description": self.repo_description,
            "timestamp": self.timestamp,
            "language_info": self.language_info,
            "modules": [],
            "clusters": [],
            "total_clusters": 0,
            "total_subclusters": 0,
            "final_summary": "",
            "enhanced_markdown": "",
            "repo_info": {},
            "identified_topics": [],
            "component_relationships": [],
            "component_relationships_text": "",
            "structured_summary": {},
            "output_dir": "output",
            "s3_bucket": os.getenv("S3_BUCKET_NAME", ""),
            "error": None,
            # Removing direct reference to self to prevent serialization issues
            "workflow_id": id(self),  # Just store the ID instead of the object
            "cluster_summaries": [],   # Ensure cluster_summaries is initialized
        }

        # Log language information
        logger.info(f"Starting documentation workflow for {self.language_info.get('primary_language')} codebase")
        
        # Clear cluster summaries before each run
        self.cluster_summaries = []
        
        try:
            # We will use a hybrid approach - direct calls for critical functions and LangGraph for the rest
            
            # Step 1: Run critical steps directly to ensure we get summaries
            logger.info("Running critical initial steps directly...")
            state = initial_state
            
            # Load repository info
            state = load_repository_info(state)
            logger.info("Completed repository info loading")
            
            # Load modules
            state = load_modules(state)
            logger.info(f"Loaded {len(state.get('modules', []))} modules")
            
            # Run topological clustering
            state = generate_topological_clusters(state)
            logger.info(f"Generated {state.get('total_clusters', 0)} clusters with {state.get('total_subclusters', 0)} subclusters")
            
            # Run code summarization and capture summaries
            state = summarize_code_clusters(state)
            summaries = state.get("cluster_summaries", [])
            
            if summaries:
                # Store summaries directly in the workflow object
                self.cluster_summaries = summaries.copy()
                logger.info(f"Successfully captured {len(summaries)} cluster summaries")
                
                # Show sample of summaries for verification
                if len(summaries) > 0:
                    first_summary = summaries[0]
                    logger.info(f"First summary ID: {first_summary.get('temp_id')}, Files: {len(first_summary.get('files', []))}")
                else:
                    logger.warning("No cluster summaries were generated - this will cause problems")
            
            # Step 2: Run the rest of the workflow
            try:
                # Run categorization directly
                state = categorize_summaries(state)
                
                # Create a version of state for LangGraph that doesn't have any non-serializable objects
                langgraph_state = {k: v for k, v in state.items() if k != "workflow_id"}
                
                # Check if we have topics
                identified_topics = state.get("identified_topics", [])
                if identified_topics:
                    logger.info(f"Successfully categorized into {len(identified_topics)} topics")
                    topic_names = [topic.get("topic") for topic in identified_topics]
                    logger.info(f"Identified topics: {topic_names}")
                else:
                    logger.warning("No topics were identified from categorization")
                
                # Run the remaining workflow nodes
                logger.info("Running remaining documentation generation steps...")
                
                # Use large LLM for final summary
                state["llm"] = self.large_llm
                state = generate_final_summary(state)
                
                # Make a safe backup of state for S3 upload
                safe_state = state.copy() if isinstance(state, dict) else {}
                # Log state information for debugging
                if isinstance(safe_state, dict):
                    logger.info(f"State after final summary generation has {len(safe_state.keys())} keys")
                    
                state["llm"] = self.large_llm  # Keep using large LLM
                
                # Generate relationships and finalize - ensure state is not None at each step
                if state is not None:
                    state = generate_component_relationships(state)
                else:
                    logger.error("State is None after final summary generation")
                    state = initial_state.copy()
                    state["error"] = "State became None after final summary generation"

                if state is not None:
                    state = enhance_markdown_with_relationships(state)
                else:
                    logger.error("State is None after component relationship generation")
                    state = initial_state.copy()
                    state["error"] = "State became None after component relationship generation"

                if state is not None:
                    state = store_summary(state)
                else:
                    logger.error("State is None after markdown enhancement")
                    state = initial_state.copy()
                    state["error"] = "State became None after markdown enhancement"
                
                # Important: Ensure we have a valid state for S3 upload
                # If state has become None, use our safe backup
                final_state_for_upload = state if state is not None else safe_state
                if final_state_for_upload is None:
                    logger.error("Both state and safe_state are None before S3 upload")
                    final_state_for_upload = initial_state.copy()
                
                # Check if we have content to upload 
                if not final_state_for_upload.get("enhanced_markdown") and not final_state_for_upload.get("final_summary"):
                    logger.warning("No documentation content to upload to S3")
                    
                    # If state was somehow corrupted but we have a safe backup with final_summary, use that
                    if safe_state and safe_state.get("final_summary"):
                        logger.info("Using backup state for S3 upload since it has final_summary")
                        final_state_for_upload = safe_state
                        
                # Upload to S3 - use a completely separate call with its own try/except
                try:
                    # Make a deep copy to ensure we don't lose data
                    upload_state = final_state_for_upload.copy() if isinstance(final_state_for_upload, dict) else {}
                    
                    logger.info(f"Starting upload_summary_to_s3 with {'valid' if upload_state else 'empty'} state")
                    if upload_state.get("final_summary"):
                        logger.info(f"State contains final_summary of length {len(upload_state.get('final_summary', ''))}")
                    
                    final_state = upload_summary_to_s3(upload_state)
                    logger.info("S3 upload completed successfully")
                except Exception as upload_error:
                    logger.error(f"Error during S3 upload: {upload_error}")
                    # If upload fails, still return the current state
                    final_state = final_state_for_upload
                
                logger.info("Documentation workflow completed successfully!")
                
            except Exception as inner_e:
                # If an error occurred in the second part, we'll log it but still return what we have
                logger.error(f"Error in documentation generation phase: {inner_e}")
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
                final_state = state if state is not None else initial_state.copy()
            
            # Update status to completed
            if self.cognito_user_id:
                update_doc_status(self.cognito_user_id, {
                    'docGenJobStatus': 'PROCESSING',  # overall job still in progress
                    'overallDocsStatus': 'COMPLETED'
                })
            
            # Clean up references to reduce memory leaks
            if hasattr(self, 'cluster_summaries'):
                del self.cluster_summaries
            
            # Final garbage collection
            gc.collect()
            log_memory_usage("At workflow completion")
            
            # Remove any large objects from the state before returning
            if isinstance(final_state, dict):
                # Make sure we don't return LLM objects which can't be serialized
                if "llm" in final_state:
                    del final_state["llm"]
                if "large_llm" in final_state:
                    del final_state["large_llm"]
            
            # Always trigger topicwise documentation at the end and continue
            logger.info("Triggering topicwise documentation workflow")
            try:
                self._trigger_topicwise_documentation()
            except Exception as e:
                logger.error(f"Error triggering topicwise documentation: {e}")
            
            return final_state
            
        except Exception as e:
            import traceback
            logger.error(f"Critical error during documentation workflow: {traceback.format_exc()}")
            
            # Update status to failed
            if self.cognito_user_id:
                update_doc_status(self.cognito_user_id, {
                    'docGenJobStatus': 'FAILED',
                    'overallDocsStatus': 'FAILED'
                })
            
            # Clean up references to reduce memory leaks
            if hasattr(self, 'cluster_summaries'):
                del self.cluster_summaries
            
            # Final garbage collection
            gc.collect()
            
            # Try to trigger topicwise documentation even if high-level documentation failed
            logger.info("Triggering topicwise documentation despite failure")
            try:
                self._trigger_topicwise_documentation()
            except Exception as e:
                logger.error(f"Error triggering topicwise documentation: {e}")
            
            return initial_state

    def _trigger_topicwise_documentation(self):
        """Trigger the topicwise documentation Fargate task"""
        logger.info("Triggering topicwise documentation Fargate task")
        
        repo_name = os.getenv("REPO_NAME", "")
        repo_owner = os.getenv("REPO_OWNER", "")
        
        if not repo_name or not repo_owner:
            logger.warning("Missing repository information for topicwise documentation")
            return
        
        try:
            ecs_client = boto3.client('ecs')
            
            # Setup environment variables for the Fargate task
            env_vars = [
                {'name': 'REPO_NAME', 'value': repo_name},
                {'name': 'REPO_OWNER', 'value': repo_owner},
                {'name': 'NEO4J_URI', 'value': self.neo4j_uri or ""},
                {'name': 'NEO4J_USER', 'value': self.neo4j_user or ""},
                {'name': 'NEO4J_PASSWORD', 'value': self.neo4j_password or ""},
                {'name': 'COGNITO_USER_ID', 'value': self.cognito_user_id or ""},
                {'name': 'S3_BUCKET_NAME', 'value': os.getenv("S3_BUCKET_NAME", "")},
                {'name': 'OPENAI_API_KEY', 'value': os.getenv("OPENAI_API_KEY", "")},
                {'name': 'ANTHROPIC_API_KEY', 'value': os.getenv("ANTHROPIC_API_KEY", "")},
                {'name': 'PRIMARY_LANGUAGE', 'value': os.getenv("PRIMARY_LANGUAGE", "")},
                {'name': 'LANGUAGE_CATEGORY', 'value': os.getenv("LANGUAGE_CATEGORY", "")}
            ]
            
            # Add provider if it's specified
            if self.provider:
                env_vars.append({'name': 'PROVIDER', 'value': self.provider})
            
            # Log that we're triggering the task
            logger.info("Triggering topicwise_documentation:4 Fargate task")
            
            # Trigger the task and don't wait for response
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
            
            # Simply log success and continue without processing response
            logger.info("Topicwise documentation Fargate task triggered successfully")
                
        except Exception as task_error:
            logger.error(f"Error triggering topicwise documentation Fargate task: {task_error}")
            # No need for detailed error handling or traceback - just log and continue

    def close(self):
        """Clean up resources"""
        # Force garbage collection when closing
        gc.collect()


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
        
        # Run the workflow
        final_state = workflow.run()
        logger.info("Documentation workflow completed successfully!")
    except Exception as e:
        logger.error(f"Error during documentation workflow: {e}")
    finally:
        # Clean up
        if workflow:
            workflow.close()
    
    logger.info("=== Documentation Generation Process Completed ===")
