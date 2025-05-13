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

def update_doc_status(cognito_user_id, status):
    """Update documentation status in DynamoDB"""
    if not cognito_user_id:
        return
    
    try:
        # Initialize DynamoDB status table
        dynamodb = boto3.resource('dynamodb')
        status_table = dynamodb.Table("docsWorkflowStatus")
        
        # Update the record
        status_table.update_item(
            Key={'COGNITO_USER_ID': cognito_user_id},
            UpdateExpression="SET docGenJobStatus = :status, updatedAt = :time",
            ExpressionAttributeValues={
                ':status': status,
                ':time': datetime.utcnow().isoformat() + 'Z'
            }
        )
        logger.info(f"Updated documentation status for {cognito_user_id}: {status}")
    except Exception as e:
        logger.error(f"Error updating documentation status: {e}")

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
        # Set up both small and large LLMs
        self.small_llm = get_provider_llm(use_large_model=False)
        self.large_llm = get_provider_llm(use_large_model=True)
        
        logger.info(f"Initialized small LLM and large LLM for documentation workflow")
        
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
        self.provider = provider
        
        # Set up user tracking
        self.cognito_user_id = os.getenv("COGNITO_USER_ID", "")
        
        # Set language information
        self.language_info = load_language_info()
        
        # Initialize the graph
        self.graph = self._build_graph()
        
        # Final GC after initialization
        gc.collect()
        log_memory_usage("After workflow initialization")

    def _build_graph(self) -> StateGraph:
        """Build the main documentation generation graph"""
        from langgraph.checkpoint.memory import MemorySaver
        
        # Create a checkpoint saver
        memory_saver = MemorySaver()
        
        builder = StateGraph(DocumentationState)

        # Add all the nodes
        builder.add_node("load_repository_info", memory_monitored(load_repository_info))
        builder.add_node("load_modules", memory_monitored(load_modules))
        builder.add_node("generate_topological_clusters", memory_monitored(generate_topological_clusters))
        builder.add_node("summarize_code_clusters", memory_monitored(summarize_code_clusters))
        
        # Create a wrapper for generate_final_summary that uses the large LLM
        def generate_final_summary_with_large_llm(state):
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
        builder.add_edge("summarize_code_clusters", "generate_final_summary")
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
        config = {"configurable": {"thread_id": run_id}}
        
        # Update status to processing
        if self.cognito_user_id:
            update_doc_status(self.cognito_user_id, "PROCESSING")
        
        # Initialize the base state with required values
        initial_state = {
            "neo4j_uri": self.neo4j_uri,
            "neo4j_username": self.neo4j_user,
            "neo4j_password": self.neo4j_password,
            "llm": self.small_llm,  # Start with small LLM for most operations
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
            "error": None
        }

        # Log language information
        logger.info(f"Starting documentation workflow for {self.language_info.get('primary_language')} codebase")
        
        try:
            # Run the main documentation workflow
            logger.info("Running main documentation workflow...")
            
            # Force garbage collection before major operation
            gc.collect()
            log_memory_usage("Before main workflow")
            
            final_state = self.graph.invoke(initial_state, config)
            logger.info("Main documentation workflow completed successfully!")
            
            # Update status to completed
            if self.cognito_user_id:
                update_doc_status(self.cognito_user_id, "COMPLETED")
            
            # Trigger topicwise documentation after high-level is complete
            try:
                # Check if high-level documentation completed successfully
                if final_state.get("final_summary") and final_state.get("enhanced_markdown"):
                    self._trigger_topicwise_documentation()
            except Exception as e:
                logger.error(f"Error triggering topicwise documentation: {e}")
            
            # Final garbage collection
            gc.collect()
            log_memory_usage("At workflow completion")
            
            return final_state
            
        except Exception as e:
            import traceback
            logger.error(f"Critical error during documentation workflow: {traceback.format_exc()}")
            
            # Update status to failed
            if self.cognito_user_id:
                update_doc_status(self.cognito_user_id, "FAILED")
            
            return initial_state

    def _trigger_topicwise_documentation(self):
        """Trigger the topicwise documentation Fargate task"""
        logger.info("Triggering topicwise documentation Fargate task")
        
        repo_name = os.getenv("REPO_NAME", "")
        repo_owner = os.getenv("REPO_OWNER", "")
        
        if not repo_name or not repo_owner:
            logger.warning("Missing repository information for topicwise documentation")
            return
        
        ecs_client = boto3.client('ecs')
        try:
            # Setup environment variables for the Fargate task
            env_vars = [
                {'name': 'REPO_NAME', 'value': repo_name},
                {'name': 'REPO_OWNER', 'value': repo_owner},
                {'name': 'NEO4J_URI', 'value': self.neo4j_uri},
                {'name': 'NEO4J_USER', 'value': self.neo4j_user},
                {'name': 'NEO4J_PASSWORD', 'value': self.neo4j_password},
                {'name': 'COGNITO_USER_ID', 'value': self.cognito_user_id},
                {'name': 'S3_BUCKET_NAME', 'value': os.getenv("S3_BUCKET_NAME", "")}
            ]
                
            # Add provider if it's specified
            if self.provider:
                env_vars.append({'name': 'PROVIDER', 'value': self.provider})
                
            # Trigger the task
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
        except Exception as task_error:
            logger.error(f"Error triggering topicwise documentation Fargate task: {task_error}")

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
