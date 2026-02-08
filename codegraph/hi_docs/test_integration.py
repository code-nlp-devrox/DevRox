import os
import sys
import logging
from dotenv import load_dotenv

# Add the project root to the Python path
sys.path.append("/Users/arjungathwala/DevRox/DevRox")

# Import our workflow classes
from codegraph.hi_docs.hi_docs_workflow import DocumentationWorkflow

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

def test_documentation_workflow():
    """Test the documentation workflow with Neo4j driver handling."""
    
    # Load environment variables
    load_dotenv()
    
    # Get Neo4j connection info
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_password = os.getenv("NEO4J_PASSWORD")
    
    if not neo4j_uri or not neo4j_user or not neo4j_password:
        print("Missing Neo4j connection info in environment variables")
        return False
    
    # Set Neo4j environment variables
    os.environ["NEO4J_URI"] = neo4j_uri
    os.environ["NEO4J_USER"] = neo4j_user
    os.environ["NEO4J_PASSWORD"] = neo4j_password
    
    # Set up test repository info
    os.environ["REPO_NAME"] = "test-repo"
    os.environ["REPO_OWNER"] = "test-owner"
    os.environ["REPO_DESCRIPTION"] = "Test repository for integration testing"
    
    # Create the workflow instance
    workflow = DocumentationWorkflow(
        repo_description="Test repository for integration testing",
        batch_token_limit=1000,  # Small limit for testing
        language_info={"primary_language": "python", "language_category": "python"}
    )
    
    try:
        logger.info("Starting test workflow execution")
        
        # Run just the initial steps to test connectivity and driver handling
        # This avoids a full workflow run which would take too long
        test_state = workflow._build_graph()
        logger.info("Graph built successfully")
        
        # Verify driver handling in workflow class
        workflow.close()
        logger.info("Driver closed successfully")
        
        return True
    except Exception as e:
        logger.error(f"Error in test: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        if workflow:
            try:
                workflow.close()
            except:
                pass

if __name__ == "__main__":
    success = test_documentation_workflow()
    if success:
        print("Integration test successful - Neo4j driver handling works correctly")
    else:
        print("Integration test failed - Neo4j driver handling issues detected") 