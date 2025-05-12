import os
import sys
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
import copy

# Add the project root to the Python path
sys.path.append("/Users/arjungathwala/DevRox/DevRox")

# Import the necessary modules from our codebase
from codegraph.hi_docs.types import DocumentationState
from codegraph.hi_docs.workflow_nodes import (
    with_neo4j_driver,
    load_repository_info,
    validate_state_transitions
)

# Import custom memory saver
from codegraph.hi_docs.hi_docs_workflow import (
    DriverSafeMemorySaver,
    clean_neo4j_drivers
)

def test_node_with_driver():
    """Test function that uses a Neo4j driver in a node function"""
    
    def _test_with_driver(state_with_driver):
        print(f"Driver in state: {bool(state_with_driver.get('driver'))}")
        print(f"State keys: {list(state_with_driver.keys())}")
        
        # Use the driver to perform a test query
        driver = state_with_driver.get("driver")
        if driver:
            try:
                with driver.session() as session:
                    result = session.run("RETURN 1 as test")
                    record = result.single()
                    print(f"Test query result: {record['test']}")
            except Exception as e:
                print(f"Query error: {e}")
        
        # Return a new state without the driver
        result_state = dict(state_with_driver)
        if "driver" in result_state:
            del result_state["driver"]
        
        result_state["test_result"] = "success"
        
        # Return the cleaned state
        return result_state
    
    return _test_with_driver

def test_workflow():
    """Test the workflow graph with Neo4j driver handling"""
    
    # Load environment variables
    load_dotenv()
    
    # Get Neo4j connection info
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_password = os.getenv("NEO4J_PASSWORD")
    
    if not neo4j_uri or not neo4j_user or not neo4j_password:
        print("Missing Neo4j connection info in environment variables")
        return False
    
    # Create initial state
    state = {
        "neo4j_uri": neo4j_uri,
        "neo4j_username": neo4j_user,
        "neo4j_password": neo4j_password,
        "repo_description": "Test repository",
        "timestamp": "2023-01-01T00:00:00",
        # Add other required fields with default values
        "modules": [],
        "batches": [],
        "batch_summaries": [],
        "clusters": [],
        "total_clusters": 0,
        "total_subclusters": 0,
        "global_summary": "",
        "final_summary": "",
        "repo_info": {},
        "language_info": {"primary_language": "python", "language_category": "python"},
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
        "batch_token_limit": 10000
    }
    
    # Manually create a temporary state with driver for testing direct serialization
    driver = GraphDatabase.driver(
        neo4j_uri, auth=(neo4j_user, neo4j_password)
    )
    
    try:
        # Test the clean_neo4j_drivers function
        manual_test_state = dict(state)
        manual_test_state["driver"] = driver
        print("Testing direct serialization of state with driver...")
        clean_test_state = clean_neo4j_drivers(manual_test_state)
        if "driver" in clean_test_state:
            print("ISSUE: driver still exists in clean state!")
        else:
            print("GOOD: driver successfully cleaned from state")
        
        # Set up the workflow graph
        builder = StateGraph(DocumentationState)
        
        # Add test nodes that use our pattern
        builder.add_node("test_node", lambda s: with_neo4j_driver(s, test_node_with_driver()))
        
        # Set up edges
        builder.add_edge(START, "test_node")
        builder.add_edge("test_node", END)
        
        # Create the memory saver with our driver-safe implementation
        memory_saver = DriverSafeMemorySaver()
        
        # Compile the graph
        graph = builder.compile(checkpointer=memory_saver)
        
        # Run the graph
        print("\nStarting workflow with Neo4j driver...")
        
        # Configure a thread ID for this run
        config = {"configurable": {"thread_id": "test-run-123"}}
        
        # Make sure state doesn't have a driver to start
        if "driver" in state:
            del state["driver"]
        
        # Run the graph
        print(f"State before graph execution has keys: {list(state.keys())}")
        result = graph.invoke(state, config)
        
        print("Workflow completed successfully!")
        print(f"Keys in result state: {list(result.keys())}")
        print(f"Driver in result state: {bool('driver' in result)}")
        print(f"Test result: {result.get('test_result')}")
        
        return True
    except Exception as e:
        print(f"Error running workflow: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Close the driver
        if driver:
            driver.close()

if __name__ == "__main__":
    success = test_workflow()
    if success:
        print("Test successful - Neo4j driver serialization issue fixed!")
    else:
        print("Test failed - Neo4j driver serialization issue still present.") 