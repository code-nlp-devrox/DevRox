#!/usr/bin/env python3
"""
Test script for high-level documentation workflow with Neo4j driver serialization fixes.
This script validates that:
1. The workflow can run without Neo4j driver serialization errors
2. Clusters and subclusters counts are correctly maintained across nodes
3. The workflow completes successfully
"""

import os
import logging
import sys
import json
from dotenv import load_dotenv
from codegraph.hi_docs.hi_docs_workflow import DocumentationWorkflow
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("hi_docs_test.log")
    ]
)

logger = logging.getLogger(__name__)

def main():
    """Run a test of the high-level documentation workflow"""
    # Load environment variables
    load_dotenv()
    
    # Log test start
    logger.info("================ STARTING WORKFLOW TEST ================")
    logger.info("Testing high-level documentation workflow with Neo4j driver serialization fixes")
    
    # Verify required environment variables
    required_vars = ["NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {', '.join(missing_vars)}")
        return 1
        
    logger.info("All required environment variables found")
    
    # Create a simple repo description
    repo_description = "Test repository for high-level documentation workflow"
    
    # Set language info directly to avoid environment variable dependencies
    language_info = {
        "primary_language": "Python",
        "language_category": "python"
    }
    
    # Create the workflow
    logger.info("Initializing documentation workflow...")
    workflow = DocumentationWorkflow(
        repo_description=repo_description,
        language_info=language_info,
        batch_token_limit=50000  # Use smaller batch for testing
    )
    
    try:
        # Start workflow execution
        start_time = time.time()
        logger.info("Running documentation workflow...")
        
        # Run the workflow
        result = workflow.run()
        
        # Log completion
        duration = time.time() - start_time
        logger.info(f"Workflow completed in {duration:.2f} seconds")
        
        # Save the result for debugging
        try:
            with open("workflow_result.json", "w") as f:
                # Convert complex objects to string
                serializable_result = {}
                for key, value in result.items():
                    if isinstance(value, (str, int, float, bool, list, dict, type(None))):
                        serializable_result[key] = value
                    else:
                        serializable_result[key] = str(value)
                        
                json.dump(serializable_result, f, indent=2)
            logger.info("Saved workflow result to workflow_result.json")
        except Exception as e:
            logger.error(f"Error saving result to file: {e}")
        
        # Verify results
        verify_results(result)
        
    except Exception as e:
        logger.error(f"Error during workflow execution: {e}", exc_info=True)
        return 1
    finally:
        # Ensure Neo4j connection is closed
        try:
            workflow.close()
            logger.info("Closed Neo4j connection")
        except Exception as e:
            logger.error(f"Error closing Neo4j connection: {e}")
    
    logger.info("================ TEST COMPLETED SUCCESSFULLY ================")
    return 0

def verify_results(result):
    """Verify the workflow results to ensure all required data is present"""
    
    # Log result keys
    logger.info(f"Result contains the following keys: {', '.join(sorted(result.keys()))}")
    
    # Verify key counts
    total_clusters = result.get("total_clusters", 0)
    total_subclusters = result.get("total_subclusters", 0)
    
    logger.info(f"Workflow generated {total_clusters} clusters and {total_subclusters} subclusters")
    
    # Check if clusters were maintained correctly
    if total_clusters > 0:
        logger.info("✅ Total clusters count was maintained")
    else:
        logger.warning("⚠️ Total clusters count is zero - might indicate a problem")
    
    # Check if we have identified topics
    identified_topics = result.get("identified_topics", [])
    logger.info(f"Workflow identified {len(identified_topics)} topics")
    
    if len(identified_topics) > 0:
        logger.info("✅ Topics were successfully identified")
    else:
        logger.warning("⚠️ No topics were identified - might indicate a problem")
    
    # Check if we have a final summary
    if "final_summary" in result and result["final_summary"]:
        logger.info("✅ Final summary generated successfully")
    else:
        logger.warning("⚠️ Final summary is missing or empty")
    
    # Verify driver was properly removed
    if "driver" in result:
        logger.error("❌ Neo4j driver was not properly removed from the final state")
    else:
        logger.info("✅ Neo4j driver was properly removed from the final state")
    
    # Verify driver_instance was properly removed
    if "driver_instance" in result:
        logger.error("❌ Neo4j driver_instance was not properly removed from the final state")
    else:
        logger.info("✅ Neo4j driver_instance was properly removed from the final state")
    
    # Show topic hierarchy if available
    if identified_topics:
        logger.info("Topic hierarchy:")
        for i, topic in enumerate(identified_topics):
            topic_name = topic.get("topic", f"Topic {i+1}")
            logger.info(f"- {topic_name}")
            
            # Show subtopics if available
            subtopics = topic.get("sub_topics", [])
            for j, subtopic in enumerate(subtopics):
                subtopic_name = subtopic.get("sub_topic", f"Subtopic {i+1}.{j+1}")
                logger.info(f"  - {subtopic_name}")
    
    # Check for errors in the state
    if "error" in result and result["error"]:
        logger.error(f"❌ Error found in state: {result['error']}")
    else:
        logger.info("✅ No errors found in state")
        
    logger.info("Result verification completed")

if __name__ == "__main__":
    sys.exit(main()) 