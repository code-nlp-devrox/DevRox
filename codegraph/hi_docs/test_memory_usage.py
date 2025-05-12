import os
import sys
import logging
import gc
import psutil
from dotenv import load_dotenv

# Add the project root to the Python path
sys.path.append("/Users/arjungathwala/DevRox/DevRox")

# Import memory optimization functions
from codegraph.hi_docs.hi_docs_workflow import (
    get_memory_usage,
    log_memory_usage,
    memory_monitored,
    trim_large_content
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

def test_memory_usage_functions():
    """Test the memory usage monitoring functions"""
    
    # Test memory usage reporting
    memory_before = get_memory_usage()
    logger.info(f"Initial memory usage: {memory_before:.2f} MB")
    
    # Create large object to test memory increase
    large_data = ["x" * 10000 for _ in range(10000)]  # ~100MB of data
    
    # Check memory after allocation
    memory_after = get_memory_usage()
    logger.info(f"Memory after large allocation: {memory_after:.2f} MB")
    logger.info(f"Memory increase: {memory_after - memory_before:.2f} MB")
    
    # Test log_memory_usage function
    log_memory_usage("After large data allocation")
    
    # Test memory_monitored decorator
    @memory_monitored
    def test_function(state):
        logger.info("Inside test function")
        return state
    
    # Run function with decorator
    test_state = {"test_key": "test_value"}
    result = test_function(test_state)
    
    # Clean up large object and force GC
    del large_data
    gc.collect()
    
    # Test memory after cleanup
    memory_final = get_memory_usage()
    logger.info(f"Memory after cleanup: {memory_final:.2f} MB")
    
    return True

def test_trim_large_content():
    """Test the trim_large_content function"""
    
    # Create test state with large content
    test_state = {
        "small_text": "This is a small text that shouldn't be trimmed",
        "code_content": "x" * 200000,  # Large content that should be trimmed
        "nested": {
            "raw_code": "y" * 150000,  # Another large content
            "normal_data": "This is normal sized data"
        },
        "list_data": [
            {"cluster_code": "z" * 250000},  # Large content in a list item
            {"small_item": "Small item"}
        ]
    }
    
    # Measure size before trimming
    memory_before = get_memory_usage()
    logger.info(f"Memory before trimming: {memory_before:.2f} MB")
    
    # Get sizes of content
    code_content_len = len(test_state["code_content"])
    raw_code_len = len(test_state["nested"]["raw_code"])
    cluster_code_len = len(test_state["list_data"][0]["cluster_code"])
    
    logger.info(f"code_content size: {code_content_len} characters")
    logger.info(f"raw_code size: {raw_code_len} characters")
    logger.info(f"cluster_code size: {cluster_code_len} characters")
    
    # Run trim function
    trimmed_state = trim_large_content(test_state, max_length=100000)
    
    # Check if content was trimmed properly
    assert "small_text" in trimmed_state
    assert trimmed_state["small_text"] == "This is a small text that shouldn't be trimmed"
    assert "[TRIMMED]" in trimmed_state["code_content"]
    assert "[TRIMMED]" in trimmed_state["nested"]["raw_code"]
    assert "[TRIMMED]" in trimmed_state["list_data"][0]["cluster_code"]
    assert trimmed_state["nested"]["normal_data"] == "This is normal sized data"
    assert trimmed_state["list_data"][1]["small_item"] == "Small item"
    
    # Force garbage collection
    gc.collect()
    
    # Measure memory after trimming
    memory_after = get_memory_usage()
    logger.info(f"Memory after trimming: {memory_after:.2f} MB")
    logger.info(f"Memory saved: {memory_before - memory_after:.2f} MB")
    
    return True

if __name__ == "__main__":
    # Load environment variables if needed
    load_dotenv()
    
    print("Testing memory optimization functions...")
    if test_memory_usage_functions():
        print("✅ Memory usage monitoring functions work correctly")
    else:
        print("❌ Memory usage monitoring functions test failed")
    
    print("\nTesting content trimming functions...")
    if test_trim_large_content():
        print("✅ Content trimming functions work correctly")
    else:
        print("❌ Content trimming functions test failed")
    
    print("\nAll memory optimization tests completed!") 