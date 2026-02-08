from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict, Annotated
from langchain_core.language_models import BaseLLM
from neo4j import GraphDatabase
from langgraph.managed.is_last_step import RemainingSteps

# Custom reducers for proper state merging
def list_reducer(left: List, right: List) -> List:
    """Reducer that appends items from right to left for lists."""
    if not left:
        return right
    if not right:
        return left
    return left + right

def dict_append_reducer(left: Dict, right: Dict) -> Dict:
    """Reducer that merges dictionaries."""
    if not left:
        return right
    if not right:
        return left
    result = left.copy()
    result.update(right)
    return result

# Simplified DocumentationState with only necessary fields
class DocumentationState(TypedDict):
    """State for the documentation workflow"""
    # Neo4j connection
    neo4j_uri: str
    neo4j_username: str  
    neo4j_password: str
    
    # Core components
    llm: Optional[BaseLLM]
    repo_description: str
    timestamp: str
    repo_info: Dict[str, Any]
    language_info: Dict[str, str]
    
    # Module data
    modules: Annotated[List[Dict[str, Any]], list_reducer]
    
    # Clustering data
    clusters: Annotated[List[Dict[str, Any]], list_reducer]
    total_clusters: int
    total_subclusters: int
    identified_topics: Annotated[List[Dict[str, Any]], list_reducer]
    
    # Topic connection data
    component_relationships: Annotated[List[Dict[str, Any]], list_reducer]
    component_relationships_text: str
    
    # Final summaries
    final_summary: str
    enhanced_markdown: str
    
    # Output data
    structured_summary: Dict[str, Any]
    
    # Output locations
    output_dir: str
    s3_bucket: str
    
    # Error tracking
    error: Optional[str]
    
    # LangGraph managed values
    remaining_steps: RemainingSteps
