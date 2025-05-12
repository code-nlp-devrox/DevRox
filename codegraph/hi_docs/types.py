from typing import List, Dict, Any, Optional, Union
from typing_extensions import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from langchain_core.language_models import BaseChatModel, BaseLLM
from neo4j import Driver, GraphDatabase
from langgraph.managed.is_last_step import RemainingSteps
import operator

# A small helper for additive typed fields:
def add_messages(left, right):
    """Utility function to add messages together."""
    if not isinstance(left, list):
        left = [left]
    if not isinstance(right, list):
        right = [right]
    return left + right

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

# DocumentationState definition with proper typing
class DocumentationState(TypedDict):
    """State for the documentation workflow"""
    # Neo4j connection
    neo4j_uri: str
    neo4j_username: str  
    neo4j_password: str
    driver_instance: Optional[GraphDatabase.driver]  # Stored between nodes but not serialized
    driver: Optional[GraphDatabase.driver]  # Used within nodes but removed before serialization
    
    # Core components
    llm: Optional[BaseLLM]
    repo_description: str
    timestamp: str
    repo_info: Dict[str, Any]
    language_info: Dict[str, str]
    
    # Module and batch data
    modules: Annotated[List[Dict[str, Any]], list_reducer]
    batches: Annotated[List[Dict[str, Any]], list_reducer]
    batch_summaries: Annotated[List[Dict[str, Any]], list_reducer]
    
    # Clustering data
    clusters: Annotated[List[Dict[str, Any]], list_reducer]
    total_clusters: int
    total_subclusters: int
    identified_topics: Annotated[List[Dict[str, Any]], list_reducer]
    
    # Topic connection data
    component_relationships: Annotated[List[Dict[str, Any]], list_reducer]
    component_relationships_text: str
    
    # Final summaries
    global_summary: str
    final_summary: str
    enhanced_markdown: str
    
    # Interview process
    messages: Annotated[List[Dict[str, str]], list_reducer]
    interview_messages: Annotated[List[Dict[str, str]], list_reducer]
    interview_question_count: int
    interview_report: str
    enhanced_report: str
    clarification_questions: Annotated[List[str], list_reducer]
    current_question_index: int
    
    # Processing state
    current_topic: str
    current_files: Annotated[List[str], list_reducer]
    batch_token_limit: int
    
    # Output data
    structured_summary: Dict[str, Any]
    topics_subtopics_json: Dict[str, Any]
    
    # Output locations
    output_dir: str
    topics_file_path: str
    summary_file_path: str
    enhanced_file_path: str
    s3_bucket: str
    s3_topics_key: str
    s3_summary_key: str
    s3_enhanced_key: str
    
    # Error tracking
    error: Optional[str]
    
    # LangGraph managed values
    remaining_steps: RemainingSteps
