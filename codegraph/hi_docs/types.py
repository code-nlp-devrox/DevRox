from typing import List, Dict, Any
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
import operator

# A small helper for additive typed fields:
def add_messages(left, right):
    """Utility function to add messages together."""
    if not isinstance(left, list):
        left = [left]
    if not isinstance(right, list):
        right = [right]
    return left + right


class DocumentationState(TypedDict):
    """
    State object for documentation workflow with RAG capabilities
    """
    modules: list
    batches: list
    batch_summaries: list
    global_summary: str
    final_summary: str
    driver: Any
    llm: Any
    batch_token_limit: int
    repo_description: str
    repo_info: Dict[str, Any]
    messages: List[AnyMessage]  # annotated with custom "add_messages" in original code
    kg_context: List[Dict]
    current_topic: str
    current_files: list
    identified_topics: list
    topic_connections: list
    asked_questions: List[str]
    unanswered_questions: List[Dict[str, str]]
    timestamp: Any
    clarifications: list
    mermaid_graph: str
    mermaid_image_url: str
    enhanced_markdown: str
    unclear_areas: list
    kg_queries: list
