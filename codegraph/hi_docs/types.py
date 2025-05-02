from typing import List, Dict, Any, TypedDict, Optional
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langchain_core.language_models import BaseChatModel
from neo4j import Driver
import operator

# A small helper for additive typed fields:
def add_messages(left, right):
    """Utility function to add messages together."""
    if not isinstance(left, list):
        left = [left]
    if not isinstance(right, list):
        right = [right]
    return left + right


class DocumentationState(TypedDict, total=False):
    """
    State object for documentation workflow with RAG capabilities
    """
    modules: List[Dict[str, Any]]
    batches: List[Dict[str, Any]]
    batch_summaries: List[str]
    global_summary: str
    final_summary: str
    driver: Driver
    llm: BaseChatModel
    batch_token_limit: int
    repo_description: str
    repo_info: Dict[str, Any]
    messages: List[Dict[str, Any]]
    kg_context: List[Dict[str, Any]]
    current_topic: str
    current_files: List[str]
    identified_topics: List[Dict[str, Any]]
    topic_connections: List[Dict[str, Any]]
    asked_questions: List[str]
    unanswered_questions: List[Dict[str, Any]]
    timestamp: str
    clarifications: List[Dict[str, Any]]
    component_relationships_text: str
    enhanced_markdown: str
    unclear_areas: List[Dict[str, Any]]
    kg_queries: List[Dict[str, Any]]
    cluster_structure: Dict[str, Any]
    language_info: Dict[str, str]
    # New fields for interview process
    interview_messages: List[Dict[str, Any]]
    interview_question_count: int
    interview_report: str
    enhanced_report: str
