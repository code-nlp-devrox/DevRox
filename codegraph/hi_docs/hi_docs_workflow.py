import logging
from datetime import datetime
from langgraph.graph import START, END, StateGraph
from langchain_anthropic import ChatAnthropic
from codegraph.codegraph.config import get_openai_llm

# Import the node functions and the DocumentationState
from .types import DocumentationState
from .node_functions import (
    load_repository_info,
    load_modules,
    create_batches,
    identify_kg_queries,
    execute_kg_queries,
    process_batches,
    extract_topics_from_summaries,
    analyze_topic_connections,
    aggregate_batches,
    identify_unclear_topics,
    clarify_topics,
    generate_final_summary,
    generate_mermaid_graph,
    enhance_markdown_with_graph,
    store_summary,
    upload_summary_to_s3,
)
# We won't re-import the typed dict or helpers here unless needed explicitly.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def load_language_info():
    """
    Load language information from environment variables.
    
    Returns:
        dict: Language information including primary_language and language_category
    """
    import os
    
    # Try to use direct environment variables
    primary_language = os.getenv("PRIMARY_LANGUAGE", "unknown")
    language_category = os.getenv("LANGUAGE_CATEGORY", "unknown")
    
    logger.info(f"Using language information: {primary_language} (category: {language_category})")
    return {
        "primary_language": primary_language,
        "language_category": language_category
    }


class DocumentationWorkflow:
    def __init__(self, repo_description: str = "", batch_token_limit: int = 100000, language_info: dict = None):
        """
        Initialize the high-level documentation workflow.
        
        This workflow generates comprehensive documentation of the codebase at a high level,
        designed specifically to help AI coding agents understand the project structure,
        architecture, and where to find relevant code for specific tasks.
        
        The documentation includes:
        - Overall codebase purpose and structure
        - File organization and key components
        - Topic-based organization of functionality
        - Component relationships and dependencies
        - Guide for where to look for specific types of code
        - Information about other documentation types (file-level and topic-wise)
        
        Args:
            repo_description: Description of the repository
            batch_token_limit: Token limit for processing batches
            language_info: Optional language information dict. If None, will be loaded from environment
        """
        # Set up the LLM and driver
        self.llm = get_openai_llm()
        from neo4j import GraphDatabase
        from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
        self.driver = GraphDatabase.driver(
            NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
        )

        self.batch_token_limit = batch_token_limit
        self.repo_description = repo_description
        self.timestamp = None
        
        # Set language information
        if language_info is None:
            self.language_info = load_language_info()
        else:
            self.language_info = language_info
            
        # Adjust batch token limit for JavaScript if necessary
        if self.language_info.get("language_category") == "javascript":
            # JavaScript often has more modular files, so we might need smaller batches
            logger.info("Adjusting batch token limit for JavaScript")
            self.batch_token_limit = int(batch_token_limit * 0.8)
            
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(DocumentationState)

        # Add all the nodes
        builder.add_node("load_repository_info", load_repository_info)
        builder.add_node("load_modules", load_modules)
        builder.add_node("create_batches", create_batches)
        builder.add_node("identify_kg_queries", identify_kg_queries)
        builder.add_node("execute_kg_queries", execute_kg_queries)
        builder.add_node("process_batches", process_batches)
        builder.add_node("extract_topics_from_summaries", extract_topics_from_summaries)
        builder.add_node("analyze_topic_connections", analyze_topic_connections)
        builder.add_node("aggregate_batches", aggregate_batches)
        builder.add_node("identify_unclear_topics", identify_unclear_topics)
        builder.add_node("clarify_topics", clarify_topics)
        builder.add_node("generate_final_summary", generate_final_summary)
        builder.add_node("generate_mermaid_graph", generate_mermaid_graph)
        builder.add_node("enhance_markdown_with_graph", enhance_markdown_with_graph)
        builder.add_node("store_summary", store_summary)
        builder.add_node("upload_summary_to_s3", upload_summary_to_s3)
        builder.add_node("end", lambda s: s)

        # Set up edges
        builder.add_edge(START, "load_repository_info")
        builder.add_edge("load_repository_info", "load_modules")
        builder.add_edge("load_modules", "create_batches")
        builder.add_edge("create_batches", "identify_kg_queries")
        builder.add_edge("identify_kg_queries", "execute_kg_queries")
        builder.add_edge("execute_kg_queries", "process_batches")
        builder.add_edge("process_batches", "extract_topics_from_summaries")
        builder.add_edge("extract_topics_from_summaries", "analyze_topic_connections")
        builder.add_edge("analyze_topic_connections", "aggregate_batches")
        builder.add_edge("aggregate_batches", "identify_unclear_topics")
        builder.add_edge("identify_unclear_topics", "clarify_topics")
        builder.add_edge("clarify_topics", "generate_final_summary")
        builder.add_edge("generate_final_summary", "generate_mermaid_graph")
        builder.add_edge("generate_mermaid_graph", "enhance_markdown_with_graph")
        builder.add_edge("enhance_markdown_with_graph", "store_summary")
        builder.add_edge("store_summary", "upload_summary_to_s3")
        builder.add_edge("upload_summary_to_s3", "end")

        return builder.compile()

    def run(self) -> dict:
        self.timestamp = datetime.now().isoformat()

        initial_state: DocumentationState = {
            "driver": self.driver,
            "llm": self.llm,
            "batch_token_limit": self.batch_token_limit,
            "repo_description": self.repo_description,
            "timestamp": self.timestamp,
            "language_info": self.language_info,  # Added language info to state
            "modules": [],
            "batches": [],
            "batch_summaries": [],
            "global_summary": "",
            "final_summary": "",
            "repo_info": {},
            "messages": [],
            "kg_context": [],
            "current_topic": "",
            "current_files": [],
            "identified_topics": [],
            "topic_connections": [],
            "asked_questions": [],
            "unanswered_questions": [],
            "clarifications": [],
            "mermaid_graph": "",
            "mermaid_image_url": "",
            "enhanced_markdown": "",
            "unclear_areas": [],
            "kg_queries": []
        }

        # Log language information
        logger.info(f"Starting documentation workflow for {self.language_info.get('primary_language')} codebase")
        
        # For JavaScript, add specific guidance
        if self.language_info.get("language_category") == "javascript":
            initial_state["messages"].append({
                "role": "system", 
                "content": "This is a JavaScript/TypeScript codebase. Pay special attention to module exports/imports, "
                          "component structures, and framework patterns. Remember that JavaScript/TypeScript projects "
                          "tend to have more modular file structures and may use various module systems."
            })

        final_state = None
        for state in self.graph.stream(initial_state, stream_mode="values"):
            final_state = state

        return final_state

    def close(self):
        """Close the Neo4j driver connection."""
        self.driver.close()
