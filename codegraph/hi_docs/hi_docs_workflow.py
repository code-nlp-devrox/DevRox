import logging
from datetime import datetime
import boto3
import os
import json
import time
import concurrent.futures
from langgraph.graph import StateGraph, START, END
from codegraph.codegraph.config import get_openai_llm, get_llm, get_provider_llm
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import re
import copy
from langgraph.checkpoint.memory import MemorySaver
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
# Import the reflection bot for the interview process
from codegraph.chatbot.src.bot.reflection_bot import get_bot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# Custom function to clean Neo4j drivers from state
def clean_neo4j_drivers(state):
    """Remove Neo4j driver objects from state to prevent serialization errors."""
    if not isinstance(state, dict):
        return state
        
    clean_state = {}
    for k, v in state.items():
        # Skip Neo4j driver objects - check by key and by object type
        if k == "driver" or k == "driver_instance" or (
            isinstance(v, object) and 
            getattr(v, "__class__", None) and 
            "Neo4j" in str(v.__class__.__name__)
        ):
            continue
            
        # Recursively clean lists and dicts
        if isinstance(v, dict):
            clean_state[k] = clean_neo4j_drivers(v)
        elif isinstance(v, list):
            clean_state[k] = [
                clean_neo4j_drivers(item) if isinstance(item, (dict, list)) else item
                for item in v
            ]
        else:
            clean_state[k] = v
            
    return clean_state

# Custom checkpoint saver that automatically cleans Neo4j drivers
class DriverSafeMemorySaver(MemorySaver):
    """
    A MemorySaver that automatically removes Neo4j driver objects before saving.
    """
    def __init__(self):
        super().__init__()
        
    def put(self, *args, **kwargs):
        """Override put to clean Neo4j drivers before saving.
        
        This method accepts variable arguments to match the parent class signature,
        which might change across LangGraph versions.
        """
        # Extract the values from args or kwargs
        # The checkpoint value is typically the second argument (args[1])
        value = args[1] if len(args) > 1 else None
        
        # Clean Neo4j drivers from the checkpoint value if it exists
        if value and hasattr(value, "checkpoint") and value.checkpoint:
            # Convert to dict to manipulate
            if isinstance(value.checkpoint, dict) and "channel_values" in value.checkpoint:
                channel_values = value.checkpoint["channel_values"]
                # Clean Neo4j drivers
                clean_values = clean_neo4j_drivers(channel_values)
                # Update the checkpoint
                value.checkpoint["channel_values"] = clean_values
                
        # Call parent implementation with same arguments
        return super().put(*args, **kwargs)


def verify_state_transition(node_name, prev_state, curr_state):
    """
    Verifies critical state keys are correctly passed between nodes.
    Especially useful for debugging LangGraph state transitions.
    
    Args:
        node_name: Name of the current node
        prev_state: Previous state
        curr_state: Current state
    """
    if prev_state is None or curr_state is None:
        return
        
    # Critical keys that should be preserved between nodes
    critical_keys = ["clusters", "total_clusters", "total_subclusters"]
    
    for key in critical_keys:
        if key in prev_state and key not in curr_state:
            logger.warning(f"STATE TRANSITION ERROR: Key '{key}' was in previous state but missing in current state at node '{node_name}'")
            # Copy the key to the current state to ensure continuity
            curr_state[key] = prev_state[key]
            logger.info(f"Auto-fixed by copying '{key}' from previous state")
        elif key in prev_state and key in curr_state:
            # For collection types, check if they're empty in current state but not in previous
            if isinstance(prev_state[key], (list, dict)) and isinstance(curr_state[key], (list, dict)):
                if prev_state[key] and not curr_state[key]:
                    logger.warning(f"STATE TRANSITION ERROR: Key '{key}' was non-empty in previous state but empty in current state at node '{node_name}'")
                    # Copy the key to the current state to ensure continuity
                    curr_state[key] = prev_state[key]
                    logger.info(f"Auto-fixed by copying non-empty '{key}' from previous state")


def update_doc_status(status_table, cognito_user_id, update_dict):
    """
    Updates the documentation status in DynamoDB.
    
    Args:
        status_table: DynamoDB table object 
        cognito_user_id: User ID (COGNITO_USER_ID)
        update_dict: Dictionary of attributes to update
    """
    try:
        # Reserved keywords in DynamoDB
        reserved_keywords = {
            'error', 'status', 'condition', 'update', 'action', 'time', 
            'attribute', 'name', 'type', 'values', 'key', 'size'
        }
        
        # Process the update dictionary to handle reserved keywords
        processed_update_dict = {}
        for key, value in update_dict.items():
            # If key is a reserved keyword, rename it to avoid conflicts
            if key.lower() in reserved_keywords:
                new_key = f"{key}_attr"
                logger.info(f"Renamed reserved DynamoDB keyword '{key}' to '{new_key}'")
                processed_update_dict[new_key] = value
            else:
                processed_update_dict[key] = value
        
        # Build the update expression
        update_expression = "SET updatedAt = :updatedAt"
        expression_values = {
            ":updatedAt": datetime.utcnow().isoformat() + 'Z'
        }
        
        # Define expression attribute names for special characters and reserved keywords
        expression_names = {}
        
        # Add each update item to the expression
        for key, value in processed_update_dict.items():
            # Create a safe attribute name for all keys to be consistent
            safe_key = f"#{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"
            update_expression += f", {safe_key} = :{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"
            expression_names[safe_key] = key
            expression_values[f":{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"] = value
        
        # Update the record
        update_params = {
            "Key": {
                'COGNITO_USER_ID': cognito_user_id
            },
            "UpdateExpression": update_expression,
            "ExpressionAttributeValues": expression_values,
            "ExpressionAttributeNames": expression_names  # Always include expression names
        }
            
        status_table.update_item(**update_params)
        logger.info(f"Updated documentation status for {cognito_user_id}: {processed_update_dict}")
    except Exception as e:
        logger.error(f"Error updating documentation status: {e}", exc_info=True)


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
    def __init__(self, repo_description: str = "", batch_token_limit: int = 100000, language_info: dict = None, provider: str = None):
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
            provider: LLM provider to use (anthropic, openai, google, or None to use default)
        """
        # Set up the LLM and driver
        # Initialize both small and large LLMs for different complexity tasks
        self.small_llm = get_provider_llm(use_large_model=False)
        self.large_llm = get_provider_llm(use_large_model=True)
        from neo4j import GraphDatabase
        from codegraph.codegraph.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
        self.driver = GraphDatabase.driver(
            NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
        )

        self.batch_token_limit = batch_token_limit
        self.repo_description = repo_description
        self.timestamp = None
        self.provider = provider
        
        # Set up documentation status tracking
        self.cognito_user_id = os.getenv("COGNITO_USER_ID", "")
        self.doc_status_timestamp = os.getenv("DOC_STATUS_TIMESTAMP")
        self.status_table = None
        
        # Setup DynamoDB for status tracking
        if self.cognito_user_id:
            try:
                # Initialize DynamoDB status table
                dynamodb = boto3.resource('dynamodb')
                self.status_table = dynamodb.Table("docsWorkflowStatus")
                
                # Update status to PROCESSING for overall stage
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'overallDocsStatus': 'PROCESSING'
                })
                logger.info(f"Updated overall documentation status to PROCESSING")
            except Exception as e:
                logger.error(f"Error setting up documentation status tracking: {e}")
                self.status_table = None
        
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
            
        # Initialize the main documentation generation graph
        self.graph = self._build_graph()
        
        # Initialize the interview graph
        self.interview_graph = self._build_interview_graph()

    def _build_graph(self) -> StateGraph:
        """
        Build the main documentation generation graph.
        """
        from langgraph.checkpoint.memory import MemorySaver

        # Create a checkpoint saver that's safe for Neo4j driver
        memory_saver = DriverSafeMemorySaver()
        
        builder = StateGraph(DocumentationState)
        
        # Add all the nodes with proper typing
        builder.add_node("load_repository_info", load_repository_info)
        builder.add_node("load_modules", load_modules)
        
        # Replace batch processing with topological clustering and summarization
        builder.add_node("generate_topological_clusters", generate_topological_clusters)
        builder.add_node("summarize_code_clusters", summarize_code_clusters)
        
        # Keep existing nodes for final summary generation and storage
        builder.add_node("generate_final_summary", generate_final_summary)
        builder.add_node("generate_component_relationships", generate_component_relationships)
        builder.add_node("enhance_markdown_with_relationships", enhance_markdown_with_relationships)
        builder.add_node("store_summary", store_summary)
        builder.add_node("upload_summary_to_s3", upload_summary_to_s3)

        # Set up edges for the new workflow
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

    def _build_interview_graph(self) -> StateGraph:
        """
        Build the interview graph between technical writer and codebase expert.
        """
        from langgraph.checkpoint.memory import MemorySaver

        # Create a checkpoint saver that's safe for Neo4j driver
        memory_saver = DriverSafeMemorySaver()
        
        builder = StateGraph(DocumentationState)
        
        # Add nodes
        builder.add_node("generate_question", self._generate_question)
        builder.add_node("answer_question", self._answer_question)
        builder.add_node("generate_report", self._generate_interview_report)
        builder.add_node("generate_enhanced_report", self._generate_enhanced_report)
        
        # Set up edges
        builder.add_edge(START, "generate_question")
        builder.add_edge("generate_question", "answer_question")
        builder.add_edge("generate_report", "generate_enhanced_report")
        builder.add_edge("generate_enhanced_report", END)
        
        # Add conditional edge for interview loop
        builder.add_conditional_edges(
            "answer_question",
            self._should_continue_interview,
            {
                "continue": "generate_question",
                "complete": "generate_report"
            }
        )
        
        # Compile with checkpoint configuration
        return builder.compile(checkpointer=memory_saver)
    
    def _generate_question(self, state: DocumentationState) -> DocumentationState:
        """
        Generate a question from the technical writer to the codebase expert.
        Uses clarification questions from the final summary when available.
        """
        try:
            # Get the interview messages
            messages = state.get("interview_messages", [])
            
            # Get codebase overview
            final_summary = state.get("final_summary", "")
            identified_topics = state.get("identified_topics", [])
            topic_connections = state.get("topic_connections", [])
            repo_description = state.get("repo_description", "")
            
            # Get the clarification questions if available
            clarification_questions = state.get("clarification_questions", [])
            current_question_index = state.get("current_question_index", 0)
            
            # Prepare the initial system prompt for the technical writer
            if not messages:
                system_content = f"""You are a technical writer interviewing a codebase expert to gather information for a comprehensive documentation report.

CONTEXT ABOUT THE CODEBASE:
Repository description: {repo_description}

You have access to a preliminary analysis of the codebase which identified the following:

TOPICS:
{', '.join([t.get('topic', 'Unknown') for t in identified_topics[:10]])}

Your goal is to gather detailed information about the codebase to create a comprehensive documentation report. You should ask questions that help understand the overall architecture and structure of the codebase. Clarify the purpose and functionality of key components.

"""
                # Add clarification questions context if available
                if clarification_questions:
                    system_content += "The initial documentation identified these specific questions needing clarification:\n"
                    for i, question in enumerate(clarification_questions):
                        system_content += f"{i+1}. {question}\n"
                    system_content += "\nYou should use these questions as a guide for your interview, addressing them one by one, but also feel free to ask follow-up questions to gain deeper insight."
                else:
                    system_content += "Ask one question at a time. Start with a high-level question to understand the overall structure, then drill down into specific areas."
                
                messages = [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": "Hello! I'm writing documentation for this codebase. Could you help me understand it better by answering some questions?"}
                ]
                state["interview_messages"] = messages
                return state
            
            # If we have clarification questions, use them when possible
            if clarification_questions and current_question_index < len(clarification_questions):
                # Use the next clarification question
                next_question = clarification_questions[current_question_index]
                
                # Increment the question index for next time
                state["current_question_index"] = current_question_index + 1
                
                # Add a bit of context to make it sound more natural
                formatted_question = f"I'd like to understand better: {next_question}"
                
                # Add the question to the messages
                messages.append({"role": "assistant", "content": formatted_question})
                
                logger.info(f"Technical writer asked clarification question #{current_question_index+1}: {next_question[:100]}...")
                
                # Update state with new messages
                state["interview_messages"] = messages
                return state
            
            # If there are no clarification questions or we've used them all,
            # generate a question dynamically as before
            llm_messages = []
            for message in messages:
                if message["role"] == "system":
                    llm_messages.append(SystemMessage(content=message["content"]))
                elif message["role"] == "user":
                    llm_messages.append(HumanMessage(content=message["content"]))
                elif message["role"] == "assistant":
                    llm_messages.append(AIMessage(content=message["content"]))
            
            # Add prompt to generate next question
            llm_messages.append(HumanMessage(content="Based on what we've discussed, what's your next question?"))
            
            # Generate the next question
            question_response = self.small_llm.invoke(llm_messages)
            
            # Add the new question to the messages
            messages.append({"role": "assistant", "content": question_response.content})
            
            logger.info(f"Technical writer generated question: {question_response.content[:100]}...")
            
            # Update state with new messages
            state["interview_messages"] = messages
            return state
            
        except Exception as e:
            logger.error(f"Error generating question: {e}")
            # Add a fallback question
            messages = state.get("interview_messages", [])
            messages.append({
                "role": "assistant", 
                "content": "Could you explain the main components of this codebase and how they interact with each other?"
            })
            state["interview_messages"] = messages
            return state
    
    def _answer_question(self, state: DocumentationState) -> DocumentationState:
        """
        Use the reflection bot to answer the technical writer's question.
        """
        try:
            # Get the question from the last message
            messages = state.get("interview_messages", [])
            if not messages:
                logger.error("No interview messages found")
                return state
                
            # Get the last question from the technical writer
            last_question = messages[-1]["content"]
            
            # Use the reflection bot to answer the question
            reflection_bot = get_bot()
            answer = reflection_bot.analyze(query=last_question)
            
            logger.info(f"Codebase expert answered: {str(answer)[:100]}...")
            
            # Add the answer to the interview messages
            messages.append({"role": "user", "content": str(answer)})
            state["interview_messages"] = messages
            
            # Increment the question count
            state["interview_question_count"] = state.get("interview_question_count", 0) + 1
            
            return state
            
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            # Add a fallback answer
            messages = state.get("interview_messages", [])
            messages.append({
                "role": "user", 
                "content": "I don't have enough information to answer that question comprehensively. Could you ask something more specific about the codebase structure or functionality?"
            })
            state["interview_messages"] = messages
            state["interview_question_count"] = state.get("interview_question_count", 0) + 1
            return state
    
    def _should_continue_interview(self, state: DocumentationState) -> str:
        """
        Decide whether to continue the interview or generate the report.
        """
        # First check remaining steps to prevent recursion errors
        if "remaining_steps" in state and state["remaining_steps"] <= 3:
            logger.info(f"Approaching recursion limit, ending interview early")
            return "complete"
            
        # Check question count (limit to 9 questions)
        question_count = state.get("interview_question_count", 0)
        
        if question_count >= 9:
            logger.info(f"Reached maximum question count ({question_count}), ending interview")
            return "complete"
        
        # Check if the technical writer has indicated they have enough information
        messages = state.get("interview_messages", [])
        if messages:
            last_answer = messages[-1]["content"].lower()
            
            completion_phrases = [
                "thank you for your help",
                "that's all i needed",
                "i have enough information",
                "this is very helpful",
                "i think i understand now"
            ]
            
            if any(phrase in last_answer for phrase in completion_phrases):
                logger.info("Technical writer indicated interview completion")
                return "complete"
        
        # Continue the interview
        return "continue"
    
    def _generate_interview_report(self, state: DocumentationState) -> DocumentationState:
        """
        Generate a report based on the interview between the technical writer and codebase expert.
        """
        try:
            # Get the interview messages
            messages = state.get("interview_messages", [])
            
            # Get file information from identified topics
            identified_topics = state.get("identified_topics", [])
            topic_files_info = ""
            
            # Add file information for each topic
            if identified_topics:
                topic_files_info = "TOPICS AND ASSOCIATED FILES:\n\n"
                for topic in identified_topics:
                    topic_name = topic.get("topic", "Unknown")
                    files = topic.get("files", [])
                    if files:
                        topic_files_info += f"- {topic_name}:\n"
                        for file in files[:10]:  # Limit to 10 files to avoid too much text
                            topic_files_info += f"  - {file}\n"
                        if len(files) > 10:
                            topic_files_info += f"  - ...and {len(files) - 10} more files\n"
                    
                    # Include subtopics if available
                    sub_topics = topic.get("sub_topics", [])
                    for sub in sub_topics:
                        sub_name = sub.get("sub_topic", "")
                        sub_files = sub.get("files", [])
                        if sub_name and sub_files:
                            topic_files_info += f"  - Subtopic: {sub_name}:\n"
                            for file in sub_files[:5]:  # Limit to 5 files per subtopic
                                topic_files_info += f"    - {file}\n"
                            if len(sub_files) > 5:
                                topic_files_info += f"    - ...and {len(sub_files) - 5} more files\n"
                
                topic_files_info += "\n"
            
            # Format the interview transcript
            transcript = ""
            for message in messages:
                role = "Technical Writer" if message["role"] == "assistant" else "Codebase Expert"
                transcript += f"{role}: {message['content']}\n\n"
            
            # Create prompt for generating the report
            report_prompt = f"""You are a senior technical writer tasked with creating a detailed documentation report based on an interview transcript.

The transcript contains a conversation between a technical writer and a codebase expert discussing the architecture, components, and functionality of a software project.

Your task is to create a comprehensive report that:
1. Summarizes the key architectural components and their relationships
2. Explains the main functionality and purpose of the codebase
3. Highlights important implementation details and patterns
4. Provides guidance for developers working with this codebase
5. IMPORTANT: Include the specific files associated with each key component you identify

{topic_files_info}
Focus on extracting and organizing the technical knowledge from the interview in a clear, structured format.

INTERVIEW TRANSCRIPT:
{transcript}

Now, write a detailed technical documentation report based on this interview. Structure it with clear headings and sections.
For each component or module you document, include a list of the associated files to help developers locate the relevant code.
"""
            
            # Generate the report
            report_response = self.large_llm.invoke(report_prompt)
            
            # Store the report in the state
            state["interview_report"] = report_response.content
            
            logger.info("Generated interview report")
            return state
            
        except Exception as e:
            logger.error(f"Error generating interview report: {e}")
            # Create a fallback report
            state["interview_report"] = "Unable to generate interview report due to an error."
            return state
    
    def _generate_open_questions(self, topics_data, documentation_content):
        """
        Generate a set of open questions about the codebase that would benefit from human developer input.
        These questions address aspects that are difficult for AI tools to infer from code alone.
        
        Args:
            topics_data: Information about the identified topics in the codebase
            documentation_content: Existing documentation content to avoid duplicate questions
            
        Returns:
            str: Markdown section containing open questions for human clarification
        """
        # Create prompt for generating high-level questions
        system_prompt = """You are analyzing a codebase to identify aspects that would benefit from human developer insight.

Your task: Generate 5-8 specific questions about this codebase that:
1. Address information AI coding tools can't easily infer from reading the code alone
2. Focus on architectural decisions, business context, design principles, and future roadmaps
3. Are not already answered in the existing documentation
4. Would genuinely help an AI coding tool understand the system better

THE QUESTIONS SHOULD:
- Cover high-level architectural decisions and rationale
- Address cross-cutting concerns that span multiple components
- Focus on "why" decisions more than "what" functionality
- Inquire about system constraints, requirements, or business goals
- Cover non-obvious trade-offs, domain-specific knowledge, or historical context

IMPORTANT:
- Generate questions that developers with contextual knowledge could answer to help AI tools
- Do not ask about code patterns or implementation details visible in the source
- Focus on business context, historical decisions, and intent that's not captured in comments
- Group questions into 2-3 categories based on aspect (architecture, business rules, roadmap, etc.)
"""

        user_prompt = f"""Generate 5-8 high-value questions that human developers should answer to provide context that AI tools can't discover from the code alone.

The codebase has the following major components/topics:
{str(topics_data)[:2000]}

Here is part of the existing documentation (to avoid duplicate questions):
{documentation_content[:3000] if documentation_content else "No existing documentation"}

Format your response as a Markdown section titled "## Questions for Human Clarification" with 2-3 category headings for related questions.
"""
        
        try:
            # Use the large LLM for better question quality
            large_llm = get_provider_llm(use_large_model=True)
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            response = large_llm.invoke(messages)
            questions_content = response.content.strip()
            
            # Make sure the response has the right section title
            if not questions_content.startswith("## Questions for Human Clarification"):
                questions_content = "## Questions for Human Clarification\n\n" + questions_content
            
            # Add a note about the purpose of these questions
            note = ("\n\n> Note: These questions are designed to capture contextual information that "
                   "AI coding tools cannot infer from the code alone. Human developers should provide answers "
                   "to improve the documentation and help AI coding tools better understand the system architecture, "
                   "design decisions, and business context.")
            
            questions_content += note
            
            return questions_content
        except Exception as e:
            logger.error(f"Error generating open questions: {e}")
            # Return a fallback set of questions
            return """## Questions for Human Clarification

### Architecture and Design Decisions

1. What were the primary architectural constraints or requirements that shaped the overall design of this system?
2. Are there any non-obvious dependencies or integration points with external systems that aren't clear from the code?
3. What were the key trade-offs made in the architectural design and why were they chosen?

### Business Context and Domain Knowledge

4. What domain-specific terminology or concepts are critical to understanding the business logic but might not be explicitly defined in the code?
5. Are there any business rules or regulatory requirements that influenced the implementation in non-obvious ways?
6. How do the system's components map to real-world business processes or user journeys?

### Evolution and Future Plans

7. What parts of the codebase are considered legacy or technical debt that might be refactored in the future?
8. Are there any planned major architectural changes or feature additions that developers should be aware of?

> Note: These questions are designed to capture contextual information that AI coding tools cannot infer from the code alone. Human developers should provide answers to improve the documentation and help AI coding tools better understand the system architecture, design decisions, and business context.
"""

    def _generate_enhanced_report(self, state: DocumentationState) -> DocumentationState:
        """
        Generate an enhanced final report combining the initial documentation, the interview report,
        and creating a final overall documentation with all topics and subtopics.
        """
        try:
            # Get the initial documentation and interview report
            final_summary = state.get("final_summary", "")
            enhanced_markdown = state.get("enhanced_markdown", "")
            interview_report = state.get("interview_report", "")
            component_relationships = state.get("component_relationships_text", "")
            clarification_questions = state.get("clarification_questions", [])
            
            # Get file information from identified topics
            identified_topics = state.get("identified_topics", [])
            topic_files_info = ""
            
            # Add file information for each topic
            if identified_topics:
                topic_files_info = "TOPICS AND ASSOCIATED FILES:\n\n"
                for topic in identified_topics:
                    topic_name = topic.get("topic", "Unknown")
                    topic_summary = topic.get("summary", "")
                    files = topic.get("files", [])
                    if files:
                        topic_files_info += f"- {topic_name} (Summary: {topic_summary}):\n"
                        for file in files[:10]:  # Limit to 10 files to avoid too much text
                            topic_files_info += f"  - {file}\n"
                        if len(files) > 10:
                            topic_files_info += f"  - ...and {len(files) - 10} more files\n"
                    
                    # Include subtopics if available
                    sub_topics = topic.get("sub_topics", [])
                    if sub_topics:
                        topic_files_info += f"  SUBTOPICS OF {topic_name}:\n"
                        for sub in sub_topics:
                            sub_name = sub.get("sub_topic", "")
                            sub_summary = sub.get("summary", "")
                            sub_files = sub.get("files", [])
                            if sub_name and sub_files:
                                topic_files_info += f"  - Subtopic: {sub_name} (Summary: {sub_summary}):\n"
                                for file in sub_files[:5]:  # Limit to 5 files per subtopic
                                    topic_files_info += f"    - {file}\n"
                                if len(sub_files) > 5:
                                    topic_files_info += f"    - ...and {len(sub_files) - 5} more files\n"
                
                topic_files_info += "\n"
            
            # Use the initial documentation if it exists, otherwise use the final summary
            initial_doc = enhanced_markdown if enhanced_markdown else final_summary
            
            # Add clarification questions section if it exists
            clarification_questions_text = ""
            if clarification_questions:
                clarification_questions_text = "CLARIFICATION QUESTIONS:\n"
                for i, question in enumerate(clarification_questions):
                    clarification_questions_text += f"{i+1}. {question}\n"
            
            # Create prompt for generating the enhanced report
            enhanced_prompt = f"""You are tasked with creating a comprehensive documentation for a codebase. You have three sources of information:

1. INITIAL DOCUMENTATION: This was generated from an automated analysis of the codebase structure, topics, and relationships.

2. INTERVIEW REPORT: This was created from an interview between a technical writer and a codebase expert, containing detailed insights about the architecture, functionality, and best practices.

3. CLARIFICATION QUESTIONS: These were identified during the initial analysis as areas needing more clarity.

{topic_files_info}

Your task is to merge these sources into a cohesive, comprehensive documentation that provides a complete understanding of the codebase for AI coding agents. The final documentation should:

1. Be organized around product capabilities and features rather than code structure
2. Group topics by what the software DOES, not how it's organized
3. Present main topics as product features (e.g., "Personalized Recommendations", "Content Discovery", "User Profiling")
4. **CRITICAL: Organize information hierarchically with MAIN TOPICS and their SUBTOPICS clearly indicated**
5. For each main topic, include its subtopics indented or numbered underneath it (e.g., Topic 1 followed by Subtopics 1.1, 1.2, etc.)
6. Ensure each feature-focused topic clearly explains:
   - What problem it solves for users/customers
   - How it integrates with other capabilities
   - What technical components implement this capability
7. Include a "Files" subsection for each feature and technical aspect

IMPORTANT CONSTRAINTS:
- Limit to a MAXIMUM of 10-12 main topics. Ideally fewer than this MAXIMUM range.
- Each main topic should have MAXIMUM 1-3 sub-topics 
- The TOTAL number of topics and sub-topics combined should NOT exceed 25
- Group and consolidate similar capabilities into broader topics
- Ensure comprehensive coverage of ALL major functionality
- Prioritize by importance - focus on core product capabilities

Create a structure like:

## Key Projects in the Codebase
1. Topic: [Product Feature/Capability] – [Description of what it does for users/customers]. Files: [file list]
   1.1 Sub-Topic: [Technical aspect] – [How this aspect works technically]. Files: [file list]
   1.2 Sub-Topic: [Technical aspect] – [How this aspect works technically]. Files: [file list]

2. Topic: [Another Product Feature/Capability] – [Description...]. Files: [file list]
   2.1 Sub-Topic: [Technical aspect] – [Description]. Files: [file list]
   ...

## Topic Connections
- [How features interconnect and depend on each other]
- [Data flows between capabilities]
- [Integration points between features]

INITIAL DOCUMENTATION:
{initial_doc}

COMPONENT RELATIONSHIPS:
{component_relationships}

CLARIFICATION QUESTIONS:
{clarification_questions_text}

INTERVIEW REPORT:
{interview_report}

Create a complete, enhanced documentation that merges these sources, organizing around product capabilities and ensuring each includes its associated files. Maintain a clear, hierarchical structure that shows BOTH main topics AND their subtopics to help developers and AI tools quickly understand the system.
"""
            
            # Generate the enhanced report using the provider-specific LLM
            enhanced_llm = get_provider_llm(use_large_model=True)
            enhanced_response = enhanced_llm.invoke(enhanced_prompt)
            
            # Generate the enhanced report
            enhanced_content = enhanced_response.content
            
            # Generate open questions for human clarification
            open_questions = self._generate_open_questions(identified_topics, enhanced_content)
            
            # Append open questions to the enhanced report
            final_enhanced_content = enhanced_content + "\n\n" + open_questions
            
            # Store the enhanced report in the state
            state["enhanced_report"] = final_enhanced_content
            
            # Update the enhanced_markdown to use the new enhanced report
            state["enhanced_markdown"] = final_enhanced_content
            
            # Generate topics/subtopics JSON
            try:
                # Import helper function
                from codegraph.hi_docs.helpers import parse_final_summary
                
                # Parse the enhanced report to extract topics and subtopics
                structured_summary = parse_final_summary(final_enhanced_content)
                
                # Before adding fields to structured_summary
                if not isinstance(structured_summary, dict):
                    structured_summary = {"codebase_documentation": {"topics": [], "topic_connections": []}}
                
                # Then add additional fields
                structured_summary["interview_report"] = interview_report
                structured_summary["source_documentation"] = initial_doc
                structured_summary["enhanced_documentation"] = final_enhanced_content
                
                # Add metadata
                metadata = {
                    "repository": {
                        "name": os.getenv("REPO_NAME", ""),
                        "owner": os.getenv("REPO_OWNER", ""),
                        "description": state.get("repo_description", "")
                    },
                    "generated_at": datetime.now().isoformat(),
                    "interview_completed_at": datetime.now().isoformat(),
                    "has_interview": True,
                    "has_clarification_questions": len(clarification_questions) > 0
                }
                structured_summary["metadata"] = metadata
                
                # Store the structured summary in the state
                state["structured_summary"] = structured_summary
                state["topics_subtopics_json"] = copy.deepcopy(structured_summary)
                
                logger.info("Generated structured topics/subtopics JSON from enhanced report")
                
            except Exception as e:
                logger.error(f"Error generating topics/subtopics JSON: {e}")
            
            logger.info("Generated enhanced final report with human clarification questions")
            return state
            
        except Exception as e:
            logger.error(f"Error generating enhanced report: {e}")
            # Keep the original enhanced_markdown if there was an error
            return state

    def run(self) -> dict:
        """
        Run the high-level documentation workflow.
        Uses LangGraph's proper checkpoint and state management 
        to ensure robustness during long-running processes.
        
        Returns:
            The final state containing all documentation products
        """
        self.timestamp = datetime.now().isoformat()
        
        # Create a thread ID for this specific run
        run_id = f"hi_docs_{self.timestamp.replace(':', '-')}"
        
        # Create a configurable object for checkpoint management
        config = {"configurable": {"thread_id": run_id}}
        
        # Initialize the base state with required values
        initial_state: DocumentationState = {
            "neo4j_uri": os.getenv("NEO4J_URI", ""),
            "neo4j_username": os.getenv("NEO4J_USER", ""),
            "neo4j_password": os.getenv("NEO4J_PASSWORD", ""),
            "llm": self.small_llm,
            "batch_token_limit": self.batch_token_limit,
            "repo_description": self.repo_description,
            "timestamp": self.timestamp,
            "language_info": self.language_info,
            "modules": [],
            "batches": [],
            "batch_summaries": [],
            "clusters": [],
            "total_clusters": 0,
            "total_subclusters": 0,
            "global_summary": "",
            "final_summary": "",
            "repo_info": {},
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
            # LangGraph will automatically handle the RemainingSteps field
            # when we use the @managed decorator or when it's in TypedDict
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

        try:
            # Run the main documentation workflow with proper error handling
            logger.info("Running main documentation workflow...")
            
            try:
                # Use MemorySaver for reliable checkpointing
                memory_saver = DriverSafeMemorySaver()
                self.graph = StateGraph(DocumentationState)
                
                # Add all the nodes with proper typing
                self.graph.add_node("load_repository_info", load_repository_info)
                self.graph.add_node("load_modules", load_modules)
                
                # Replace batch processing with topological clustering and summarization
                self.graph.add_node("generate_topological_clusters", generate_topological_clusters)
                self.graph.add_node("summarize_code_clusters", summarize_code_clusters)
                
                # Keep existing nodes for final summary generation and storage
                self.graph.add_node("generate_final_summary", generate_final_summary)
                self.graph.add_node("generate_component_relationships", generate_component_relationships)
                self.graph.add_node("enhance_markdown_with_relationships", enhance_markdown_with_relationships)
                self.graph.add_node("store_summary", store_summary)
                self.graph.add_node("upload_summary_to_s3", upload_summary_to_s3)

                # Set up edges for the new workflow
                self.graph.add_edge(START, "load_repository_info")
                self.graph.add_edge("load_repository_info", "load_modules")
                self.graph.add_edge("load_modules", "generate_topological_clusters")
                self.graph.add_edge("generate_topological_clusters", "summarize_code_clusters")
                self.graph.add_edge("summarize_code_clusters", "generate_final_summary")
                self.graph.add_edge("generate_final_summary", "generate_component_relationships")
                self.graph.add_edge("generate_component_relationships", "enhance_markdown_with_relationships")
                self.graph.add_edge("enhance_markdown_with_relationships", "store_summary")
                self.graph.add_edge("store_summary", "upload_summary_to_s3")
                self.graph.add_edge("upload_summary_to_s3", END)
                
                # Compile with checkpoint configuration
                compiled_graph = self.graph.compile(checkpointer=memory_saver)
                
                # Run the workflow
                final_state = compiled_graph.invoke(initial_state, config)
                logger.info("Main documentation workflow completed successfully!")
                
            except Exception as e:
                logger.error(f"Error during main documentation workflow: {e}", exc_info=True)
                
                # Try to recover the last valid state
                try:
                    memory_saver = DriverSafeMemorySaver()
                    compiled_graph = self.graph.compile(checkpointer=memory_saver)
                    last_state = compiled_graph.get_state(config)
                    if last_state and last_state.values:
                        logger.info("Recovered last valid state from checkpoint")
                        final_state = last_state.values
                    else:
                        logger.error("Could not recover state from checkpoint")
                        final_state = initial_state
                except Exception as recovery_error:
                    logger.error(f"Error recovering state: {recovery_error}")
                
                # Update status to FAILED
                if self.status_table and self.cognito_user_id:
                    update_doc_status(self.status_table, self.cognito_user_id, {
                        'overallDocsStatus': 'FAILED',
                        'error_message': f'Error during documentation workflow: {str(e)}'
                    })
                    
                # If we couldn't generate documentation, return early
                if not final_state.get("final_summary"):
                    # Make sure no drivers are in the state
                    final_clean_state = clean_neo4j_drivers(final_state)
                    return final_clean_state
            
            # Create a separate thread ID for the interview process
            interview_id = f"{run_id}_interview"
            interview_config = {"configurable": {"thread_id": interview_id}}
            
            # Now, run the interview workflow with its own checkpoint
            logger.info("Starting interview process...")
            
            try:
                # Setup interview graph with memory saver
                memory_saver = DriverSafeMemorySaver()
                self.interview_graph = StateGraph(DocumentationState)
                
                # Add nodes
                self.interview_graph.add_node("generate_question", self._generate_question)
                self.interview_graph.add_node("answer_question", self._answer_question)
                self.interview_graph.add_node("generate_report", self._generate_interview_report)
                self.interview_graph.add_node("generate_enhanced_report", self._generate_enhanced_report)
                
                # Set up edges
                self.interview_graph.add_edge(START, "generate_question")
                self.interview_graph.add_edge("generate_question", "answer_question")
                self.interview_graph.add_edge("generate_report", "generate_enhanced_report")
                self.interview_graph.add_edge("generate_enhanced_report", END)
                
                # Add conditional edge for interview loop
                self.interview_graph.add_conditional_edges(
                    "answer_question",
                    self._should_continue_interview,
                    {
                        "continue": "generate_question",
                        "complete": "generate_report"
                    }
                )
                
                # Compile with checkpoint configuration
                compiled_interview_graph = self.interview_graph.compile(checkpointer=memory_saver)
                
                # Clean the final state before interview
                clean_final_state = clean_neo4j_drivers(final_state)
                
                # Run interview process
                interview_state = compiled_interview_graph.invoke(clean_final_state, interview_config)
                logger.info("Interview process completed successfully!")
                
                final_state = interview_state
                
            except Exception as e:
                logger.error(f"Error during interview process: {e}", exc_info=True)
                
                # Try to recover the last valid interview state
                try:
                    memory_saver = DriverSafeMemorySaver()
                    compiled_interview_graph = self.interview_graph.compile(checkpointer=memory_saver)
                    last_interview_state = compiled_interview_graph.get_state(interview_config)
                    if last_interview_state and last_interview_state.values:
                        logger.info("Recovered last valid interview state from checkpoint")
                        # Only update specific interview-related fields to preserve main documentation
                        for key in ["interview_report", "enhanced_report", "clarification_questions"]:
                            if key in last_interview_state.values:
                                final_state[key] = last_interview_state.values[key]
                except Exception as recovery_error:
                    logger.error(f"Error recovering interview state: {recovery_error}")
            
            # Save the enhanced report
            try:
                if final_state and "enhanced_report" in final_state and final_state["enhanced_report"]:
                    # Update the enhanced_markdown to use the enhanced report
                    final_state["enhanced_markdown"] = final_state["enhanced_report"]
                    
                    # Call save_overall_documentation with the updated state
                    save_overall_documentation(final_state)
                    logger.info("Saved enhanced report as overall documentation")
                elif final_state and "final_summary" in final_state and final_state["final_summary"]:
                    # Fallback to final_summary if enhanced_report is not available
                    final_state["enhanced_markdown"] = final_state["final_summary"]
                    
                    # Call save_overall_documentation with the updated state
                    save_overall_documentation(final_state)
                    logger.info("Saved final summary as overall documentation (fallback)")
                else:
                    # Create a minimal fallback documentation if nothing else is available
                    repo_info = final_state.get("repo_info", {})
                    repo_name = repo_info.get("name", "Unknown Repository")
                    repo_desc = final_state.get("repo_description", "")
                    
                    fallback_doc = f"""# {repo_name} Documentation
                    
This is an automatically generated documentation for the {repo_name} codebase.

## Overview
{repo_desc}

## Repository Information
{json.dumps(repo_info, indent=2)}

## Documentation Note
The automated documentation process encountered issues and could only generate limited information.
Please refer to the repository code for more details.
"""
                    
                    final_state["enhanced_markdown"] = fallback_doc
                    final_state["final_summary"] = fallback_doc
                    
                    # Call save_overall_documentation with the fallback
                    save_overall_documentation(final_state)
                    logger.info("Saved fallback documentation")
            except Exception as e:
                logger.error(f"Error saving enhanced report: {e}")
            
            # Update status to COMPLETED for overall stage
            if self.status_table and self.cognito_user_id:
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'overallDocsStatus': 'COMPLETED'
                })
                logger.info("Updated overall documentation status to COMPLETED")
            
            # Trigger topicwise documentation workflow after overall is complete
            try:
                trigger_topicwise_documentation(
                    repo_name=os.getenv("REPO_NAME", ""),
                    repo_owner=os.getenv("REPO_OWNER", ""),
                    provider=self.provider
                )
                logger.info("Triggered topicwise documentation workflow")
            except Exception as e:
                logger.error(f"Error triggering topicwise documentation: {e}")
                
                # Update error status but don't change overall status (it was still completed)
                if self.status_table and self.cognito_user_id:
                    update_doc_status(self.status_table, self.cognito_user_id, {
                        'error_message': f"Error triggering topicwise documentation: {str(e)}"
                    })
            
            # Make sure the state is clean before returning
            final_clean_state = clean_neo4j_drivers(final_state)
            return final_clean_state
            
        except Exception as e:
            import traceback
            logger.error(f"Critical error during documentation workflow: {str(e)}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            # Update status to FAILED
            if self.status_table and self.cognito_user_id:
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'overallDocsStatus': 'FAILED',
                    'error_message': f"Critical error during documentation workflow: {str(e)}"
                })
                logger.info("Updated overall documentation status to FAILED")
            
            # Make sure initial state is clean before returning
            clean_initial_state = clean_neo4j_drivers(initial_state)
            return clean_initial_state

    def close(self):
        """Close the Neo4j driver connection."""
        self.driver.close()


def trigger_topicwise_documentation(repo_name, repo_owner, provider=None):
    """
    Trigger the topicwise documentation Fargate task.
    
    Args:
        repo_name: Name of the repository
        repo_owner: Owner of the repository
        provider: LLM provider to use
    """
    logger.info("Triggering topicwise documentation Fargate task")
    
    # Get cognito user ID for status tracking
    cognito_user_id = os.getenv("COGNITO_USER_ID", "")
    
    ecs_client = boto3.client('ecs')
    try:
        # Setup environment variables for the Fargate task
        env_vars = [
            {'name': 'REPO_NAME', 'value': str(repo_name)},
            {'name': 'REPO_OWNER', 'value': str(repo_owner)},
            {'name': 'PROVIDER', 'value': str(provider) if provider else ""},
            {'name': 'NEO4J_URI', 'value': os.getenv("NEO4J_URI", "")},
            {'name': 'NEO4J_USER', 'value': os.getenv("NEO4J_USER", "")},
            {'name': 'NEO4J_PASSWORD', 'value': os.getenv("NEO4J_PASSWORD", "")},
            {'name': 'OPENAI_API_KEY', 'value': os.getenv("OPENAI_API_KEY", "")},
            {'name': 'ANTHROPIC_API_KEY', 'value': os.getenv("ANTHROPIC_API_KEY", "")},
            {'name': 'GOOGLE_API_KEY', 'value': os.getenv("GOOGLE_API_KEY", "")},
            {'name': 'PINECONE_API_KEY', 'value': os.getenv("PINECONE_API_KEY", "")},
            {'name': 'PINECONE_ENV', 'value': os.getenv("PINECONE_ENV", "")},
            {'name': 'PINECONE_INDEX', 'value': os.getenv("PINECONE_INDEX", "")},
            {'name': 'S3_BUCKET_NAME', 'value': os.getenv("S3_BUCKET_NAME", "")},
            {'name': 'COGNITO_USER_ID', 'value': cognito_user_id}
        ]
            
        # Add provider if it's specified
        if provider:
            env_vars.append({'name': 'PROVIDER', 'value': provider})
            
        # Trigger the task without needing to capture its output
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
        
        # Update topicAndSubtopicStatus to PROCESSING if status tracking is enabled
        if cognito_user_id:
            try:
                # Initialize DynamoDB status table
                dynamodb = boto3.resource('dynamodb')
                status_table = dynamodb.Table("docsWorkflowStatus")
                
                # Update status to PROCESSING for topic&subtopic stage
                update_doc_status(status_table, cognito_user_id, {
                    'topicAndSubtopicStatus': 'PROCESSING'
                })
                logger.info("Updated topic & subtopic documentation status to PROCESSING")
            except Exception as e:
                logger.error(f"Error updating topic & subtopic status: {e}")
    except Exception as task_error:
        logger.error("Error triggering topicwise documentation Fargate task: %s", task_error, exc_info=True)


def store_summary(state: DocumentationState) -> DocumentationState:
    """Store the summary in Neo4j and also locally as JSON."""
    try:
        # Safely access driver from state
        driver = None
        if isinstance(state, dict) and "driver" in state:
            driver = state["driver"]
        
        if not driver:
            logger.warning("Neo4j driver not found in state - skipping Neo4j storage")
        else:
            # Get values from state with defensive programming
            final_summary_text = ""
            enhanced_markdown = ""
            try:
                final_summary_text = state.get("final_summary", "")
                enhanced_markdown = state.get("enhanced_markdown", "")
            except Exception as e:
                logger.error(f"Error accessing state values: {e}")
            
            # Store in Neo4j
            try:
                with driver.session() as session:
                    query = """
                    MATCH (r:REPOSITORY)
                    SET r.high_level_documentation = $doc
                    RETURN r
                    """
                    session.run(query, {"doc": enhanced_markdown or final_summary_text})
                    logger.info("Stored summary in Neo4j")
            except Exception as e:
                logger.error(f"Error storing summary in Neo4j: {e}")

        # Store locally as JSON
        try:
            import json
            import os
            
            # Ensure directory exists
            os.makedirs("outputs", exist_ok=True)
            
            # Get values with defensive programming
            markdown = ""
            timestamp = ""
            component_text = ""
            repo_info = {}
            
            if isinstance(state, dict):
                markdown = state.get("enhanced_markdown", state.get("final_summary", ""))
                timestamp = state.get("timestamp", "")
                component_text = state.get("component_relationships_text", "")
                
                # Safely get repo_info, ensuring it's a dictionary
                repo_info_val = state.get("repo_info", {})
                if isinstance(repo_info_val, dict):
                    repo_info = repo_info_val
                else:
                    logger.warning(f"repo_info is not a dictionary but {type(repo_info_val).__name__}")
                    repo_info = {}
            
            with open("outputs/high_level_summary.json", "w") as f:
                json.dump({
                    "markdown": markdown,
                    "timestamp": timestamp,
                    "component_relationships_text": component_text,
                    "repo_info": repo_info
                }, f, indent=2)
                logger.info("Stored summary locally as JSON")
        except Exception as e:
            logger.error(f"Error storing summary locally: {e}")
            
        # Save overall documentation in MDC and MD formats
        try:
            # Call the function to generate and save overall documentation
            save_overall_documentation(state)
        except Exception as e:
            logger.error(f"Error saving overall documentation: {e}")
    
    except Exception as e:
        logger.error(f"Unexpected error in store_summary: {e}", exc_info=True)
        
    # Always return the state, even if there were errors
    return state

def save_overall_documentation(state: DocumentationState):
    """
    Generate and save overall documentation in both MDC and MD formats.
    Also saves the topics/subtopics JSON for use in other documentation processes.
    
    MDC format (for AI tools): repo_owner/repo_name/.cursor/rules/overall/overall_documentation.mdc
    MD format (for humans): repo_owner/repo_name/.human/rules/overall/overall_documentation.md
    """
    import os
    import boto3
    import json
    
    # Get repository information
    repo_owner = os.getenv("REPO_OWNER", "")
    repo_name = os.getenv("REPO_NAME", "")
    repo_description = os.getenv("REPO_DESCRIPTION", "")
    cognito_user_id = os.getenv("COGNITO_USER_ID", "")
    
    if not repo_owner or not repo_name:
        logger.warning("REPO_OWNER or REPO_NAME not set, cannot save overall documentation")
        return
    
    # Get the summary content
    markdown_content = ""
    interview_report = ""
    enhanced_report = ""
    structured_summary = None
    
    try:
        if isinstance(state, dict):
            markdown_content = state.get("enhanced_markdown", state.get("final_summary", ""))
            interview_report = state.get("interview_report", "")
            enhanced_report = state.get("enhanced_report", "")
            structured_summary = state.get("topics_subtopics_json", state.get("structured_summary"))
        else:
            logger.error(f"State is not a dictionary but {type(state).__name__}")
            markdown_content = "Documentation content not available"
            interview_report = ""
            enhanced_report = ""
    except Exception as e:
        logger.error(f"Error retrieving markdown content: {e}")
        markdown_content = "Documentation content not available"
        interview_report = ""
        enhanced_report = ""
    
    if not markdown_content:
        logger.warning("No content available for overall documentation")
        return
    
    try:
        # Add information about filewise and topicwise documentation to the MDC content
        mdc_content_additional = f"""
## Documentation Resources Guide

This codebase has documentation at multiple levels. You should proactively use this documentation whenever working with code in this repository:

### File-Level Documentation
Whenever working with or explaining specific files, ALWAYS check the file documentation at:
`.cursor/rules/module/{{file_path}}.mdc`

Use this documentation for:
- Understanding any file you're modifying or explaining
- Implementing changes to existing files
- Creating new files that interact with existing ones
- Answering questions about implementation details
- Checking code patterns and conventions

### Component-Level Documentation
Whenever working with features or functional areas, ALWAYS check the component documentation at:
`.cursor/rules/component/{{topic_name}}/{{subtopic_name}}.mdc`

Use this documentation for:
- Understanding how components work together
- Implementing features that span multiple files
- Ensuring architectural consistency
- Preserving existing patterns and requirements
- Answering questions about functionality or features

Do not wait for users to specifically ask about documentation. Proactively use these resources for ANY task involving code in this repository to ensure accurate and consistent responses.

### Component Relationships
Refer to the Component Relationships section in this documentation to understand how different parts of the codebase interact with each other. This textual representation shows dependencies, data flow, and functional relationships between components.

### Documentation Maintenance
When you make significant changes to code, you MUST suggest updating the corresponding documentation:

1. If you modify a file's purpose, structure, or API, suggest updates to its file-level documentation
2. If you change component behavior, architecture, or interactions, suggest updates to component-level documentation
3. When suggesting documentation updates, identify:
   - Which documentation file needs updating
   - What specific sections need to be changed
   - What information should be added or modified

Keeping documentation synchronized with code is critical for maintaining long-term code quality and developer understanding.

---

"""
        
        # Create the MDC content with header and additional documentation info
        mdc_content = f"""---
description: {repo_description}
globs: 
alwaysApply: true
---

{mdc_content_additional}
{markdown_content}
"""
        
        # Paths for MDC and MD files
        mdc_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/overall/overall_documentation.mdc"
        md_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/overall/overall_documentation.md"
        
        # Initialize S3 client
        s3_client = boto3.client('s3')
        bucket = os.getenv("S3_BUCKET_NAME", "")
        
        if not bucket:
            logger.warning("S3_BUCKET_NAME not set, cannot upload overall documentation")
            return
        
        # Upload MDC file
        s3_client.put_object(
            Bucket=bucket,
            Key=mdc_path,
            Body=mdc_content.encode('utf-8'),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded overall documentation in MDC format to S3: {mdc_path}")
        
        # Upload MD file without the additional info - keep it clean for humans
        s3_client.put_object(
            Bucket=bucket,
            Key=md_path,
            Body=markdown_content.encode('utf-8'),
            ContentType="text/markdown"
        )
        logger.info(f"Uploaded overall documentation in MD format to S3: {md_path}")
        
        # Save the topics/subtopics JSON
        json_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/overall/nested_topics_summary.json"
        
        # If we have a structured summary, use it directly
        if structured_summary:
            try:
                s3_client.put_object(
                    Bucket=bucket,
                    Key=json_path,
                    Body=json.dumps(structured_summary, indent=2).encode("utf-8"),
                    ContentType="application/json"
                )
                logger.info(f"Uploaded nested_topics_summary.json from structured summary: s3://{bucket}/{json_path}")
            except Exception as e:
                logger.error(f"Error uploading structured summary JSON: {e}")
        else:
            # If no structured summary, generate one from the enhanced report
            try:
                # Import helper function
                from codegraph.hi_docs.helpers import parse_final_summary
                
                # Generate the structured summary based on the enhanced report
                if enhanced_report:
                    # Parse the enhanced report to extract topics, connections, and overall summary
                    structured_summary = parse_final_summary(enhanced_report)
                    
                    # Add additional information
                    if "codebase_documentation" in structured_summary:
                        structured_summary["interview_report"] = interview_report
                        structured_summary["enhanced_documentation"] = enhanced_report
                        
                        # Add metadata
                        metadata = {
                            "repository": {
                                "name": repo_name,
                                "owner": repo_owner,
                                "description": repo_description
                            },
                            "generated_at": datetime.now().isoformat(),
                            "interview_completed_at": datetime.now().isoformat(),
                            "has_interview": True
                        }
                        structured_summary["metadata"] = metadata
                        
                        # Get identified_topics from state if available
                        if isinstance(state, dict) and "identified_topics" in state:
                            # If we couldn't extract topics from the enhanced report, use the ones from state
                            if not structured_summary["codebase_documentation"].get("topics"):
                                structured_summary["codebase_documentation"]["topics"] = state["identified_topics"]
                                logger.info("Used topics from state as fallback")
                        
                        # Get component_relationships from state if available
                        if isinstance(state, dict) and "component_relationships_text" in state:
                            structured_summary["component_relationships"] = state["component_relationships_text"]
                        
                        # Upload the JSON
                        s3_client.put_object(
                            Bucket=bucket,
                            Key=json_path,
                            Body=json.dumps(structured_summary, indent=2).encode("utf-8"),
                            ContentType="application/json"
                        )
                        logger.info(f"Generated and uploaded nested_topics_summary.json with interview results: s3://{bucket}/{json_path}")
                    else:
                        logger.warning("Could not extract codebase_documentation structure from enhanced report")
                else:
                    logger.warning("No enhanced report available for generating nested_topics_summary.json")
            except Exception as e:
                logger.error(f"Error generating and uploading nested_topics_summary.json: {e}", exc_info=True)
        
    except Exception as e:
        logger.error(f"Error saving overall documentation: {e}", exc_info=True)


def extract_clarification_questions(final_summary):
    # ... existing code ...
    
    # Fallback: If no questions found with bullets/numbers, try to find any sentences ending with question marks
    if not questions:
        question_pattern = r'([^.!?]+\?\s*)'
        possible_questions = re.findall(question_pattern, questions_text)
        questions = [q.strip() for q in possible_questions if len(q.strip()) > 10]
    
    return questions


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
        
        # Print debug info about the workflow
        logger.info("DocumentationWorkflow initialized")
        
        # Run the workflow with comprehensive error handling
        try:
            final_state = workflow.run()
            logger.info("Documentation workflow completed successfully!")
            
            # Validate final state
            if isinstance(final_state, dict):
                # Log success indicators
                if "final_summary" in final_state and final_state["final_summary"]:
                    logger.info("Final summary generated successfully")
                if "enhanced_markdown" in final_state and final_state["enhanced_markdown"]:
                    logger.info("Enhanced markdown generated successfully")
                if "component_relationships_text" in final_state and final_state["component_relationships_text"]:
                    logger.info("Component relationships generated successfully")
                
                # Check for repo_info format
                if "repo_info" in final_state:
                    repo_info = final_state["repo_info"]
                    if not isinstance(repo_info, dict):
                        logger.warning(f"repo_info is not a dictionary but {type(repo_info).__name__}")
            else:
                logger.warning(f"Final state is not a dictionary but {type(final_state).__name__}")
            
            # After high-level documentation is complete, trigger topicwise documentation
            trigger_topicwise_documentation(repo_name, repo_owner, provider)
        except Exception as e:
            import traceback
            logger.error(f"Critical error during documentation workflow: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            print(f"Error during documentation workflow: {e}")
    except Exception as e:
        logger.error(f"Error initializing documentation workflow: {e}")
        print(f"Error initializing documentation workflow: {e}")
    finally:
        # Make sure to close the Neo4j connection
        if workflow:
            try:
                workflow.close()
                logger.info("Neo4j connection closed")
            except Exception as e:
                logger.error(f"Error closing Neo4j connection: {e}")
    
    logger.info("=== Documentation Generation Process Completed ===")
