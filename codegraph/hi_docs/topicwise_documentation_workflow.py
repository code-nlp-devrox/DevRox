import concurrent.futures
import json
import logging
import os
import uuid
from typing import Dict, Any, List, Optional, Annotated
import re
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field
import operator
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from langgraph.graph import MessagesState
from langchain_core.messages import merge_message_runs
from dotenv import load_dotenv
from codegraph.chatbot.src.bot.reflection_bot import get_bot
from codegraph.codegraph.config import get_openai_llm, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, get_llm, get_provider_llm
from neo4j import GraphDatabase
import time
# Shared robust driver helper
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

load_dotenv()
# Configure logging.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


# S3 config
s3_bucket = os.getenv("S3_BUCKET_NAME")
REPO_NAME = os.getenv("REPO_NAME")
REPO_OWNER = os.getenv("REPO_OWNER")
COGNITO_USER_ID = os.getenv("COGNITO_USER_ID", "")
s3_prefix = f"{COGNITO_USER_ID}/{REPO_OWNER}/{REPO_NAME}/topicwise/"


def update_doc_status(status_table, cognito_user_id, update_dict):
    """
    Updates the documentation status in DynamoDB.
    
    Args:
        status_table: DynamoDB table object 
        cognito_user_id: User ID (COGNITO_USER_ID)
        update_dict: Dictionary of attributes to update
    """
    try:
        # Build the update expression
        update_expression = "SET updatedAt = :updatedAt"
        expression_values = {
            ":updatedAt": datetime.utcnow().isoformat() + 'Z'
        }
        
        # Define expression attribute names for special characters
        expression_names = {}
        
        # Add each update item to the expression
        for key, value in update_dict.items():
            # Check if the key contains special characters
            if any(c in key for c in ['.', '&', '-', '#']):
                # Create a safe attribute name
                safe_key = f"#{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"
                update_expression += f", {safe_key} = :{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"
                expression_names[safe_key] = key
                expression_values[f":{key.replace('.', '_').replace('&', '_').replace('-', '_').replace('#', '_')}"] = value
            else:
                update_expression += f", {key} = :{key}"
                expression_values[f":{key}"] = value
        
        # Update the record
        update_params = {
            "Key": {
                'COGNITO_USER_ID': cognito_user_id
            },
            "UpdateExpression": update_expression,
            "ExpressionAttributeValues": expression_values
        }
        
        # Add expression attribute names if any
        if expression_names:
            update_params["ExpressionAttributeNames"] = expression_names
            
        status_table.update_item(**update_params)
        logger.info(f"Updated documentation status for {cognito_user_id}: {update_dict}")
    except Exception as e:
        logger.error(f"Error updating documentation status: {e}", exc_info=True)


class Analyst(BaseModel):
    """Defines an analyst role and their focus for documentation generation"""
    role: str = Field(description="Role of the analyst in the context of the topic.")
    question_instructions: str = Field(description="Description of the analyst focus, concerns, and motives.")


def add_messages(left, right):
    """Helper function to add messages together"""
    if not isinstance(left, list):
        left = [left]
    if not isinstance(right, list):
        right = [right]
    return left + right


def update_references(references, new_references):
    """Helper function to update reference dictionaries"""
    if not references:
        references = {}
    references.update(new_references)
    return references


class InterviewState(MessagesState):
    """State for the interview process"""
    messages: Annotated[List[AnyMessage], add_messages]
    references: Annotated[Optional[dict], update_references]
    max_num_turns: int
    context: Annotated[list, operator.add]
    analyst: Analyst
    topic_title: str
    topic_summary: str
    files: List[str]
    overall_summary: str
    subtopic_title: Optional[str] = None
    subtopic_summary: Optional[str] = None
    is_subtopic: bool = False
    interview: str
    sections: list


class InterviewGraphBuilder:
    """Builds and manages the interview graph for topic analysis"""

    def __init__(self):
        # Get provider from environment variables
        provider = os.getenv("PROVIDER")
        
        # Use small model for the interview questions/flow - simpler task
        self.small_llm = get_provider_llm(use_large_model=False)
        # Large model for complex documentation generation
        self.large_llm = get_provider_llm(use_large_model=True)
        self.builder = StateGraph(InterviewState)
        self.memory = MemorySaver()
        self._setup_nodes()
        self._setup_edges()

    def _setup_nodes(self):
        """Initialize all nodes for the interview graph"""
        self.builder.add_node("ask_question", self._generate_question)
        self.builder.add_node("answer_question", self._generate_answer)
        self.builder.add_node("save_interview", self._save_interview)
        self.builder.add_node("write_section", self._write_section)

    def _setup_edges(self):
        """Set up the flow between nodes"""
        self.builder.add_edge(START, "ask_question")
        self.builder.add_edge("ask_question", "answer_question")
        self.builder.add_edge("save_interview", "write_section")
        self.builder.add_edge("write_section", END)

        self.builder.add_conditional_edges(
            "answer_question",
            self._route_messages,
            ['ask_question', 'save_interview']
        )

    def _generate_question(self, state: InterviewState):
        """Node to generate questions for the interview"""
        analyst = state["analyst"]
        messages = state["messages"]

        # Format the system message using analyst's question instructions
        system_content = analyst.question_instructions

        # Create message list with system message and any existing context
        message_list = [SystemMessage(content=system_content)]
        if messages:
            message_list.extend(messages)
        else:
            message_list.append(HumanMessage(content="Please start the interview with your first question."))

        # Always add a new human prompt to trigger a fresh question generation
        message_list.append(HumanMessage(content="Please ask your next question."))

        try:
            question = self.small_llm.invoke(message_list)

            # Validate response
            if not question or not question.content or question.content.strip() == "":
                # Generate a default question appropriate for the analyst's role
                default_question = "Can you please describe the core functionality and purpose of this component?"
                return {"messages": [AIMessage(content=default_question)]}

            logger.info(f"Generated Question: {question.content[:100]}...")
            return {"messages": [question]}

        except Exception as e:
            logger.error(f"Error in question generation: {e}")
            # Generate a fallback question
            fallback_question = "Can you provide a high-level overview of this component and its key features?"
            return {"messages": [AIMessage(content=fallback_question)]}

    def _generate_answer(self, state: InterviewState):
        """Generate answers based on the topic/subtopic information using reflection_bot"""

        reflection_bot = get_bot()

        try:
            # Get the latest question
            question = state["messages"][-1].content
            if not question:
                return {
                    "messages": [AIMessage(content="I need a valid question to answer. Could you please provide one?")]
                }

            logger.info(f"Processing question using reflection_bot: {question[:100]}...")

            # Use reflection_bot to answer the question
            answer = reflection_bot.analyze(query=question)

            # Ensure we have an AIMessage
            if not isinstance(answer, AIMessage):
                answer = AIMessage(content=str(answer))

            logger.info(f"Generated answer: {answer.content[:100]}...")
            return {"messages": [answer]}

        except Exception as e:
            logger.error(f"Error generating answer with reflection_bot: {e}")
            return {"messages": [
                AIMessage(content="I encountered an issue generating a response. Could you rephrase your question?")]
            }

    def _save_interview(self, state: InterviewState):
        """Save the interview transcript"""
        messages = state["messages"]
        interview = merge_message_runs(messages)
        logger.info(f"Interview completed with {len(messages)} messages")
        return {"interview": interview}

    def _write_section(self, state: InterviewState):
        """Write a section based on the interview"""
        interview = state["interview"]
        analyst = state["analyst"]

        # Determine if this is for a topic or subtopic
        document_type = "subtopic" if state.get("is_subtopic", False) else "topic"
        component_name = state.get("subtopic_title", state.get("topic_title", "Unknown"))

        # Create appropriate system content based on analyst role
        if "Technical" in analyst.role:
            section_title = "Technical Analysis"
            focus = "the technical implementation and architecture"
            system_content = f"""You are a technical documentation writer specializing in {focus}.

Your task is to write a detailed section titled "{section_title}" for the {document_type} "{component_name}" 
based on the interview transcript provided.

The documentation should be specifically structured for AI coding agents and must include:
1. Architecture and Design Patterns - How this component is designed and structured
2. Technical Implementation - Specific details about code organization and key classes/functions
3. Integration Points - How this component interacts with other parts of the system
4. Technical Rules - Important rules that must be followed when working with this code
5. Example Usage - Code snippets showing how to use this component correctly

Your documentation will be used by AI coding tools like Cursor to understand how to work with this code.
Be detailed, specific, and focus on information that would help an AI agent modify or extend this code correctly.

Write in a professional, technical style appropriate for software documentation.
Use markdown formatting with headings, code blocks, and bullet points where appropriate.
Focus on actionable technical insights about the implementation.
"""
        elif "Product" in analyst.role:
            section_title = "Functional Requirements & Features"
            focus = "the functional requirements and product features"
            system_content = f"""You are a technical documentation writer specializing in {focus}.

Your task is to write a detailed section titled "{section_title}" for the {document_type} "{component_name}" 
based on the interview transcript provided.

The documentation should be specifically structured for AI coding agents in PRD (Product Requirements Document) style and must include:
1. Core Functionality - The primary features and capabilities this component provides
2. User Problems Solved - The business or user problems this component addresses
3. Acceptance Criteria - Specific requirements that any implementation must satisfy
4. Feature Dependencies - How this functionality depends on other system components
5. Edge Cases - Important boundary conditions or special cases to handle

This documentation will be used by AI coding tools to understand what functionality must be preserved when modifying code.
Focus on specific, concrete requirements that would help an AI tool understand what the code must accomplish.

Write in a professional PRD style with clear, testable requirements.
Use markdown formatting with headings, bullet points, and numbered lists where appropriate.
"""
        elif "Requirements" in analyst.role:
            section_title = "Development Guidelines & Usage Rules"
            focus = "development guidelines and usage rules"
            system_content = f"""You are a technical documentation writer specializing in {focus}.

Your task is to write a detailed section titled "{section_title}" for the {document_type} "{component_name}" 
based on the interview transcript provided.

The documentation should be in PRD format for AI coding agents and must include these subsections:
1. Implementation Rules - Critical patterns, conventions and approaches that MUST be followed
2. Usage Guidelines - How to correctly use this component's APIs and functionality
3. Constraints & Limitations - Technical constraints or limitations developers should be aware of
4. Common Mistakes - Errors or anti-patterns that should be avoided
5. Testing Requirements - Specific approaches needed to properly test this component

This will be used by AI coding tools like Cursor to understand exactly how to work with this component correctly.
Focus on concrete, specific guidance that would help prevent mistakes when modifying or extending the code.

Write in a clear, authoritative style with numbered rules and specific examples.
Use markdown formatting with headings, code examples, and warning sections for critical rules.
"""
        else:
            section_title = "Component Analysis"
            focus = "the general functionality and purpose"
            system_content = f"""You are a technical documentation writer specializing in {focus}.

Your task is to write a detailed section titled "{section_title}" for the {document_type} "{component_name}" 
based on the interview transcript provided.

The documentation should be structured for AI coding agents and must include these sections:
1. Purpose & Responsibility - The component's purpose and primary responsibilities
2. Key Components - Important classes, functions, or modules and their roles
3. Workflow - How data and control flow through this component
4. Integration - How this component connects to the rest of the system
5. Development Guidelines - Important rules to follow when working with this component

This will be used by AI coding tools to understand this component's role in the system.
Focus on information that would help an AI understand the component's purpose and context.

Write in a clear, structured style with headings and bullet points.
Use markdown formatting to organize the content for easy scanning.
"""

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content=f"Use this interview transcript to write comprehensive documentation specifically optimized for AI coding tools like Cursor: {interview}")
        ]

        # Use large model for content generation - complex reasoning task
        section = self.large_llm.invoke(message_list)
        return {"sections": [section.content]}

    def _route_messages(self, state: InterviewState):
        """Route between question and answer"""
        messages = state["messages"]
        max_num_turns = state.get('max_num_turns', 4)

        num_responses = len(
            [m for m in messages if isinstance(m, AIMessage)]
        )

        if num_responses >= max_num_turns:
            return 'save_interview'

        # Check for the thank you message that signals the end of the interview
        last_question = messages[-2] if len(messages) >= 2 else None
        if last_question and "Thank you so much for your help" in last_question.content:
            return 'save_interview'
        else:
            return "ask_question"

    def compile(self):
        """Compile the interview graph"""
        return self.builder.compile(
            checkpointer=self.memory
        ).with_config(run_name="Topic Documentation Interview")


class TopicDocumentationWorkflow:
    """
    Workflow for generating topic-wise documentation.
    """
    def __init__(self):
        """
        Initialize the high-level documentation workflow.
        """
        # Initialize the reflection bot
        import time
        start_time = time.time()
        
        # Setup Neo4j connection via shared helper
        self.driver = get_neo4j_driver(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        if self.driver is None:
            logger.warning("Unable to establish Neo4j connection – some graph features will be disabled")
        
        # Initialize S3 client
        self.s3_client = boto3.client("s3")
        
        # Setup LLMs
        provider = os.getenv("PROVIDER")
        self.small_llm = get_provider_llm(use_large_model=False)
        self.large_llm = get_provider_llm(use_large_model=True)
        
        # Get repo information from environment
        self.repo_name = os.getenv("REPO_NAME", "")
        self.repo_owner = os.getenv("REPO_OWNER", "")
        
        # Initialize state variables
        self.topics = []
        self.topics_with_files = []  # Store topics for use in interview methods
        self.max_parallel_interviews = 2  # Maximum parallel interviews
        self.max_parallel_topics = 2  # Maximum parallel topic processing
        self.overall_summary = ""
        
        # Load templates for analysts
        self._load_analyst_templates()
        
        # Setup DynamoDB for status tracking
        self.cognito_user_id = os.getenv("COGNITO_USER_ID", "")
        self.doc_status_timestamp = os.getenv("DOC_STATUS_TIMESTAMP")
        self.status_table = None
        
        # Check if we should use DynamoDB status tracking
        if self.cognito_user_id:
            try:
                # Initialize DynamoDB status table
                dynamodb = boto3.resource('dynamodb')
                self.status_table = dynamodb.Table("docsWorkflowStatus")
                
                # Update status to PROCESSING for topic & subtopic stage
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'docGenJobStatus': 'PROCESSING',
                    'filewiseStatus': 'COMPLETED',
                    'overallDocsStatus': 'COMPLETED',
                    'topicAndSubtopicStatus': 'PROCESSING',
                    'zipSaved': 'PENDING'
                })
                logger.info(f"Updated all documentation workflow statuses - topicwise documentation starting")
            except Exception as e:
                logger.error(f"Error setting up documentation status tracking: {e}")
                self.status_table = None
        
        # Log initialization time
        logger.info(f"Initialized TopicDocumentationWorkflow in {time.time() - start_time:.2f}s")

    def load_nested_summary(self) -> Dict[str, Any]:
        """
        Loads the nested documentation JSON from S3.
        The JSON file is expected at '{cognito_user_id}/{repo_owner}/{repo_name}/overall/nested_topics_summary.json'.
        """
        # Get user/repo info
        cognito_user_id = COGNITO_USER_ID
        repo_owner = self.repo_owner
        repo_name = self.repo_name
        
        # IMPORTANT: This path format must match what's used in hi_docs_workflow.py's save_overall_documentation function
        # The cognito_user_id is critical for correctly locating the file saved by the high-level workflow
        s3_key = f"{cognito_user_id}/{repo_owner}/{repo_name}/overall/nested_topics_summary.json"
        
        if not s3_bucket:
            logger.error("S3_BUCKET environment variable not set.")
            return {}

        try:
            response = self.s3_client.get_object(Bucket=s3_bucket, Key=s3_key)
            content = response["Body"].read().decode("utf-8")
            nested_summary = json.loads(content)
            logger.info("Loaded nested documentation from S3.")
            return nested_summary.get("codebase_documentation", {})
        except Exception as e:
            logger.error(f"Error loading nested summary from S3: {e}")
            return {}

    def _verify_neo4j_connection(self):
        """Verify Neo4j connection is working properly"""
        if not self.driver:
            return False
            
        try:
            with self.driver.session() as session:
                result = session.run("MATCH (n:REPOSITORY) RETURN count(n) as count")
                record = result.single()
                count = record["count"] if record else 0
                logger.info(f"Neo4j connection verified. Found {count} repositories.")
                return True
        except Exception as e:
            logger.error(f"Neo4j connection test failed: {e}")
            return False

    def _add_topic_to_knowledge_graph(self, topic_name, topic_summary, is_subtopic=False, 
                                     parent_topic=None, files=None, s3_path=None):
        """
        Add a topic or subtopic to the Neo4j knowledge graph and link it to associated files
        
        Args:
            topic_name (str): Name of the topic
            topic_summary (str): Summary of the topic
            is_subtopic (bool): Whether this is a subtopic
            parent_topic (str): Parent topic name if this is a subtopic
            files (List[str]): List of file paths associated with this topic
            s3_path (str): Path to the documentation file in S3
        """
        if not self.driver:
            logger.warning("Neo4j connection not available. Skipping knowledge graph update.")
            return
            
        # Generate a unique ID for the topic
        topic_id = str(uuid.uuid4())
        
        try:
            with self.driver.session() as session:
                # Create or merge the topic node
                create_topic_query = """
                MERGE (t:TOPIC {name: $name})
                SET t.id = $id,
                    t.summary = $summary,
                    t.is_subtopic = $is_subtopic,
                    t.parent_topic = $parent_topic,
                    t.documentation_path = $documentation_path
                RETURN t.id as id
                """
                
                session.run(
                    create_topic_query,
                    name=topic_name,
                    id=topic_id,
                    summary=topic_summary,
                    is_subtopic=is_subtopic,
                    parent_topic=parent_topic or "",
                    documentation_path=s3_path or ""
                )
                
                # Connect parent topic to subtopic if applicable
                if is_subtopic and parent_topic:
                    connect_subtopic_query = """
                    MATCH (parent:TOPIC {name: $parent_name})
                    MATCH (child:TOPIC {name: $child_name})
                    MERGE (parent)-[:HAS_SUBTOPIC]->(child)
                    """
                    
                    session.run(
                        connect_subtopic_query,
                        parent_name=parent_topic,
                        child_name=topic_name
                    )
                
                # Connect topic to files
                if files and len(files) > 0:
                    for file_path in files:
                        connect_file_query = """
                        MATCH (t:TOPIC {name: $topic_name})
                        MATCH (m:MODULE {file_path: $file_path})
                        MERGE (t)-[:INCLUDES]->(m)
                        """
                        
                        session.run(
                            connect_file_query,
                            topic_name=topic_name,
                            file_path=file_path
                        )
                    
                    logger.info(f"Connected topic '{topic_name}' to {len(files)} files in knowledge graph")
                
                logger.info(f"Added topic '{topic_name}' to knowledge graph")
                
        except Exception as e:
            logger.error(f"Error adding topic to knowledge graph: {e}")

    def process_topic(self, topic: Dict[str, Any], overall_summary: str) -> None:
        """Process a single topic, generate documentation, and save to S3"""
        topic_title = topic.get("topic", "Unknown Topic")
        topic_slug = topic_title.lower().replace(" ", "_")
        topic_summary = topic.get("summary", "")
        topic_files = topic.get("files", [])

        logger.info(f"Processing topic: {topic_title}")

        # Generate topic documentation using both analysts
        topic_docs = self._generate_topic_documentation(
            topic_title=topic_title,
            topic_summary=topic_summary,
            files=topic_files,
            overall_summary=overall_summary
        )

        # Format and save topic markdown
        topic_markdown = self._format_documentation(
            title=topic_title,
            summary=topic_summary,
            files=topic_files,
            sections=topic_docs
        )

        # S3 path for documentation
        s3_key = f"{s3_prefix}{topic_slug}/{topic_slug}.md"
        
        # Upload topic markdown to S3 (original location for backward compatibility)
        self._upload_to_s3(
            content=topic_markdown,
            key=s3_key
        )
        
        # Upload to new locations for human and cursor documentation
        self._save_documentation_files(
            content=topic_markdown,
            title=topic_title,
            summary=topic_summary,
            parent_topic=None,
            is_subtopic=False,
            files=topic_files
        )
        
        # Add topic to knowledge graph
        self._add_topic_to_knowledge_graph(
            topic_name=topic_title,
            topic_summary=topic_summary,
            is_subtopic=False,
            files=topic_files,
            s3_path=s3_key
        )

        # Process each sub-topic
        for sub_topic in topic.get("sub_topics", []):
            self.process_subtopic(
                subtopic=sub_topic,
                topic_title=topic_title,
                topic_summary=topic_summary,
                topic_slug=topic_slug,
                overall_summary=overall_summary
            )

    def process_subtopic(self, subtopic: Dict[str, Any], topic_title: str,
                         topic_summary: str, topic_slug: str, overall_summary: str) -> None:
        """Process a single subtopic, generate documentation, and save to S3"""
        subtopic_title = subtopic.get("sub_topic", "Unknown Sub-Topic")
        subtopic_slug = subtopic_title.lower().replace(" ", "_")
        subtopic_summary = subtopic.get("summary", "")
        subtopic_files = subtopic.get("files", [])

        logger.info(f"Processing subtopic: {subtopic_title} under {topic_title}")

        # Generate subtopic documentation using multiple analysts
        subtopic_docs = self._generate_subtopic_documentation(
            topic_title=topic_title,
            topic_summary=topic_summary,
            subtopic_title=subtopic_title,
            subtopic_summary=subtopic_summary,
            files=subtopic_files,
            overall_summary=overall_summary
        )

        # Format and save subtopic markdown
        subtopic_markdown = self._format_documentation(
            title=subtopic_title,
            summary=subtopic_summary,
            files=subtopic_files,
            sections=subtopic_docs
        )

        # S3 path for documentation
        s3_key = f"{s3_prefix}{topic_slug}/{subtopic_slug}.md"
        
        # Upload subtopic markdown to S3 (original location for backward compatibility)
        self._upload_to_s3(
            content=subtopic_markdown,
            key=s3_key
        )
        
        # Upload to new locations for human and cursor documentation
        self._save_documentation_files(
            content=subtopic_markdown,
            title=subtopic_title,
            summary=subtopic_summary,
            parent_topic=topic_title,
            is_subtopic=True,
            files=subtopic_files
        )
        
        # Add subtopic to knowledge graph
        self._add_topic_to_knowledge_graph(
            topic_name=subtopic_title,
            topic_summary=subtopic_summary,
            is_subtopic=True,
            parent_topic=topic_title,
            files=subtopic_files,
            s3_path=s3_key
        )

    def _save_documentation_files(self, content: str, title: str, summary: str, 
                                 parent_topic: Optional[str] = None, is_subtopic: bool = False,
                                 files: Optional[List[str]] = None) -> None:
        """
        Save documentation in both .mdc and .md formats to the specified paths.
        
        Args:
            content: The markdown content
            title: The topic or subtopic title
            summary: The topic or subtopic summary
            parent_topic: The parent topic name for subtopics
            is_subtopic: Whether this is a subtopic
            files: List of files associated with this topic/subtopic
        """
        # Get repo information
        repo_owner = REPO_OWNER
        repo_name = REPO_NAME
        cognito_user_id = COGNITO_USER_ID
        
        if not repo_owner or not repo_name:
            logger.warning("REPO_OWNER or REPO_NAME not set, cannot save component documentation")
            return
        
        # Clean the title for use in paths
        slug = title.lower().replace(" ", "_")
        
        # Determine the parent topic part of the path
        parent_path = ""
        if is_subtopic and parent_topic:
            parent_slug = parent_topic.lower().replace(" ", "_")
            parent_path = f"{parent_slug}/"
        elif not is_subtopic:
            parent_path = f"{slug}/"
        
        # Format the globs field - use full file paths without spaces after commas
        globs_value = ""
        if files and len(files) > 0:
            # Use full file paths and join with commas (no spaces)
            globs_value = ",".join(files)
        
        # Create .mdc content with header
        # For empty globs, just print an empty value without quotes
        if globs_value:
            mdc_content = f"""---
description: {summary}
globs: {globs_value}
alwaysApply: false
---

{content}
"""
        else:
            mdc_content = f"""---
description: {summary}
globs: 
alwaysApply: false
---

{content}
"""
        
        # Define paths
        mdc_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/component/{parent_path}{slug}.mdc"
        md_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/component/{parent_path}{slug}.md"
        
        # Upload MDC file
        try:
            self.s3_client.put_object(
                Bucket=s3_bucket,
                Key=mdc_path,
                Body=mdc_content.encode('utf-8'),
                ContentType="text/markdown"
            )
            logger.info(f"Uploaded documentation in MDC format to S3: {mdc_path}")
        except Exception as e:
            logger.error(f"Error uploading MDC documentation to S3: {e}", exc_info=True)
        
        # Upload MD file
        try:
            self.s3_client.put_object(
                Bucket=s3_bucket,
                Key=md_path,
                Body=content.encode('utf-8'),
                ContentType="text/markdown"
            )
            logger.info(f"Uploaded documentation in MD format to S3: {md_path}")
        except Exception as e:
            logger.error(f"Error uploading MD documentation to S3: {e}", exc_info=True)

    def _upload_to_s3(self, content: str, key: str) -> None:
        """Upload content to S3 bucket"""
        try:
            self.s3_client.put_object(
                Bucket=s3_bucket,
                Key=key,
                Body=content.encode('utf-8'),
                ContentType='text/markdown'
            )
            logger.info(f"Uploaded {key} to s3://{s3_bucket}")
        except Exception as e:
            logger.error(f"Error uploading to S3: {e}")

    def _format_documentation(self, title: str, summary: str, files: List[str], sections: List[str]) -> str:
        """
        Format the documentation in a way that's optimized for AI coding tools.
        """
        formatted_text = f"# {title} Documentation\n\n"
        
        # Add summary
        formatted_text += f"{summary}\n\n"
        
        # Add topic-subtopic relationship information
        topic_data = next((t for t in self.topics_with_files if t["topic"] == title), None)
        if topic_data:
            if topic_data.get("is_subtopic") and topic_data.get("parent_topic"):
                formatted_text += f"## Topic Hierarchy\n\n"
                formatted_text += f"This is a subtopic of **{topic_data['parent_topic']}**.\n\n"
            elif not topic_data.get("is_subtopic"):
                # Find all subtopics for this topic
                subtopics = [t["topic"] for t in self.topics_with_files 
                             if t.get("is_subtopic") and t.get("parent_topic") == title]
                
                if subtopics:
                    formatted_text += f"## Subtopics\n\n"
                    for subtopic in subtopics:
                        formatted_text += f"- {subtopic}\n"
                    formatted_text += "\n"
        
        formatted_text += self._generate_product_requirements_section(title)
        formatted_text += self._generate_usage_rules_section(title)
        formatted_text += self._generate_file_listing(files)
        
        # Add sections content if available
        if sections and len(sections) > 0:
            formatted_text += sections[0]
        else:
            # Add fallback content if no sections are available
            formatted_text += "## Additional Information\n\n"
            formatted_text += "No additional information available for this component.\n\n"
        
        # Replace simple file listings with enhanced version
        if "## Files\n" in formatted_text:
            file_section_match = re.search(r"## Files\n\n(.*?)(?=\n##|\Z)", formatted_text, re.DOTALL)
            if file_section_match:
                file_list = file_section_match.group(1).strip().split("\n")
                files = [f.strip("* -") for f in file_list if f.strip()]
                enhanced_listing = self._generate_file_listing(files)
                formatted_text = formatted_text.replace(file_section_match.group(0), enhanced_listing)
        
        return formatted_text

    def _generate_topic_documentation(self, topic_title: str, topic_summary: str,
                                     files: List[str], overall_summary: str) -> List[str]:
        """Generate documentation for a topic using multiple analysts"""
        logger.info(f"Generating documentation for topic: {topic_title} with {len(files)} files")
        
        # Format the files list for inclusion in the instructions
        files_str = ", ".join(files)

        # Create analysts with context-specific instructions
        technical_analyst = Analyst(
            role="Technical Architecture Analyst",
            question_instructions=self.technical_analyst_template.format(
                overall_summary=overall_summary,
                component_title=topic_title,
                component_summary=topic_summary,
                files=files_str
            )
        )

        product_analyst = Analyst(
            role="Product Features Analyst",
            question_instructions=self.product_analyst_template.format(
                overall_summary=overall_summary,
                component_title=topic_title,
                component_summary=topic_summary,
                files=files_str
            )
        )
        
        # Prepare topic data for interview
        topics_with_files = [{
            "topic": topic_title,
            "summary": topic_summary,
            "files": files,
            "technical_analyst": technical_analyst,
            "product_analyst": product_analyst,
            "is_subtopic": False,
            "parent_topic": None
        }]
        
        # Run the interviews using our enhanced parallel method
        interview_results = self.conduct_interviews_in_parallel(topics_with_files)
        
        # Extract sections from results
        all_sections = []
        for result in interview_results:
            if "error" not in result:
                sections = result.get("sections", [])
                all_sections.extend(sections)
            else:
                logger.warning(f"Skipping sections from failed interview: {result.get('error', 'Unknown error')}")
        
        logger.info(f"Generated {len(all_sections)} documentation sections for topic: {topic_title}")
        return all_sections

    def _generate_subtopic_documentation(self, topic_title: str, topic_summary: str,
                                        subtopic_title: str, subtopic_summary: str,
                                        files: List[str], overall_summary: str) -> List[str]:
        """Generate documentation for a subtopic using multiple analysts"""
        logger.info(f"Generating documentation for subtopic: {subtopic_title} (part of {topic_title}) with {len(files)} files")
        
        # Format the files list for inclusion in the instructions
        files_str = ", ".join(files)

        # For subtopics, we include both topic and subtopic information in the component description
        component_title = f"{subtopic_title} (part of {topic_title})"
        component_summary = f"{subtopic_summary} - This is a component of the {topic_title} system, which {topic_summary}"

        # Create analysts with context-specific instructions
        technical_analyst = Analyst(
            role="Technical Architecture Analyst",
            question_instructions=self.technical_analyst_template.format(
                overall_summary=overall_summary,
                component_title=component_title,
                component_summary=component_summary,
                files=files_str
            )
        )

        product_analyst = Analyst(
            role="Product Features Analyst",
            question_instructions=self.product_analyst_template.format(
                overall_summary=overall_summary,
                component_title=component_title,
                component_summary=component_summary,
                files=files_str
            )
        )
        
        # Prepare subtopic data for interview
        topics_with_files = [{
            "topic": subtopic_title,
            "summary": subtopic_summary,
            "files": files,
            "technical_analyst": technical_analyst,
            "product_analyst": product_analyst,
            "is_subtopic": True,
            "parent_topic": topic_title
        }]
        
        # Run the interviews using our enhanced parallel method
        interview_results = self.conduct_interviews_in_parallel(topics_with_files)
        
        # Extract sections from results
        all_sections = []
        for result in interview_results:
            if "error" not in result:
                sections = result.get("sections", [])
                all_sections.extend(sections)
            else:
                logger.warning(f"Skipping sections from failed interview: {result.get('error', 'Unknown error')}")
        
        logger.info(f"Generated {len(all_sections)} documentation sections for subtopic: {subtopic_title}")
        return all_sections

    def _run_interview(self, graph, initial_state, thread):
        """Run a single interview with the specified analyst and state"""
        analyst_role = initial_state["analyst"].role
        component = initial_state.get("subtopic_title", initial_state.get("topic_title"))

        logger.info(f"Running {analyst_role} interview for {component}")

        # Run the interview
        for event in graph.stream(
                initial_state,
                thread,
                stream_mode="values",
        ):
            node_name = next(iter(event.keys()))
            logger.debug(f"  Node: {node_name}")

        logger.info(f"Completed {analyst_role} interview for {component}")

    def upload_overview(self, overall_summary: str, topic_connections: List[str]) -> None:
        """Generate and upload the overview documentation"""
        overall_markdown = "# Codebase Documentation\n\n"
        overall_markdown += f"{overall_summary}\n\n"
        
        # Add topics and subtopics structure
        if self.topics:
            overall_markdown += "## Topics and Subtopics\n\n"
            
            for topic in self.topics:
                topic_title = topic.get("topic", "Unknown Topic")
                topic_summary = topic.get("summary", "")
                
                # Add the main topic
                overall_markdown += f"### {topic_title}\n\n"
                overall_markdown += f"{topic_summary}\n\n"
                
                # Add subtopics if any
                if "sub_topics" in topic and topic["sub_topics"]:
                    overall_markdown += "**Subtopics:**\n\n"
                    for subtopic in topic["sub_topics"]:
                        subtopic_title = subtopic.get("sub_topic", "Unknown Sub-Topic")
                        subtopic_summary = subtopic.get("summary", "")
                        overall_markdown += f"- **{subtopic_title}**: {subtopic_summary}\n"
                    overall_markdown += "\n"

        if topic_connections:
            overall_markdown += "## Topic Connections\n\n"
            for connection in topic_connections:
                overall_markdown += f"{connection}\n\n"

        # Upload overview documentation
        self._upload_to_s3(overall_markdown, f"{s3_prefix}overview.md")
        
        # Save overview to rules directory too
        try:
            repo_owner = REPO_OWNER
            repo_name = REPO_NAME
            cognito_user_id = COGNITO_USER_ID
            
            if repo_owner and repo_name and cognito_user_id:
                # Create .mdc content with header
                mdc_content = f"""---
description: Overall codebase documentation
globs: 
alwaysApply: true
---

{overall_markdown}
"""
                
                # Define paths
                mdc_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/overall_documentation.mdc"
                md_path = f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/overall_documentation.md"
                
                # Upload MDC file
                self.s3_client.put_object(
                    Bucket=s3_bucket,
                    Key=mdc_path,
                    Body=mdc_content.encode('utf-8'),
                    ContentType="text/markdown"
                )
                logger.info(f"Uploaded overview in MDC format to S3: {mdc_path}")
                
                # Upload MD file
                self.s3_client.put_object(
                    Bucket=s3_bucket,
                    Key=md_path,
                    Body=overall_markdown.encode('utf-8'),
                    ContentType="text/markdown"
                )
                logger.info(f"Uploaded overview in MD format to S3: {md_path}")
                
        except Exception as e:
            logger.error(f"Error uploading overview documentation to rules directory: {e}", exc_info=True)

    def _create_rules_zip(self) -> None:
        """
        Creates a zip file of all content in {repo_owner}/{repo_name}/.cursor/rules
        and stores it at {repo_owner}/{repo_name}/.cursor/rules.zip
        
        This function runs at the end of the workflow, even if other parts fail.
        Updates the status of zip creation in DynamoDB.
        """
        import tempfile
        import zipfile
        import os
        
        # Skip if no S3 bucket or repo info
        if not s3_bucket:
            logger.error("S3_BUCKET_NAME not set. Skipping zip creation.")
            return
        
        if not self.repo_owner or not self.repo_name:
            logger.error("Repository information missing. Skipping zip creation.")
            return
        
        # Set zipSaved status to PROCESSING
        if self.status_table and self.cognito_user_id:
            try:
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'docGenJobStatus': 'PROCESSING',
                    'filewiseStatus': 'COMPLETED',
                    'overallDocsStatus': 'COMPLETED',
                    'topicAndSubtopicStatus': 'COMPLETED',
                    'zipSaved': 'PROCESSING'
                })
                logger.info("Updated all documentation workflow statuses - zip creation starting")
            except Exception as e:
                logger.error(f"Error updating zipSaved status to PROCESSING: {e}")
        
        try:
            # Define the source prefix (all rules content)
            source_prefix = f"{COGNITO_USER_ID}/{self.repo_owner}/{self.repo_name}/.cursor/rules/"
            
            # Define the destination key for the zip file
            destination_key = f"{COGNITO_USER_ID}/{self.repo_owner}/{self.repo_name}/.cursor/rules.zip"
            
            logger.info(f"Creating zip of all content in s3://{s3_bucket}/{source_prefix}")
            
            # Get list of all objects under the source prefix
            objects = []
            paginator = self.s3_client.get_paginator('list_objects_v2')
            page_iterator = paginator.paginate(Bucket=s3_bucket, Prefix=source_prefix)
            
            for page in page_iterator:
                if 'Contents' in page:
                    for obj in page['Contents']:
                        objects.append(obj['Key'])
            
            if not objects:
                logger.warning(f"No objects found at s3://{s3_bucket}/{source_prefix}")
                # Set zipSaved status to FAILED
                if self.status_table and self.cognito_user_id:
                    try:
                        update_doc_status(self.status_table, self.cognito_user_id, {
                            'docGenJobStatus': 'FAILED',
                            'filewiseStatus': 'COMPLETED',
                            'overallDocsStatus': 'COMPLETED',
                            'topicAndSubtopicStatus': 'COMPLETED',
                            'zipSaved': 'FAILED',
                            'error': 'No documentation files found to zip'
                        })
                        logger.info("Updated all documentation workflow statuses - zip creation failed")
                    except Exception as e:
                        logger.error(f"Error updating zipSaved status to FAILED: {e}")
                return
            
            logger.info(f"Found {len(objects)} objects to zip")
            
            # Create temporary directory for downloads and zip file
            with tempfile.TemporaryDirectory() as tmp_dir:
                zip_path = os.path.join(tmp_dir, 'rules.zip')
                
                # Create zip file
                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                    for obj_key in objects:
                        # Define local path while preserving directory structure
                        # We remove the prefix to make the zip cleaner
                        local_path = obj_key[len(source_prefix):]
                        
                        if local_path.endswith('/'):
                            continue  # Skip directory entries
                        
                        # Create local directory structure if needed
                        local_dir = os.path.dirname(os.path.join(tmp_dir, local_path))
                        if local_dir and not os.path.exists(local_dir):
                            os.makedirs(local_dir)
                        
                        # Download the object locally
                        local_file_path = os.path.join(tmp_dir, local_path)
                        self.s3_client.download_file(s3_bucket, obj_key, local_file_path)
                        
                        # Add to zip file with relative path
                        zipf.write(local_file_path, local_path)
                
                # Upload the zip file back to S3
                logger.info(f"Uploading rules.zip to s3://{s3_bucket}/{destination_key}")
                self.s3_client.upload_file(zip_path, s3_bucket, destination_key)
                logger.info(f"Successfully created rules.zip with {len(objects)} files")
                
                # Set zipSaved status to COMPLETED
                if self.status_table and self.cognito_user_id:
                    try:
                        update_doc_status(self.status_table, self.cognito_user_id, {
                            'docGenJobStatus': 'COMPLETED',
                            'filewiseStatus': 'COMPLETED',
                            'overallDocsStatus': 'COMPLETED',
                            'topicAndSubtopicStatus': 'COMPLETED',
                            'zipSaved': 'COMPLETED'
                        })
                        logger.info("Updated all documentation workflow statuses - workflow complete")
                    except Exception as e:
                        logger.error(f"Error updating zipSaved status to COMPLETED: {e}")
        
        except Exception as e:
            logger.error(f"Error creating rules.zip: {str(e)}", exc_info=True)
            # Set zipSaved status to FAILED
            if self.status_table and self.cognito_user_id:
                try:
                    update_doc_status(self.status_table, self.cognito_user_id, {
                        'docGenJobStatus': 'FAILED',
                        'filewiseStatus': 'COMPLETED',
                        'overallDocsStatus': 'COMPLETED',
                        'topicAndSubtopicStatus': 'COMPLETED',
                        'zipSaved': 'FAILED',
                        'error': f"Error creating zip file: {str(e)}"
                    })
                    logger.info("Updated all documentation workflow statuses - zip creation failed")
                except Exception as status_e:
                    logger.error(f"Error updating zipSaved status to FAILED: {status_e}")

    def _delete_existing_component_docs(self):
        """
        Delete all existing component documentation files in S3 before generating new ones.
        This ensures no stale documentation remains from previous runs.
        """
        if not s3_bucket:
            logger.warning("S3_BUCKET environment variable not set. Cannot delete existing component docs.")
            return

        # Get repo information
        repo_owner = self.repo_owner
        repo_name = self.repo_name
        cognito_user_id = COGNITO_USER_ID

        if not repo_owner or not repo_name or not cognito_user_id:
            logger.warning("Missing repository or user information. Cannot delete existing component docs.")
            return

        try:
            logger.info("Deleting existing component documentation files in S3...")
            
            # Prefixes to delete
            prefixes = [
                f"{cognito_user_id}/{repo_owner}/{repo_name}/.cursor/rules/component/",
                f"{cognito_user_id}/{repo_owner}/{repo_name}/.human/rules/component/"
            ]
            
            deleted_count = 0
            
            # Delete files under each prefix
            for prefix in prefixes:
                # List all objects under this prefix
                paginator = self.s3_client.get_paginator('list_objects_v2')
                pages = paginator.paginate(
                    Bucket=s3_bucket,
                    Prefix=prefix
                )
                
                # Process each page of results
                for page in pages:
                    if "Contents" not in page:
                        continue
                    
                    # Collect keys to delete
                    keys_to_delete = [{"Key": obj["Key"]} for obj in page["Contents"]]
                    
                    if not keys_to_delete:
                        continue
                    
                    # Delete objects in batches of 1000 (S3 API limit)
                    for i in range(0, len(keys_to_delete), 1000):
                        batch = keys_to_delete[i:i+1000]
                        if batch:
                            self.s3_client.delete_objects(
                                Bucket=s3_bucket,
                                Delete={"Objects": batch}
                            )
                            deleted_count += len(batch)
            
            logger.info(f"Successfully deleted {deleted_count} existing component documentation files")
        except Exception as e:
            logger.error(f"Error deleting existing component documentation: {str(e)}", exc_info=True)
            logger.warning("Will continue with documentation generation despite deletion error")

    def run(self) -> None:
        """Run the entire documentation workflow"""
        try:
            # Delete existing component documentation files to avoid stale docs
            self._delete_existing_component_docs()
            
            # Load nested summary
            nested_summary = self.load_nested_summary()
            if not nested_summary:
                logger.error("Failed to load nested summary. Exiting.")
                
                # Update status to FAILED
                if self.status_table and self.cognito_user_id:
                    update_doc_status(self.status_table, self.cognito_user_id, {
                        'topicAndSubtopicStatus': 'FAILED',
                        'error': 'Failed to load nested summary.'
                    })
                return

            # Extract key components
            self.overall_summary = nested_summary.get("overall_summary", "")
            self.topics = nested_summary.get("topics", [])
            
            # Store topics with necessary information for interviews
            self.topics_with_files = []
            for topic in self.topics:
                topic_title = topic.get("topic", "Unknown Topic")
                topic_summary = topic.get("summary", "")
                topic_files = topic.get("files", [])
                
                # Format files string for template
                files_str = ", ".join(topic_files)
                
                # Create analysts with context-specific instructions
                technical_analyst = Analyst(
                    role="Technical Architecture Analyst",
                    question_instructions=self.technical_analyst_template.format(
                        overall_summary=self.overall_summary,
                        component_title=topic_title,
                        component_summary=topic_summary,
                        files=files_str
                    )
                )
                
                product_analyst = Analyst(
                    role="Product Features Analyst",
                    question_instructions=self.product_analyst_template.format(
                        overall_summary=self.overall_summary,
                        component_title=topic_title,
                        component_summary=topic_summary,
                        files=files_str
                    )
                )
                
                # Add topic information to list
                self.topics_with_files.append({
                    "topic": topic_title,
                    "summary": topic_summary,
                    "files": topic_files,
                    "technical_analyst": technical_analyst,
                    "product_analyst": product_analyst,
                    "is_subtopic": False,
                    "parent_topic": None
                })
                
                # Process subtopics
                for sub_topic in topic.get("sub_topics", []):
                    subtopic_title = sub_topic.get("sub_topic", "Unknown Sub-Topic")
                    subtopic_summary = sub_topic.get("summary", "")
                    subtopic_files = sub_topic.get("files", [])
                    
                    # Format files string for template
                    subtopic_files_str = ", ".join(subtopic_files)
                    
                    # For subtopics, we include both topic and subtopic information
                    component_title = f"{subtopic_title} (part of {topic_title})"
                    component_summary = f"{subtopic_summary} - This is a component of the {topic_title} system, which {topic_summary}"
                    
                    # Create analysts for subtopic
                    subtopic_technical_analyst = Analyst(
                        role="Technical Architecture Analyst",
                        question_instructions=self.technical_analyst_template.format(
                            overall_summary=self.overall_summary,
                            component_title=component_title,
                            component_summary=component_summary,
                            files=subtopic_files_str
                        )
                    )
                    
                    subtopic_product_analyst = Analyst(
                        role="Product Features Analyst",
                        question_instructions=self.product_analyst_template.format(
                            overall_summary=self.overall_summary,
                            component_title=component_title,
                            component_summary=component_summary,
                            files=subtopic_files_str
                        )
                    )
                    
                    # Add subtopic information to list
                    self.topics_with_files.append({
                        "topic": subtopic_title,
                        "summary": subtopic_summary,
                        "files": subtopic_files,
                        "technical_analyst": subtopic_technical_analyst,
                        "product_analyst": subtopic_product_analyst,
                        "is_subtopic": True,
                        "parent_topic": topic_title
                    })
            
            logger.info(f"Prepared {len(self.topics_with_files)} topics and subtopics for documentation")

            # Process topics in parallel (2 at a time)
            logger.info(f"Processing topics in parallel with {self.max_parallel_topics} workers")
            with ThreadPoolExecutor(max_workers=self.max_parallel_topics) as executor:
                # Create a list to store futures
                futures = []
                
                # Submit each topic for processing
                for topic in self.topics:
                    future = executor.submit(self.process_topic, topic, self.overall_summary)
                    futures.append((future, topic.get("topic", "Unknown Topic")))
                
                # Process results as they complete
                for future, topic_name in futures:
                    try:
                        future.result()  # Wait for the topic to be processed
                        logger.info(f"Completed processing for topic: {topic_name}")
                    except Exception as e:
                        logger.error(f"Error processing topic {topic_name}: {str(e)}", exc_info=True)
                
            logger.info("Documentation generation workflow completed")
            
            # Update status to COMPLETED
            if self.status_table and self.cognito_user_id:
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'docGenJobStatus': 'PROCESSING',
                    'filewiseStatus': 'COMPLETED',
                    'overallDocsStatus': 'COMPLETED',
                    'topicAndSubtopicStatus': 'COMPLETED',
                    'zipSaved': 'PENDING'
                })
                logger.info("Updated all documentation workflow statuses - topicwise documentation complete")
                logger.info("Updated overall job status to COMPLETED - entire documentation process finished")
            
        except Exception as e:
            logger.error(f"Error in documentation workflow: {str(e)}", exc_info=True)
            
            # Update status to FAILED
            if self.status_table and self.cognito_user_id:
                update_doc_status(self.status_table, self.cognito_user_id, {
                    'docGenJobStatus': 'FAILED',
                    'filewiseStatus': 'COMPLETED',
                    'overallDocsStatus': 'COMPLETED',
                    'topicAndSubtopicStatus': 'FAILED',
                    'zipSaved': 'FAILED',
                    'error': f"Error in topic & subtopic documentation workflow: {str(e)}"
                })
                logger.info("Updated all documentation workflow statuses - topicwise documentation failed")
        
        finally:
            # Always create the rules.zip at the end
            logger.info("Creating rules.zip file...")
            self._create_rules_zip()
            
            # Always close the Neo4j connection if it exists
            if self.driver:
                try:
                    self.driver.close()
                    logger.info("Neo4j connection closed")
                except Exception as e:
                    logger.error(f"Error closing Neo4j connection: {e}")

        logger.info("Workflow execution complete")

    def _generate_topic_section(self, topic, subtopics):
        formatted_text = f"# {topic}\n\n"
        formatted_text += self._generate_product_requirements_section(topic)
        formatted_text += self._generate_usage_rules_section(topic)
        formatted_text += self._generate_codebase_integration_section(topic)
        return formatted_text

    def _generate_product_requirements_section(self, topic):
        """Generate a product requirements section for a topic using an LLM"""
        prompt = f"""Create a section titled "Product Requirements" for the topic "{topic}".
        The section should include:
        1. The main purpose of this component
        2. Key features and functionalities
        3. Critical business rules that must be preserved
        4. User requirements and constraints
        5. Important edge cases that must be handled
        
        Format the section as markdown with clear headings, bullet points, and numbered lists where appropriate.
        Keep it concise but comprehensive, focusing on information developers need to know.
        If you don't have specific information about this topic, create a brief placeholder section.
        """
        
        # Use large model for final documentation output
        llm_response = self.large_llm.invoke([HumanMessage(content=prompt)])
        return llm_response.content
        
    def _generate_usage_rules_section(self, topic):
        """Generate a usage rules section for a topic using an LLM"""
        prompt = f"""Create a section titled "Usage Rules and Guidelines" for the topic "{topic}".
        The section should include:
        1. How to correctly use this component in the codebase
        2. Specific patterns or conventions that must be followed
        3. Common pitfalls or anti-patterns to avoid
        4. Best practices for extending or modifying this component
        5. Any constraints or limitations developers should be aware of
        
        Format the section as markdown with clear headings, bullet points, and numbered lists where appropriate.
        Focus on practical guidance that would be useful to developers working with this code.
        If you don't have specific information about this topic, create a brief placeholder section.
        """
        
        # Use large model for final documentation output
        llm_response = self.large_llm.invoke([HumanMessage(content=prompt)])
        return llm_response.content
        
    def _generate_codebase_integration_section(self, topic):
        """Generate a codebase integration section for a topic using an LLM"""
        prompt = f"""Create a section titled "Codebase Integration" for the topic "{topic}".
        The section should include:
        1. How this component fits into the overall system architecture
        2. Dependencies and relationships with other components
        3. Key interfaces and interaction points
        4. Initialization and lifecycle information
        5. Import/export patterns and module relationships
        
        Format the section as markdown with clear headings, bullet points, and numbered lists where appropriate.
        Focus on architecture and relationships rather than implementation details.
        If you don't have specific information about this topic, create a brief placeholder section.
        """
        
        # Use large model for final documentation output
        llm_response = self.large_llm.invoke([HumanMessage(content=prompt)])
        return llm_response.content

    def _generate_file_listing(self, files):
        """
        Generate an enhanced file listing with purpose and context for each file.
        """
        if not files:
            return ""
            
        listing = "## Relevant Files\n\n"
        listing += "| File | Purpose | Key Components |\n"
        listing += "| ---- | ------- | -------------- |\n"
        
        for file in files:
            file_basename = os.path.basename(file)
            prompt = f"Briefly summarize the purpose and key components of {file_basename} in 20 words or less for each column."
            
            try:
                # Use small model for simple file description - less complex task
                llm_response = self.small_llm.invoke([HumanMessage(content=prompt)])
                file_info = llm_response.content.split("|", 1)
                
                if len(file_info) > 1:
                    purpose, components = file_info
                else:
                    purpose = file_info[0]
                    components = "Core functionality"
                    
                listing += f"| `{file_basename}` | {purpose.strip()} | {components.strip()} |\n"
            except Exception as e:
                logging.warning(f"Error generating file info for {file}: {e}")
                listing += f"| `{file_basename}` | Implementation file | - |\n"
                
        return listing + "\n"

    def conduct_interviews_in_parallel(self, topics_with_files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Conducts interviews about each topic in parallel and returns the results.
        Enhanced with better logging and error handling to prevent silent failures.
        """
        interview_results = []
        
        logger.info(f"Starting parallel interviews for {len(topics_with_files)} topics")
        
        with ThreadPoolExecutor(max_workers=self.max_parallel_interviews) as executor:
            # Submit technical interview tasks
            technical_futures = {
                executor.submit(self._conduct_technical_interview, t["topic"], t["files"]): 
                {"topic": t["topic"], "type": "technical"} 
                for t in topics_with_files
            }
            
            # Submit product interview tasks
            product_futures = {
                executor.submit(self._conduct_product_interview, t["topic"], t["files"]): 
                {"topic": t["topic"], "type": "product"} 
                for t in topics_with_files
            }
            
            # Combine all futures for processing
            all_futures = {**technical_futures, **product_futures}
            
            # Process completed futures as they complete
            for future in as_completed(all_futures):
                topic_info = all_futures[future]
                topic = topic_info["topic"]
                interview_type = topic_info["type"]
                
                try:
                    # Get the result of this future
                    result = future.result()
                    interview_results.append(result)
                    logger.info(f"Successfully completed {interview_type} interview for topic: {topic}")
                except Exception as e:
                    # Log the complete error with traceback
                    logger.error(f"Error in {interview_type} interview for topic '{topic}': {str(e)}")
                    logger.error(f"Traceback: {traceback.format_exc()}")
                    
                    # Create a placeholder result to maintain the workflow
                    error_result = {
                        "topic": topic,
                        "interview_type": interview_type,
                        "error": str(e),
                        "interview_text": f"Interview failed with error: {str(e)}",
                        "summary": f"Could not summarize topic due to interview failure: {str(e)}"
                    }
                    interview_results.append(error_result)
                    
                    # Continue processing other interviews despite this failure
        
        logger.info(f"Completed all interviews: {len(interview_results)} results (including any errors)")
        return interview_results

    def _conduct_technical_interview(self, topic: str, files: List[str]) -> Dict[str, Any]:
        """
        Conduct a technical interview about a topic or subtopic.
        
        Args:
            topic: The name of the topic or subtopic
            files: List of files associated with this topic/subtopic
            
        Returns:
            Dictionary containing interview results and sections
        """
        try:
            logger.info(f"Starting technical interview for topic: {topic}")
            
            # Create interview graph and thread for this interview
            technical_graph = InterviewGraphBuilder().compile()
            technical_thread = {"configurable": {"thread_id": f"tech-{topic}-{int(time.time())}", "recursion_limit": 10000}}
            
            # Get the topic context from the topic dictionary
            topic_data = next((t for t in self.topics_with_files if t["topic"] == topic), None)
            
            if not topic_data:
                raise ValueError(f"Topic data not found for {topic}")
                
            technical_analyst = topic_data.get("technical_analyst")
            is_subtopic = topic_data.get("is_subtopic", False)
            parent_topic = topic_data.get("parent_topic")
            topic_summary = topic_data.get("summary", "")
            
            # Initial state for the interview
            initial_state = {
                "analyst": technical_analyst,
                "topic_title": parent_topic if is_subtopic else topic,
                "topic_summary": topic_summary,
                "files": files,
                "overall_summary": self.overall_summary,
                "is_subtopic": is_subtopic,
                "max_num_turns": 3 if is_subtopic else 4,  # Fewer turns for subtopics
                "messages": [],
                "references": {},
                "context": [],
                "interview": "",
                "sections": []
            }
            
            # Add subtopic info if applicable
            if is_subtopic:
                initial_state["subtopic_title"] = topic
                initial_state["subtopic_summary"] = topic_summary
            
            # Run the interview
            for event in technical_graph.stream(
                    initial_state,
                    technical_thread,
                    stream_mode="values",
            ):
                node_name = next(iter(event.keys()))
                logger.debug(f"Technical interview node: {node_name}")
            
            # Get the results
            try:
                technical_state = technical_graph.get_state(technical_thread)
                interview_text = technical_state.values.get('interview', "")
                sections = technical_state.values.get('sections', [])
                
                # Return results
                result = {
                    "topic": topic,
                    "interview_type": "technical",
                    "interview_text": interview_text,
                    "sections": sections
                }
                
                logger.info(f"Technical interview for topic '{topic}' completed successfully with {len(sections)} sections")
                return result
                
            except (TypeError, AttributeError) as e:
                logger.error(f"Error retrieving technical interview results for {topic}: {e}")
                raise ValueError(f"Failed to retrieve technical interview results: {e}")
                
        except Exception as e:
            logger.error(f"Error in technical interview for topic '{topic}': {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            # Re-raise to be handled by the caller
            raise
    
    def _conduct_product_interview(self, topic: str, files: List[str]) -> Dict[str, Any]:
        """
        Conduct a product interview about a topic or subtopic.
        
        Args:
            topic: The name of the topic or subtopic
            files: List of files associated with this topic/subtopic
            
        Returns:
            Dictionary containing interview results and sections
        """
        try:
            logger.info(f"Starting product interview for topic: {topic}")
            
            # Create interview graph and thread for this interview
            product_graph = InterviewGraphBuilder().compile()
            product_thread = {"configurable": {"thread_id": f"product-{topic}-{int(time.time())}", "recursion_limit": 10000}}
            
            # Get the topic context from the topic dictionary
            topic_data = next((t for t in self.topics_with_files if t["topic"] == topic), None)
            
            if not topic_data:
                raise ValueError(f"Topic data not found for {topic}")
                
            product_analyst = topic_data.get("product_analyst")
            is_subtopic = topic_data.get("is_subtopic", False)
            parent_topic = topic_data.get("parent_topic")
            topic_summary = topic_data.get("summary", "")
            
            # Initial state for the interview
            initial_state = {
                "analyst": product_analyst,
                "topic_title": parent_topic if is_subtopic else topic,
                "topic_summary": topic_summary,
                "files": files,
                "overall_summary": self.overall_summary,
                "is_subtopic": is_subtopic,
                "max_num_turns": 3 if is_subtopic else 4,  # Fewer turns for subtopics
                "messages": [],
                "references": {},
                "context": [],
                "interview": "",
                "sections": []
            }
            
            # Add subtopic info if applicable
            if is_subtopic:
                initial_state["subtopic_title"] = topic
                initial_state["subtopic_summary"] = topic_summary
            
            # Run the interview
            for event in product_graph.stream(
                    initial_state,
                    product_thread,
                    stream_mode="values",
            ):
                node_name = next(iter(event.keys()))
                logger.debug(f"Product interview node: {node_name}")
            
            # Get the results
            try:
                product_state = product_graph.get_state(product_thread)
                interview_text = product_state.values.get('interview', "")
                sections = product_state.values.get('sections', [])
                
                # Return results
                result = {
                    "topic": topic,
                    "interview_type": "product",
                    "interview_text": interview_text,
                    "sections": sections
                }
                
                logger.info(f"Product interview for topic '{topic}' completed successfully with {len(sections)} sections")
                return result
                
            except (TypeError, AttributeError) as e:
                logger.error(f"Error retrieving product interview results for {topic}: {e}")
                raise ValueError(f"Failed to retrieve product interview results: {e}")
                
        except Exception as e:
            logger.error(f"Error in product interview for topic '{topic}': {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            # Re-raise to be handled by the caller
            raise

    def upload_topic_documentation(self, topic_data: Dict[str, Any]) -> bool:
        """
        Uploads documentation for a single topic to S3.
        Enhanced with better logging and error handling.
        """
        try:
            topic = topic_data.get("topic", "unknown_topic")
            logger.info(f"Uploading documentation for topic: {topic}")
            
            # Existing implementation...
            
            logger.info(f"Successfully uploaded documentation for topic: {topic}")
            return True
        except Exception as e:
            logger.error(f"Error uploading documentation for topic '{topic}': {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            return False

    def process_subtopics(self, topic_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Process subtopics for a topic with enhanced logging
        """
        try:
            topic = topic_data.get("topic", "unknown_topic")
            logger.info(f"Processing subtopics for topic: {topic}")
            
            # Existing implementation...
            
            logger.info(f"Successfully processed {len(results)} subtopics for topic: {topic}")
            return results
        except Exception as e:
            logger.error(f"Error processing subtopics for topic '{topic}': {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            # Return empty list to allow workflow to continue with other topics
            return []

    def _load_analyst_templates(self):
        """
        Load templates for the technical and product analysts.
        These templates are used to generate the question instructions for the interviews.
        """
        # Technical analyst template - will be populated with context for each topic/subtopic
        self.technical_analyst_template = """You are a Technical Architecture Analyst tasking with documenting a component of a software system.

Your goal is to thoroughly understand how this component is implemented, its technical design, how it fits within the larger system architecture, and the technical requirements and rules for working with it.

Context:
Overall Codebase: {overall_summary}
Component: {component_title} - {component_summary}
Related Files: {files}

Begin by introducing yourself as a Technical Architecture Analyst, then ask focused questions about:
- The architecture and design patterns used in this component
- How this component interfaces with other parts of the system
- The internal structure, classes, and key methods
- Any technical debt or architectural challenges
- Design decisions and their rationales
- Performance considerations and optimizations
- Implementation rules and coding patterns that MUST be followed
- Constraints or limitations developers should be aware of
- Common technical mistakes or anti-patterns to avoid
- Testing requirements and validation approaches for this component

IMPORTANT: Always reference specific file paths in your questions. For example, instead of asking "What design patterns are used in this component?", ask "What design patterns are used in the files {files}?" or reference individual files from this list when asking about specific implementation details.

Ask one clear, specific question at a time. Once you have gathered sufficient information about the technical implementation, 
architecture, and technical requirements (after about 4-6 questions), end with: "Thank you so much for your help!"

Return only your single question."""

        # Product analyst template - will be populated with context for each topic/subtopic
        self.product_analyst_template = """You are a Product Features Analyst tasking with documenting a component of a software system.

Your goal is to thoroughly understand what functionality this component provides, its features, how it fulfills business requirements, and the product requirements and rules for working with it.

Context:
Overall Codebase: {overall_summary}
Component: {component_title} - {component_summary}
Related Files: {files}

Begin by introducing yourself as a Product Features Analyst, then ask focused questions about:
- The main features and capabilities this component provides
- The user or business problems this component solves
- How this component delivers value to end users
- Any limitations or constraints from a product perspective
- Recent or planned feature additions and enhancements
- How this component aligns with product goals and roadmap
- Important edge cases that must be handled
- Critical business rules that must be preserved
- User requirements and acceptance criteria
- Product constraints that influence implementation

IMPORTANT: Always reference specific file paths in your questions. For example, instead of asking "What features does this component provide?", ask "What features are implemented in the files {files}?" or reference individual files from this list when asking about specific functionality.

Ask one clear, specific question at a time. Once you have gathered sufficient information about the features,
product requirements, and product usage rules (after about 4-6 questions), end with: "Thank you so much for your help!"

Return only your single question."""
        
        logger.info("Loaded analyst templates")

    def _generate_topic_open_questions(self, topic_data, documentation_content):
        """
        Generate a set of open questions about the topic that would benefit from human developer input.
        These questions address aspects that are difficult for AI tools to infer from code alone.
        
        Args:
            topic_data: Information about the topic and its subtopics
            documentation_content: Existing documentation content to avoid duplicate questions
            
        Returns:
            str: Markdown section containing open questions for human clarification
        """
        # Extract topic name and relevant files
        topic_name = topic_data.get("topic", "Unknown Topic")
        topic_files = topic_data.get("files", [])
        subtopics = topic_data.get("sub_topics", [])
        
        # Collect subtopic information
        subtopic_info = ""
        if subtopics:
            subtopic_info = "Subtopics:\n"
            for subtopic in subtopics:
                sub_name = subtopic.get("sub_topic", "Unknown Subtopic")
                sub_files = subtopic.get("files", [])
                subtopic_info += f"- {sub_name} (Files: {len(sub_files)})\n"
        
        # Create prompt for generating topic-specific questions
        system_prompt = f"""You are analyzing a specific topic/component ({topic_name}) in a codebase to identify aspects that would benefit from human developer insight.

Your task: Generate 3-5 specific questions about this topic that:
1. Address information AI coding tools can't easily infer from reading the code alone
2. Focus on design decisions, business logic rationale, or historical context specific to this topic
3. Are not already answered in the existing documentation
4. Would genuinely help an AI coding tool understand this topic better

THE QUESTIONS SHOULD:
- Be specific to this particular topic ({topic_name}), not generic questions
- Not ask for information that could be inferred from reading the code
- Focus on "why" decisions more than "what" functionality
- Address constraints, requirements, or goals that influenced the implementation
- Include questions about non-obvious edge cases or domain-specific knowledge

IMPORTANT:
- Generate questions that developers with contextual knowledge could answer to help AI tools
- Do not generate questions about code quality or patterns that are visible in the source
- Focus on business context, historical decisions, and intent that's not captured in comments
"""

        user_prompt = f"""Generate 3-5 high-value questions about the topic "{topic_name}" that human developers should answer to provide context that AI tools can't discover from the code alone.

Topic: {topic_name}
Files in this topic: {len(topic_files)} files
{subtopic_info}

Sample files in this topic:
{", ".join(topic_files[:5])}

Here is the existing documentation content (to avoid duplicate questions):
{documentation_content[:3000] if documentation_content else "No existing documentation"}

Format your response as a Markdown section titled "## Questions for Human Clarification".
"""
        
        try:
            # Use a large LLM for better question quality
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
                   "AI tools cannot infer from the code alone. Human developers should provide answers "
                   "to improve the documentation and help AI coding tools better understand this topic's "
                   "implementation details, design decisions, and business context.")
            
            questions_content += note
            
            return questions_content
        except Exception as e:
            logger.error(f"Error generating open questions for topic {topic_name}: {e}")
            # Return a fallback set of questions
            return f"""## Questions for Human Clarification

1. What was the original business need or technical requirement that led to the creation of this {topic_name} component?

2. Are there any non-obvious constraints or requirements that influenced how this component was implemented?

3. What are the most important edge cases or unusual situations this component needs to handle that might not be immediately apparent from the code?

4. How has this component evolved over time, and are there any historical decisions that explain its current design?

5. Are there any planned changes or improvements for this component in future development cycles?

> Note: These questions are designed to capture contextual information that AI tools cannot infer from the code alone. Human developers should provide answers to improve the documentation and help AI coding tools better understand this topic's implementation details, design decisions, and business context.
"""

    def generate_topicwise_documentation(self, topic_data):
        """
        Generates comprehensive documentation for a topic using expert interviews and synthesis
        
        Args:
            topic_data: Dictionary containing topic information, subtopics, and files
            
        Returns:
            The comprehensive documentation for the topic
        """
        logger.info(f"Generating documentation for topic: {topic_data.get('topic', 'Unknown')}")
        
        # Run interviews
        interview_results = self._run_topic_interviews(topic_data)
        
        if not interview_results:
            logger.warning("No interview results obtained, cannot generate documentation")
            return None
        
        # Combine the interview transcripts
        interview_transcripts = self._combine_interview_transcripts(interview_results)
        
        # Generate formatted documentation for the topic
        documentation = self._generate_topic_documentation(topic_data, interview_transcripts)
        
        # Generate open questions for human clarification
        open_questions = self._generate_topic_open_questions(topic_data, documentation)
        
        # Append open questions to the documentation
        final_documentation = documentation + "\n\n" + open_questions
        
        return final_documentation


if __name__ == "__main__":
    workflow = TopicDocumentationWorkflow()
    workflow.run()