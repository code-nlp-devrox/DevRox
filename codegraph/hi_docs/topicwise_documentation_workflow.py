import concurrent.futures
import json
import logging
import os
import uuid
from typing import Dict, Any, List, Optional, Annotated
import re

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
from codegraph.codegraph.config import get_openai_llm, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from neo4j import GraphDatabase

load_dotenv()
# Configure logging.
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# S3 config
s3_bucket = os.getenv("S3_BUCKET_NAME")
REPO_NAME = os.getenv("REPO_NAME")
REPO_OWNER = os.getenv("REPO_OWNER")
s3_prefix = f"{REPO_NAME}/{REPO_OWNER}/topicwise/"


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
        self.llm = get_openai_llm(max_tokens=4000)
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
            question = self.llm.invoke(message_list)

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

        section = self.llm.invoke(message_list)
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
    def __init__(self):
        """Initialize the documentation workflow"""
        self.llm = get_openai_llm()
        self.s3_client = boto3.client("s3")
        
        # Initialize Neo4j driver
        if NEO4J_URI and NEO4J_USER and NEO4J_PASSWORD:
            try:
                self.neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
                logger.info("Neo4j connection initialized")
                self._verify_neo4j_connection()
            except Exception as e:
                logger.error(f"Failed to initialize Neo4j connection: {e}")
                self.neo4j_driver = None
        else:
            logger.warning("Neo4j credentials not found in environment variables. Knowledge graph storage disabled.")
            self.neo4j_driver = None
        
        # Technical analyst template - will be populated with context for each topic/subtopic
        self.technical_analyst_template = """You are a Technical Architecture Analyst tasking with documenting a component of a software system.

Your goal is to thoroughly understand how this component is implemented, its technical design, and how it fits within the larger system architecture.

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

Ask one clear, specific question at a time. Once you have gathered sufficient information about the technical implementation 
and architecture (after about 4-6 questions), end with: "Thank you so much for your help!"

Return only your single question."""

        # Product analyst template - will be populated with context for each topic/subtopic
        self.product_analyst_template = """You are a Product Features Analyst tasking with documenting a component of a software system.

Your goal is to thoroughly understand what functionality this component provides, its features, and how it fulfills business requirements.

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

Ask one clear, specific question at a time. Once you have gathered sufficient information about the features and
product requirements (after about 4-6 questions), end with: "Thank you so much for your help!"

Return only your single question."""

        # Requirements analyst template - focused on usage rules and development guidelines
        self.requirements_analyst_template = """You are a Development Requirements Analyst tasked with documenting the rules and guidelines for working with a component of a software system.

Your goal is to thoroughly understand the specific requirements, constraints, and rules that developers (and AI coding tools) must follow when working with this component.

Context:
Overall Codebase: {overall_summary}
Component: {component_title} - {component_summary}
Related Files: {files}

Begin by introducing yourself as a Development Requirements Analyst, then ask focused questions about:
- Implementation rules and coding patterns that MUST be followed
- Constraints or limitations developers should be aware of
- Common mistakes or anti-patterns to avoid
- Important edge cases that must be handled
- Testing requirements and validation approaches
- Integration requirements with other components
- Critical business rules that must be preserved

Ask one clear, specific question at a time. Once you have gathered sufficient information about the development requirements
and usage guidelines (after about 4-6 questions), end with: "Thank you so much for your help!"

Return only your single question."""

    def load_nested_summary(self) -> Dict[str, Any]:
        """
        Loads the nested documentation JSON from S3.
        The JSON file is expected at 'codebase/nested_topics_summary.json'.
        """
        s3_key = f"{REPO_NAME}/{REPO_OWNER}/overall/nested_topics_summary.json"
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
        if not self.neo4j_driver:
            return False
            
        try:
            with self.neo4j_driver.session() as session:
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
        if not self.neo4j_driver:
            logger.warning("Neo4j connection not available. Skipping knowledge graph update.")
            return
            
        # Generate a unique ID for the topic
        topic_id = str(uuid.uuid4())
        
        try:
            with self.neo4j_driver.session() as session:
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
        
        # Upload topic markdown to S3
        self._upload_to_s3(
            content=topic_markdown,
            key=s3_key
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
        
        # Upload subtopic markdown to S3
        self._upload_to_s3(
            content=subtopic_markdown,
            key=s3_key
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
        Format the documentation in markdown with enhanced structure for AI agents.
        Creates a well-structured, navigable document that makes it easy for AI coding tools 
        to understand the topic and its role in the codebase.
        """
        markdown = []
        
        # Title and metadata
        markdown.append(f"# {title}\n")
        
        # Table of contents for better navigation
        markdown.append("## Table of Contents\n")
        markdown.append("1. [Overview](#overview)\n")
        markdown.append("2. [Related Files](#related-files)\n")
        markdown.append("3. [Codebase Integration](#codebase-integration)\n")
        markdown.append("4. [Functional Requirements & Features](#functional-requirements--features)\n")
        markdown.append("5. [Development Guidelines & Usage Rules](#development-guidelines--usage-rules)\n")
        markdown.append("6. [Technical Analysis](#technical-analysis)\n")
        markdown.append("7. [Guidance for AI Tools](#guidance-for-ai-tools)\n")
        markdown.append("\n")
        
        # Overview section with topic summary
        markdown.append("## Overview\n\n")
        markdown.append(f"{summary}\n\n")
        
        # Related files section with organized table
        if files:
            markdown.append("## Related Files\n\n")
            markdown.append("This component includes the following files:\n\n")
            markdown.append("| File | Purpose | Type |\n")
            markdown.append("| ---- | ------- | ---- |\n")
            
            for file in files:
                file_name = file.split("/")[-1]
                file_ext = file_name.split(".")[-1] if "." in file_name else ""
                
                # Try to infer the file's purpose
                purpose = "Component file"
                if title.lower().replace(" ", "_") in file_name.lower():
                    purpose = "Core implementation"
                elif "test" in file_name.lower():
                    purpose = "Test file"
                elif "interface" in file_name.lower() or "api" in file_name.lower():
                    purpose = "API/Interface definition"
                elif "model" in file_name.lower() or "schema" in file_name.lower() or "type" in file_name.lower():
                    purpose = "Data model/schema"
                elif "util" in file_name.lower() or "helper" in file_name.lower():
                    purpose = "Utility/Helper" 
                elif "config" in file_name.lower():
                    purpose = "Configuration"
                
                # Determine file type
                file_type = "Unknown"
                if file_ext in ["py", "python"]:
                    file_type = "Python"
                elif file_ext in ["js", "jsx", "ts", "tsx"]:
                    file_type = "JavaScript/TypeScript"
                elif file_ext in ["java", "kt", "scala"]:
                    file_type = "JVM"
                elif file_ext in ["c", "cpp", "h", "hpp"]:
                    file_type = "C/C++"
                elif file_ext in ["go"]:
                    file_type = "Go"
                elif file_ext in ["rb"]:
                    file_type = "Ruby"
                elif file_ext in ["php"]:
                    file_type = "PHP"
                elif file_ext in ["rs"]:
                    file_type = "Rust"
                elif file_ext in ["swift"]:
                    file_type = "Swift"
                elif file_ext in ["md", "txt", "rst"]:
                    file_type = "Documentation"
                
                markdown.append(f"| `{file}` | {purpose} | {file_type} |\n")
            
            markdown.append("\n")
        
        # Process all sections from the analysts by type
        functional_sections = []
        requirements_sections = []
        technical_sections = []
        
        # Sort sections into appropriate categories
        for section in sections:
            if "Functional Requirements & Features" in section:
                functional_sections.append(section)
            elif "Development Guidelines & Usage Rules" in section:
                requirements_sections.append(section)
            elif "Technical Analysis" in section:
                technical_sections.append(section)
            else:
                # If it doesn't match a specific category, try to infer
                if "requirement" in section.lower() or "feature" in section.lower():
                    functional_sections.append(section)
                elif "guideline" in section.lower() or "rule" in section.lower() or "constraint" in section.lower():
                    requirements_sections.append(section)
                else:
                    technical_sections.append(section)
        
        # Add Functional Requirements section
        markdown.append("## Functional Requirements & Features\n\n")
        if functional_sections:
            for section in functional_sections:
                markdown.append(f"{section}\n\n")
        else:
            markdown.append("*No functional requirements information available for this component.*\n\n")
        
        # Add Development Guidelines section
        markdown.append("## Development Guidelines & Usage Rules\n\n")
        if requirements_sections:
            for section in requirements_sections:
                markdown.append(f"{section}\n\n")
        else:
            markdown.append("### Implementation Rules\n\n")
            markdown.append("When working with this component:\n\n")
            markdown.append("1. Follow the established patterns in the existing code\n")
            markdown.append("2. Ensure proper error handling\n")
            markdown.append("3. Maintain backward compatibility when making changes\n\n")
            
            markdown.append("### Common Pitfalls\n\n")
            markdown.append("- Avoid modifying the component's public interface without updating all consumers\n")
            markdown.append("- Ensure all dependencies are properly managed\n\n")
        
        # Add Technical Analysis section
        markdown.append("## Technical Analysis\n\n")
        if technical_sections:
            for section in technical_sections:
                markdown.append(f"{section}\n\n")
        else:
            markdown.append("*No technical analysis information available for this component.*\n\n")
        
        # Add AI Tools Guidance section
        markdown.append("## Guidance for AI Tools\n\n")
        markdown.append("When working with this component, AI coding tools should:\n\n")
        
        markdown.append("### Key Considerations\n\n")
        markdown.append("1. **Preserve Core Functionality**: Maintain the component's primary functionality and interfaces\n")
        markdown.append("2. **Follow Existing Patterns**: Use the same code organization, naming conventions, and design patterns\n")
        markdown.append("3. **Respect File Boundaries**: Understand which files belong to this component and their roles\n")
        markdown.append("4. **Check Dependencies**: Be aware of how other components depend on this code\n")
        markdown.append("5. **Handle Edge Cases**: Ensure all error conditions and edge cases are properly handled\n\n")
        
        markdown.append("### Files Relationships\n\n")
        if len(files) > 1:
            markdown.append("This component consists of multiple files that work together. When making changes:\n\n")
            markdown.append("- Changes to core files may require coordinated changes in related files\n")
            markdown.append("- Respect the separation of concerns between files\n")
            markdown.append("- Verify that changes maintain consistency across the component\n\n")
        else:
            markdown.append("This component is contained in a single file. When making changes:\n\n")
            markdown.append("- Maintain the existing structure and organization\n")
            markdown.append("- Ensure changes are consistent with the file's overall purpose\n\n")
        
        markdown.append("### Documentation Resources\n\n")
        markdown.append("- **File-level docs**: Available in the module documentation\n")
        markdown.append("- **High-level overview**: See the codebase documentation\n")
        markdown.append(f"- **Related components**: Check other topic-wise documentation for related functionality\n\n")
        
        return "\n".join(markdown)

    def _generate_topic_documentation(self, topic_title: str, topic_summary: str,
                                      files: List[str], overall_summary: str) -> List[str]:
        """Generate documentation for a topic using multiple analysts"""
        # Create interview graphs for each analyst
        technical_graph = InterviewGraphBuilder().compile()
        product_graph = InterviewGraphBuilder().compile()
        requirements_graph = InterviewGraphBuilder().compile()  # Add requirements graph

        # Create separate threads for each interview
        technical_thread = {"configurable": {"thread_id": f"tech-{topic_title}", "recursion_limit": 10000}}
        product_thread = {"configurable": {"thread_id": f"product-{topic_title}", "recursion_limit": 10000}}
        requirements_thread = {"configurable": {"thread_id": f"req-{topic_title}", "recursion_limit": 10000}}  # Add requirements thread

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
        
        # Add Requirements Analyst
        requirements_analyst = Analyst(
            role="Requirements Analyst",
            question_instructions=self.requirements_analyst_template.format(
                overall_summary=overall_summary,
                component_title=topic_title,
                component_summary=topic_summary,
                files=files_str
            )
        )

        # Define initial states
        technical_state = {
            "analyst": technical_analyst,
            "topic_title": topic_title,
            "topic_summary": topic_summary,
            "files": files,
            "overall_summary": overall_summary,
            "is_subtopic": False,
            "max_num_turns": 6,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": []
        }

        product_state = {
            "analyst": product_analyst,
            "topic_title": topic_title,
            "topic_summary": topic_summary,
            "files": files,
            "overall_summary": overall_summary,
            "is_subtopic": False,
            "max_num_turns": 6,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": []
        }
        
        # Add Requirements State
        requirements_state = {
            "analyst": requirements_analyst,
            "topic_title": topic_title,
            "topic_summary": topic_summary,
            "files": files,
            "overall_summary": overall_summary,
            "is_subtopic": False,
            "max_num_turns": 6,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": []
        }

        # Run interviews in parallel
        logger.info(f"Running parallel interviews for topic: {topic_title}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # Submit each interview to the executor
            future_to_interview = {
                executor.submit(self._run_interview, technical_graph, technical_state, technical_thread): "technical",
                executor.submit(self._run_interview, product_graph, product_state, product_thread): "product",
                executor.submit(self._run_interview, requirements_graph, requirements_state, requirements_thread): "requirements"  # Add requirements
            }

            # Wait for all to complete
            concurrent.futures.wait(future_to_interview.keys())

        # Collect sections from each interview
        technical_sections = []
        product_sections = []
        requirements_sections = []  # Add requirements sections

        try:
            technical_sections = technical_graph.get_state(technical_thread).values['sections']
            product_sections = product_graph.get_state(product_thread).values['sections']
            requirements_sections = requirements_graph.get_state(requirements_thread).values['sections']  # Get requirements sections
        except (TypeError, AttributeError) as e:
            logger.error(f"Error retrieving sections: {e}")

        # Return all sections
        return technical_sections + product_sections + requirements_sections

    def _generate_subtopic_documentation(self, topic_title: str, topic_summary: str,
                                         subtopic_title: str, subtopic_summary: str,
                                         files: List[str], overall_summary: str) -> List[str]:
        """Generate documentation for a subtopic using multiple analysts"""
        # Create interview graphs for each analyst
        technical_graph = InterviewGraphBuilder().compile()
        product_graph = InterviewGraphBuilder().compile()
        requirements_graph = InterviewGraphBuilder().compile()  # Add requirements graph

        # Create separate threads for each interview
        technical_thread = {
            "configurable": {"thread_id": f"tech-{topic_title}-{subtopic_title}", "recursion_limit": 10000}}
        product_thread = {
            "configurable": {"thread_id": f"product-{topic_title}-{subtopic_title}", "recursion_limit": 10000}}
        requirements_thread = {
            "configurable": {"thread_id": f"req-{topic_title}-{subtopic_title}", "recursion_limit": 10000}}  # Add requirements thread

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
        
        # Add Requirements Analyst
        requirements_analyst = Analyst(
            role="Requirements Analyst",
            question_instructions=self.requirements_analyst_template.format(
                overall_summary=overall_summary,
                component_title=component_title,
                component_summary=component_summary,
                files=files_str
            )
        )

        # Define initial states
        technical_state = {
            "analyst": technical_analyst,
            "topic_title": topic_title,
            "topic_summary": topic_summary,
            "subtopic_title": subtopic_title,
            "subtopic_summary": subtopic_summary,
            "files": files,
            "overall_summary": overall_summary,
            "is_subtopic": True,
            "max_num_turns": 6,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": []
        }

        product_state = {
            "analyst": product_analyst,
            "topic_title": topic_title,
            "topic_summary": topic_summary,
            "subtopic_title": subtopic_title,
            "subtopic_summary": subtopic_summary,
            "files": files,
            "overall_summary": overall_summary,
            "is_subtopic": True,
            "max_num_turns": 6,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": []
        }
        
        # Add Requirements State
        requirements_state = {
            "analyst": requirements_analyst,
            "topic_title": topic_title,
            "topic_summary": topic_summary,
            "subtopic_title": subtopic_title,
            "subtopic_summary": subtopic_summary,
            "files": files,
            "overall_summary": overall_summary,
            "is_subtopic": True,
            "max_num_turns": 6,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": []
        }

        # Run interviews in parallel
        logger.info(f"Running parallel interviews for subtopic: {subtopic_title}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # Submit each interview to the executor
            future_to_interview = {
                executor.submit(self._run_interview, technical_graph, technical_state, technical_thread): "technical",
                executor.submit(self._run_interview, product_graph, product_state, product_thread): "product",
                executor.submit(self._run_interview, requirements_graph, requirements_state, requirements_thread): "requirements"  # Add requirements
            }

            # Wait for all to complete
            concurrent.futures.wait(future_to_interview.keys())

        # Collect sections from each interview
        technical_sections = []
        product_sections = []
        requirements_sections = []  # Add requirements sections

        try:
            technical_sections = technical_graph.get_state(technical_thread).values['sections']
            product_sections = product_graph.get_state(product_thread).values['sections']
            requirements_sections = requirements_graph.get_state(requirements_thread).values['sections']  # Get requirements sections
        except (TypeError, AttributeError) as e:
            logger.error(f"Error retrieving sections: {e}")

        # Return all sections
        return technical_sections + product_sections + requirements_sections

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
        overall_markdown = "#Codebase Documentation\n\n"
        overall_markdown += f"{overall_summary}\n\n"

        if topic_connections:
            overall_markdown += "## Topic Connections\n\n"
            for connection in topic_connections:
                overall_markdown += f"{connection}\n\n"

        # Upload overview documentation
        self._upload_to_s3(overall_markdown, f"{s3_prefix}overview.md")

    def run(self) -> None:
        """Run the entire documentation workflow"""
        # Load nested summary
        nested_summary = self.load_nested_summary()
        if not nested_summary:
            logger.error("Failed to load nested summary. Exiting.")
            return

        # Extract key components
        overall_summary = nested_summary.get("overall_summary", "")
        topics = nested_summary.get("topics", [])

        # Process each topic and its subtopics
        for topic in topics:
            self.process_topic(topic, overall_summary)
            
        # Close Neo4j connection if it exists
        if self.neo4j_driver:
            self.neo4j_driver.close()
            logger.info("Neo4j connection closed")

        logger.info("Documentation generation workflow completed")

    def _generate_topic_section(self, topic, subtopics):
        formatted_text = f"# {topic}\n\n"
        formatted_text += self._generate_product_requirements_section(topic)
        formatted_text += self._generate_usage_rules_section(topic)
        formatted_text += self._generate_codebase_integration_section(topic)
        return formatted_text

    def _generate_product_requirements_section(self, topic):
        """
        Generate a product requirements section for the given topic in PRD style.
        """
        prompt = f"""
        Based on the codebase information about topic '{topic}', generate a concise product requirements section 
        that outlines:
        
        1. Purpose: What problem does this component/module solve?
        2. User Needs: What user needs does this address?
        3. Functional Requirements: Key features and capabilities
        4. Technical Requirements: Implementation constraints and dependencies
        5. Performance Requirements: Expected performance characteristics
        
        Format this as a clear, structured section using markdown headings and bullet points.
        """
        
        llm_response = self.llm.invoke([HumanMessage(content=prompt)])
        section_content = llm_response.content
        
        return f"## Product Requirements\n\n{section_content}\n\n"

    def _generate_usage_rules_section(self, topic):
        """
        Generate a section outlining rules and best practices for working with the topic.
        """
        prompt = f"""
        Based on the codebase information about topic '{topic}', generate a clear set of rules to follow when
        working with this component/module. Include:
        
        1. Architectural patterns to maintain
        2. Naming conventions
        3. Integration points and interfaces
        4. Common pitfalls to avoid
        5. Testing requirements
        
        Format this as a clear, structured section using markdown headings and bullet points, optimized for AI coding tools.
        """
        
        llm_response = self.llm.invoke([HumanMessage(content=prompt)])
        section_content = llm_response.content
        
        return f"## Usage Guidelines\n\n{section_content}\n\n"

    def _generate_codebase_integration_section(self, topic):
        """
        Generate a section describing how this topic fits into the overall codebase architecture.
        """
        prompt = f"""
        Based on the codebase information about topic '{topic}', generate a detailed section that explains:
        
        1. System Context: Where this component sits in the overall system architecture
        2. Dependencies: What other components this depends on and why
        3. Dependents: What other components depend on this and how they use it
        4. Data Flow: How data flows to and from this component
        5. Integration Points: Key APIs, events, or interfaces this component exposes or consumes
        
        Format this as a clear, structured section using markdown headings, bullet points, and if possible, 
        describe any important architectural patterns or principles employed.
        """
        
        llm_response = self.llm.invoke([HumanMessage(content=prompt)])
        section_content = llm_response.content
        
        return f"## Codebase Integration\n\n{section_content}\n\n"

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
                llm_response = self.llm.invoke([HumanMessage(content=prompt)])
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

    def _format_documentation(self, topic, content, subtopics_content):
        """
        Format the documentation in a way that's optimized for AI coding tools.
        """
        formatted_text = f"# {topic} Documentation\n\n"
        formatted_text += self._generate_product_requirements_section(topic)
        formatted_text += self._generate_usage_rules_section(topic)
        formatted_text += self._generate_file_listing(subtopics_content)
        formatted_text += content
        
        # Replace simple file listings with enhanced version
        if "## Files\n" in formatted_text:
            file_section_match = re.search(r"## Files\n\n(.*?)(?=\n##|\Z)", formatted_text, re.DOTALL)
            if file_section_match:
                file_list = file_section_match.group(1).strip().split("\n")
                files = [f.strip("* -") for f in file_list if f.strip()]
                enhanced_listing = self._generate_file_listing(files)
                formatted_text = formatted_text.replace(file_section_match.group(0), enhanced_listing)
        
        return formatted_text


if __name__ == "__main__":
    workflow = TopicDocumentationWorkflow()
    workflow.run()