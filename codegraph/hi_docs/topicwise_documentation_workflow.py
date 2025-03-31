import concurrent.futures
import json
import logging
import os
from typing import Dict, Any, List, Optional, Annotated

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
        self.llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)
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
        elif "Product" in analyst.role:
            section_title = "Functional Requirements & Features"
            focus = "the functional requirements and product features"
        else:
            section_title = "Component Analysis"
            focus = "the general functionality and purpose"

        system_content = f"""You are a technical documentation writer specializing in {focus}.

Your task is to write a detailed section titled "{section_title}" for the {document_type} "{component_name}" 
based on the interview transcript provided.

The documentation should:
1. Summarize the key points from the interview about this {document_type}
2. Provide specific details about implementation, design patterns, and architecture
3. Explain how this component interacts with other parts of the system
4. Highlight any important technical considerations or limitations
5. Offer clear insights into its purpose and functionality

Write in a professional, technical style appropriate for software documentation.
Use markdown formatting with headings, lists, and code blocks where appropriate.
"""

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content=f"Use this interview transcript to write your documentation section: {interview}")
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
        self.llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0, max_tokens=8000)
        self.s3_client = boto3.client("s3")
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

        # Upload topic markdown to S3
        self._upload_to_s3(
            content=topic_markdown,
            key=f"{s3_prefix}{topic_slug}/{topic_slug}.md"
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

        # Generate subtopic documentation using both analysts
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

        # Upload subtopic markdown to S3
        self._upload_to_s3(
            content=subtopic_markdown,
            key=f"{s3_prefix}{topic_slug}/{subtopic_slug}.md"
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
        """Format the documentation in markdown"""
        markdown = f"# {title}\n\n"
        markdown += f"{summary}\n\n"

        if files:
            markdown += "## Related Files\n\n"
            for file in files:
                markdown += f"- `{file}`\n"
            markdown += "\n"

        # Add all sections
        for section in sections:
            markdown += f"{section}\n\n"

        return markdown

    def _generate_topic_documentation(self, topic_title: str, topic_summary: str,
                                      files: List[str], overall_summary: str) -> List[str]:
        """Generate documentation for a topic using multiple analysts"""
        # Create interview graphs for each analyst
        technical_graph = InterviewGraphBuilder().compile()
        product_graph = InterviewGraphBuilder().compile()

        # Create separate threads for each interview
        technical_thread = {"configurable": {"thread_id": f"tech-{topic_title}", "recursion_limit": 10000}}
        product_thread = {"configurable": {"thread_id": f"product-{topic_title}", "recursion_limit": 10000}}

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

        # Run interviews in parallel
        logger.info(f"Running parallel interviews for topic: {topic_title}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # Submit each interview to the executor
            future_to_interview = {
                executor.submit(self._run_interview, technical_graph, technical_state, technical_thread): "technical",
                executor.submit(self._run_interview, product_graph, product_state, product_thread): "product"
            }

            # Wait for all to complete
            concurrent.futures.wait(future_to_interview.keys())

        # Collect sections from each interview
        technical_sections = []
        product_sections = []

        try:
            technical_sections = technical_graph.get_state(technical_thread).values['sections']
            product_sections = product_graph.get_state(product_thread).values['sections']
        except (TypeError, AttributeError) as e:
            logger.error(f"Error retrieving sections: {e}")

        return technical_sections + product_sections

    def _generate_subtopic_documentation(self, topic_title: str, topic_summary: str,
                                         subtopic_title: str, subtopic_summary: str,
                                         files: List[str], overall_summary: str) -> List[str]:
        """Generate documentation for a subtopic using multiple analysts"""
        # Create interview graphs for each analyst
        technical_graph = InterviewGraphBuilder().compile()
        product_graph = InterviewGraphBuilder().compile()

        # Create separate threads for each interview
        technical_thread = {
            "configurable": {"thread_id": f"tech-{topic_title}-{subtopic_title}", "recursion_limit": 10000}}
        product_thread = {
            "configurable": {"thread_id": f"product-{topic_title}-{subtopic_title}", "recursion_limit": 10000}}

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

        # Run interviews in parallel
        logger.info(f"Running parallel interviews for subtopic: {subtopic_title}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # Submit each interview to the executor
            future_to_interview = {
                executor.submit(self._run_interview, technical_graph, technical_state, technical_thread): "technical",
                executor.submit(self._run_interview, product_graph, product_state, product_thread): "product"
            }

            # Wait for all to complete
            concurrent.futures.wait(future_to_interview.keys())

        # Collect sections from each interview
        technical_sections = []
        product_sections = []

        try:
            technical_sections = technical_graph.get_state(technical_thread).values['sections']
            product_sections = product_graph.get_state(product_thread).values['sections']
        except (TypeError, AttributeError) as e:
            logger.error(f"Error retrieving sections: {e}")

        return technical_sections + product_sections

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

        logger.info("Documentation generation workflow completed")


if __name__ == "__main__":
    workflow = TopicDocumentationWorkflow()
    workflow.run()