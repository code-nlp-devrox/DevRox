from langchain_anthropic import ChatAnthropic
from typing import List, Annotated, Optional
from pydantic import BaseModel, Field
import operator
from typing_extensions import TypedDict
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from langgraph.graph import MessagesState
from langchain_core.messages import merge_message_runs
from .config import intro_conclusion_instructions, report_writer_instructions, section_writer_instructions, review_instructions
from codegraph.chatbot.src.bot.reflection_bot import get_bot

class Analyst(BaseModel):
    role: str = Field(description="Role of the analyst in the context of the topic.")
    description: str = Field(description="Description of the analyst focus, concerns, and motives.")

    @property
    def persona(self) -> str:
        return f"Role: {self.role}\nDescription: {self.description}\n"


class SearchQuery(BaseModel):
    search_query: str = Field(
        None,
        description="Generate a question in natural language which will them be translated to a Neo4j Knowledge Graph query."
    )

def add_messages(left, right):
    if not isinstance(left, list):
        left = [left]
    if not isinstance(right, list):
        right = [right]
    return left + right


def update_references(references, new_references):
    if not references:
        references = {}
    references.update(new_references)
    return references


class InterviewState(MessagesState):
    messages: Annotated[List[AnyMessage], add_messages]
    references: Annotated[Optional[dict], update_references]
    max_num_turns: int
    context: Annotated[list, operator.add]
    analyst: Analyst
    topic: str
    interview: str
    sections: list


class ResearchGraphState(TypedDict):
    topic: str
    analyst: Analyst
    sections: Annotated[list, operator.add]
    introduction: str
    content: str
    conclusion: str
    final_report: str


# Graph Builder Classes
class InterviewGraphBuilder:
    def __init__(self):
        self.llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)
        self.builder = StateGraph(InterviewState)
        self.memory = MemorySaver()
        self._setup_nodes()
        self._setup_edges()

    def _setup_nodes(self):
        """Initialize all nodes for the interview graph"""
        self.builder.add_node("ask_question", self._generate_question)
        self.builder.add_node("answer_question", self._generate_answer_kg)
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
        """Node to generate questions for Knowledge Graph"""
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

        # Always add a new human prompt to trigger a fresh question generation.
        message_list.append(HumanMessage(content="Please ask your next question."))

        try:
            question = self.llm.invoke(message_list)

            # Validate response and ensure it's suitable for knowledge graph querying
            if not question or not question.content or question.content.strip() == "":
                # Generate a default question appropriate for the analyst's role
                default_question = f"What classes and functions are defined in the {state['topic']} module and how are they used?"
                return {"messages": [AIMessage(content=default_question)]}

            print(f"Generated Knowledge Graph Question: {question.content}")
            return {"messages": [question]}

        except Exception as e:
            print(f"Error in question generation: {e}")
            # Generate a fallback structural question
            fallback_question = f"Can you provide information about the {state['topic']} module structure and its usage patterns?"
            return {"messages": [AIMessage(content=fallback_question)]}

    def _generate_answer_kg(self, state: InterviewState):
        """Retrieve docs from kg web search"""
        reflection_bot = get_bot()
        try:
            nl_query = state["messages"][-1].content
            if not nl_query:
                return {
                    "messages": [AIMessage(content="I need a valid query to search. Could you please provide one?")]}

            print(f"Processing query in perspective agent: {nl_query}")
            # Create proper input dictionary
            query_input = {"query": nl_query}

            # Call reflection with the query
            answer = reflection_bot.analyze(query=query_input["query"])

            # Ensure we have an AIMessage
            if not isinstance(answer, AIMessage):
                answer = AIMessage(content=str(answer))

            print(f"Answer: {answer.content}")
            return {"messages": [answer]}

        except Exception as e:
            print(f"Error in knowledge graph query: {e}")
            return {"messages": [
                AIMessage(content="I encountered an issue while searching. Could you rephrase your question?")]}

    def _save_interview(self, state: InterviewState):
        """Save interviews"""
        messages = state["messages"]
        interview = merge_message_runs(messages)
        print(f"Interview: {interview}")
        return {"interview": interview}

    def _write_section(self, state: InterviewState):
        """Write a section based on the interview"""
        interview = state["interview"]
        analyst = state["analyst"]

        # Create appropriate system content based on analyst role
        if "Test Coverage" in analyst.role:
            section_title = "Test Coverage Analysis"
            focus = "evaluating the test coverage of all components in the file"
        elif "Maintainability" in analyst.role:
            section_title = "Code Documentation and Maintainability Analysis"
            focus = "assessing documentation quality and identifying maintainability improvements"
        else:  # Default relationship documentation
            section_title = "File Relationships and Dependencies"
            focus = "documenting how this file fits in the codebase, including its dependencies"

        system_content = f"""You are a technical documentation writer specializing in {focus}.

Your task is to write a detailed section titled "{section_title}" for a comprehensive code documentation report based on the interview transcript provided.

The analysis should:
1. Summarize the key findings from the interview
2. Provide specific details and examples from the codebase
3. Identify any issues or gaps discovered
4. Offer clear, actionable recommendations for improvement

Write in a professional, technical style appropriate for software documentation.
Use markdown formatting with headings, lists, and code blocks where appropriate.
"""

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content=f"Use this interview transcript to write your section: {interview}")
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
        ).with_config(run_name="Conduct Interviews")


class ResearchGraphBuilder:
    def __init__(self, relationship_interview_graph, test_coverage_interview_graph, maintainability_interview_graph):
        self.llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)
        self.builder = StateGraph(ResearchGraphState)
        self.memory = MemorySaver()

        # Store all interview graphs
        self.relationship_interview_graph = relationship_interview_graph
        self.test_coverage_interview_graph = test_coverage_interview_graph
        self.maintainability_interview_graph = maintainability_interview_graph

        self._setup_nodes()
        self._setup_edges()

    def _setup_nodes(self):
        """Initialize all nodes for the research graph"""
        # Add nodes for each interview process
        self.builder.add_node("conduct_relationship_interview", self.relationship_interview_graph)
        self.builder.add_node("conduct_test_coverage_interview", self.test_coverage_interview_graph)
        self.builder.add_node("conduct_maintainability_interview", self.maintainability_interview_graph)

        # Add node for final report compilation
        self.builder.add_node("finalize_report", self._finalize_report)

    def _setup_edges(self):
        """Set up the flow between nodes"""
        # Start with all interviews in parallel
        self.builder.add_edge(START, "conduct_relationship_interview")
        self.builder.add_edge(START, "conduct_test_coverage_interview")
        self.builder.add_edge(START, "conduct_maintainability_interview")

        # All interviews must complete before finalizing the report
        self.builder.add_edge(
            ["conduct_relationship_interview", "conduct_test_coverage_interview", "conduct_maintainability_interview"],
            "finalize_report"
        )

        # End the process after finalizing the report
        self.builder.add_edge("finalize_report", END)

    def _finalize_report(self, state: ResearchGraphState):
        """Compile a comprehensive report from all analyst outputs"""
        # Collect all sections from all interviews
        all_sections = state.get("sections", [])
        topic = state["topic"]

        # Format sections for the report
        formatted_sections = "\n\n".join([f"{section}" for section in all_sections])

        # Create system content for generating the final report
        system_content = f"""You are an expert technical documentation compiler tasked with creating a comprehensive code documentation report.

Topic: {topic}

You have been provided with analysis from three different specialists:
1. A Relationship Documentation Engineer who documented how the file fits in the codebase and its dependencies
2. A Test Coverage Analyst who evaluated if all components have adequate test coverage
3. A Code Maintainability Engineer who assessed documentation quality and maintainability issues

Please compile a well-structured, cohesive report that includes:

1. An introduction summarizing the file and its role in the codebase
2. A section on file relationships and dependencies
3. A section on test coverage assessment with clear recommendations for improvement
4. A section on code documentation quality and maintainability with actionable suggestions
5. A conclusion with overall assessment and prioritized recommendations

Format your report with clear headings, bullet points for recommendations, and code examples where relevant.

Source material:
{formatted_sections}"""

        # Generate the final report
        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(
                content="Please compile the comprehensive technical documentation report based on all analyst inputs.")
        ]

        # Invoke the LLM to create the final report
        final_report = self.llm.invoke(message_list)
        return {"final_report": final_report.content}

    def compile(self):
        """Compile the research graph"""
        return self.builder.compile(checkpointer=MemorySaver())