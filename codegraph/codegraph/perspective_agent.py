from langchain_anthropic import ChatAnthropic
from typing import List, Annotated, Optional
from pydantic import BaseModel, Field
import operator
from typing_extensions import TypedDict
from IPython.display import Image
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from langgraph.graph import MessagesState
from langchain_core.messages import merge_message_runs
from .config import SCHEMA_INFO, answer_instructions, question_instructions, search_instructions, \
    intro_conclusion_instructions, report_writer_instructions, section_writer_instructions, review_instructions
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
        self.question_instructions = question_instructions
        self.search_instructions = search_instructions
        self.answer_instructions = answer_instructions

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

        # Format the system message
        system_content = self.question_instructions.format(
            goals=analyst.persona,
            SCHEMA_INFO=SCHEMA_INFO,
            topic=state["topic"]
        )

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
                # Generate a default exploratory question about the module
                default_question = f"What classes and functions are defined in the {state['topic']} module?"
                return {"messages": [AIMessage(content=default_question)]}

            print(f"Generated Knowledge Graph Question: {question.content}")
            return {"messages": [question]}

        except Exception as e:
            print(f"Error in question generation: {e}")
            # Generate a fallback structural question about the module
            fallback_question = f"What classes and functions are defined in the {state['topic']} module?"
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

        system_content = section_writer_instructions.format(
            focus=analyst.description,
            topic=state["topic"]
        )

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content=f"Use this source to write your section: {interview}")
        ]

        section = self.llm.invoke(message_list)
        return {"sections": [section.content]}

    def _route_messages(self, state: InterviewState, name: str = "expert"):
        """Route between question and answer"""
        messages = state["messages"]
        max_num_turns = state.get('max_num_turns', 12)

        num_responses = len(
            [m for m in messages if isinstance(m, AIMessage)]
        )

        if num_responses >= max_num_turns:
            return 'save_interview'

        last_question = messages[-2]
        if "Thank you so much for your help" in last_question.content:
            return 'save_interview'
        else:
            return "ask_question"

    def compile(self):
        """Compile the interview graph"""
        return self.builder.compile(
            checkpointer=self.memory
        ).with_config(run_name="Conduct Interviews")


class ResearchGraphBuilder:
    def __init__(self, interview_graph_1):
        self.llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)
        self.builder = StateGraph(ResearchGraphState)
        self.memory = MemorySaver()
        self.interview_graph_1 = interview_graph_1
        self._setup_nodes()
        self._setup_edges()

    def _setup_nodes(self):
        """Initialize all nodes for the research graph"""
        self.builder.add_node("conduct_interview_1", self.interview_graph_1)
        #self.builder.add_node("write_report", self._write_report)
        #self.builder.add_node("write_introduction", self._write_introduction)
        #self.builder.add_node("write_conclusion", self._write_conclusion)
        self.builder.add_node("finalize_report", self._finalize_report)

    def _setup_edges(self):
        """Set up the flow between nodes"""
        self.builder.add_edge(START, "conduct_interview_1")
        self.builder.add_edge("conduct_interview_1", "finalize_report") # Substituting "write_report" and simplifying workflow
        #self.builder.add_edge("conduct_interview_1", "write_introduction")
        #self.builder.add_edge("conduct_interview_1", "write_conclusion")
        #self.builder.add_edge(
        #    ["write_conclusion", "write_report", "write_introduction"],
        #    "finalize_report"
        #)
        self.builder.add_edge("finalize_report", END)

    def _write_report(self, state: ResearchGraphState):
        """Write the main report content"""
        sections = state["sections"]
        topic = state["topic"]

        formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

        system_content = report_writer_instructions.format(
            topic=topic,
            context=formatted_str_sections
        )

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content="Write a report based upon these memos.")
        ]

        report = self.llm.invoke(message_list)
        return {"content": report.content}

    def _write_introduction(self, state: ResearchGraphState):
        """Write the report introduction"""
        sections = state["sections"]
        topic = state["topic"]
        formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

        system_content = intro_conclusion_instructions.format(
            topic=topic,
            formatted_str_sections=formatted_str_sections
        )

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content="Write the report introduction")
        ]

        intro = self.llm.invoke(message_list)
        return {"introduction": intro.content}

    def _write_conclusion(self, state: ResearchGraphState):
        """Write the report conclusion"""
        sections = state["sections"]
        topic = state["topic"]
        formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

        system_content = intro_conclusion_instructions.format(
            topic=topic,
            formatted_str_sections=formatted_str_sections
        )

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content="Write the report conclusion")
        ]

        conclusion = self.llm.invoke(message_list)
        return {"conclusion": conclusion.content}

    def _finalize_report(self, state: ResearchGraphState):
        """Review the Report"""
        """
        content = state["content"]

        if content.startswith("## Insights"):
            content = content.strip("## Insights")

        if "## Sources" in content:
            try:
                content, sources = content.split("\n## Sources\n")
            except:
                sources = None
        else:
            sources = None

        final_report = (
                state["introduction"] + "\n\n---\n\n" +
                content + "\n\n---\n\n" +
                state["conclusion"]
        )

        if sources is not None:
            final_report += "\n\n## Sources\n" + sources
        print(f"Final Report: {final_report}")
        return {"final_report": final_report}
        """
        sections = state["sections"]
        topic = state["topic"]
        formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

        system_content = review_instructions.format(
            topic=topic,
            formatted_str_sections=formatted_str_sections
        )

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content="Review the final report")
        ]

        conclusion = self.llm.invoke(message_list)
        return {"final_report": conclusion.content}

    def compile(self):
        """Compile the research graph"""
        return self.builder.compile(checkpointer=MemorySaver())

    def visualize(self):
        """Generate a visual representation of the graph"""
        graph = self.compile()
        return Image(graph.get_graph(xray=1).draw_mermaid_png())