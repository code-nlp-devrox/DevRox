from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from typing import List, Annotated, Optional
from pydantic import BaseModel, Field
import operator
from typing_extensions import TypedDict
from IPython.display import Image, display
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from langgraph.graph import MessagesState
from langchain_core.messages import merge_message_runs
from .text_to_cypher import text_to_cypher
from .config import SCHEMA_INFO, answer_instructions, question_instructions, search_instructions, intro_conclusion_instructions,report_writer_instructions, section_writer_instructions
from langgraph.prebuilt import ToolNode

class Analyst(BaseModel):
    name: str = Field(description="Name of the analyst.")
    role: str = Field(description="Role of the analyst in the context of the topic.")
    description: str = Field(description="Description of the analyst focus, concerns, and motives.")

    @property
    def persona(self) -> str:
        return f"Name: {self.name}\nRole: {self.role}\nDescription: {self.description}\n"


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
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)
        self.anthropic_llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)
        self.builder = StateGraph(InterviewState)
        self.memory = MemorySaver()
        self._setup_nodes()
        self._setup_edges()
        self.question_instructions = question_instructions
        self.search_instructions = SystemMessage(content=search_instructions)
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

        system_message = self.question_instructions.format(
            goals=analyst.persona,
            SCHEMA_INFO=SCHEMA_INFO,
            topic=state["topic"]
        )
        question = self.llm.invoke([SystemMessage(content=system_message)] + messages)
        print(f"Question: {question.content}")
        return {"messages": [question]}

    def _generate_answer_kg(self, state: InterviewState):
        """Retrieve docs from kg web search"""
        nl_query = state["messages"][-1].content
        answer = text_to_cypher(nl_query)
        print(f"Answer: {answer}")
        return {"messages": [answer]}

    def _generate_answer(self, state: InterviewState):
        """Node to answer a question"""
        analyst = state["analyst"]
        messages = state["messages"]
        context = state["context"]

        system_message = answer_instructions.format(goals=analyst.persona, context=context, topic=state["topic"])
        answer = self.anthropic_llm.invoke([SystemMessage(content=system_message)] + messages)
        answer.name = "expert"
        print(f"Interview Answer: {answer.content}")
        return {"messages": [answer]}

    def _save_interview(self, state: InterviewState):
        """Save interviews"""
        messages = state["messages"]
        interview = merge_message_runs(messages)
        print (f"Interview: {interview}")
        return {"interview": interview}

    def _write_section(self, state: InterviewState):
        """Write a section based on the interview"""
        messages = state["messages"]
        interview = state["interview"]
        #context = state["context"]
        analyst = state["analyst"]

        system_message = section_writer_instructions.format(focus=analyst.description, topic=state["topic"])
        section = self.llm.invoke(
            [SystemMessage(content=system_message)] +
            [HumanMessage(content=f"Use this source to write your section: {interview}")]
        )
        return {"sections": [section.content]}

    def _route_messages(self, state: InterviewState, name: str = "expert"):
        """Route between question and answer"""
        messages = state["messages"]
        max_num_turns = state.get('max_num_turns', 9)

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
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)
        self.builder = StateGraph(ResearchGraphState)
        self.memory = MemorySaver()
        self.interview_graph_1 = interview_graph_1
        self._setup_nodes()
        self._setup_edges()

    def _setup_nodes(self):
        """Initialize all nodes for the research graph"""
        self.builder.add_node("conduct_interview_1", self.interview_graph_1)
        self.builder.add_node("write_report", self._write_report)
        self.builder.add_node("write_introduction", self._write_introduction)
        self.builder.add_node("write_conclusion", self._write_conclusion)
        self.builder.add_node("finalize_report", self._finalize_report)

    def _setup_edges(self):
        """Set up the flow between nodes"""
        self.builder.add_edge(START, "conduct_interview_1")
        self.builder.add_edge("conduct_interview_1", "write_report")
        self.builder.add_edge("conduct_interview_1", "write_introduction")
        self.builder.add_edge("conduct_interview_1", "write_conclusion")
        self.builder.add_edge(
            ["write_conclusion", "write_report", "write_introduction"],
            "finalize_report"
        )
        self.builder.add_edge("finalize_report", END)

    def _write_report(self, state: ResearchGraphState):
        """Write the main report content"""
        sections = state["sections"]
        topic = state["topic"]

        formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

        system_message = report_writer_instructions.format(
            topic=topic,
            context=formatted_str_sections
        )
        report = self.llm.invoke(
            [SystemMessage(content=system_message)] +
            [HumanMessage(content="Write a report based upon these memos.")]
        )
        return {"content": report.content}

    def _write_introduction(self, state: ResearchGraphState):
        """Write the report introduction"""
        sections = state["sections"]
        topic = state["topic"]
        formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

        instructions = intro_conclusion_instructions.format(
            topic=topic,
            formatted_str_sections=formatted_str_sections
        )
        intro = self.llm.invoke(
            [instructions] +
            [HumanMessage(content="Write the report introduction")]
        )
        return {"introduction": intro.content}

    def _write_conclusion(self, state: ResearchGraphState):
        """Write the report conclusion"""
        sections = state["sections"]
        topic = state["topic"]
        formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

        instructions = intro_conclusion_instructions.format(
            topic=topic,
            formatted_str_sections=formatted_str_sections
        )
        conclusion = self.llm.invoke(
            [instructions] +
            [HumanMessage(content="Write the report conclusion")]
        )
        return {"conclusion": conclusion.content}

    def _finalize_report(self, state: ResearchGraphState):
        """Finalize the complete report"""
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
        print(f"Final Report: {final_report}")  # Print the final report (final_report)
        return {"final_report": final_report}

    def compile(self):
        """Compile the research graph"""
        return self.builder.compile(checkpointer=MemorySaver())

    def visualize(self):
        """Generate a visual representation of the graph"""
        graph = self.compile()
        return Image(graph.get_graph(xray=1).draw_mermaid_png())
