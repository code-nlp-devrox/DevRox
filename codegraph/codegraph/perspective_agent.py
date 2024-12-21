from langchain_openai import ChatOpenAI
from typing import List, Annotated
from pydantic import BaseModel, Field
import operator
from typing_extensions import TypedDict
from IPython.display import Image, display
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import MessagesState
from langchain_core.messages import get_buffer_string
from langgraph.constants import Send
from .agents.primary_agent import PrimaryAgent
from .agents.refinement_agent import RefinementAgent
from .agents.translation_agent import SCHEMA_INFO
from .agents.iterative_agent import IterativePipeline
from .config import answer_instructions, question_instructions, search_instructions, intro_conclusion_instructions,report_writer_instructions, section_writer_instructions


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


class InterviewState(MessagesState):
    max_num_turns: int
    context: Annotated[list, operator.add]
    analyst: Analyst
    interview: str
    sections: list


class ResearchGraphState(TypedDict):
    topic: str
    analysts: List[Analyst]
    sections: Annotated[list, operator.add]
    introduction: str
    content: str
    conclusion: str
    final_report: str


# Graph Builder Classes
class InterviewGraphBuilder:
    def __init__(self, conn):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        self.builder = StateGraph(InterviewState)
        self.memory = MemorySaver()
        self.conn = conn
        self._setup_nodes()
        self._setup_edges()
        self.question_instructions = question_instructions
        self.search_instructions = SystemMessage(content=search_instructions)
        self.answer_instructions = answer_instructions
        self.primary_agent = PrimaryAgent(conn)
        self.iterative_pipeline = IterativePipeline(self.primary_agent, self.refinement_agent)
        self.refinement_agent = RefinementAgent()

    def _setup_nodes(self):
        """Initialize all nodes for the interview graph"""
        self.builder.add_node("ask_question", self._generate_question)
        self.builder.add_node("search_web", self._search_web)
        self.builder.add_node("answer_question", self._generate_answer)
        self.builder.add_node("save_interview", self._save_interview)
        self.builder.add_node("write_section", self._write_section)

    def _setup_edges(self):
        """Set up the flow between nodes"""
        self.builder.add_edge(START, "ask_question")
        self.builder.add_edge("ask_question", "search_web")
        self.builder.add_edge("search_web", "answer_question")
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
            SCHEMA_INFO=SCHEMA_INFO
        )
        question = self.llm.invoke([SystemMessage(content=system_message)] + messages)
        return {"messages": [question]}

    def _search_web(self, state: InterviewState):
        """Retrieve docs from web search"""
        structured_llm = self.llm.with_structured_output(SearchQuery)
        search_query = structured_llm.invoke([self.search_instructions] + state['messages'])
        search_docs = self.iterative_pipeline.solve(search_query)

        formatted_search_docs = "\n\n---\n\n".join(
            [f'<Document href="{doc["url"]}"/>\n{doc["content"]}\n</Document>'
             for doc in search_docs]
        )
        return {"context": [formatted_search_docs]}

    def _generate_answer(self, state: InterviewState):
        """Node to answer a question"""
        analyst = state["analyst"]
        messages = state["messages"]
        context = state["context"]

        system_message = answer_instructions.format(goals=analyst.persona, context=context)
        answer = self.llm.invoke([SystemMessage(content=system_message)] + messages)
        answer.name = "expert"
        return {"messages": [answer]}

    def _save_interview(self, state: InterviewState):
        """Save interviews"""
        messages = state["messages"]
        interview = get_buffer_string(messages)
        return {"interview": interview}

    def _write_section(self, state: InterviewState):
        """Write a section based on the interview"""
        interview = state["interview"]
        context = state["context"]
        analyst = state["analyst"]

        system_message = section_writer_instructions.format(focus=analyst.description)
        section = self.llm.invoke(
            [SystemMessage(content=system_message)] +
            [HumanMessage(content=f"Use this source to write your section: {context}")]
        )
        return {"sections": [section.content]}

    def _route_messages(self, state: InterviewState, name: str = "expert"):
        """Route between question and answer"""
        messages = state["messages"]
        max_num_turns = state.get('max_num_turns', 2)

        num_responses = len(
            [m for m in messages if isinstance(m, AIMessage) and m.name == name]
        )

        if num_responses >= max_num_turns:
            return 'save_interview'

        last_question = messages[-2]
        if "Thank you so much for your help" in last_question.content:
            return 'save_interview'
        return "ask_question"

    def compile(self):
        """Compile the interview graph"""
        return self.builder.compile(
            checkpointer=self.memory
        ).with_config(run_name="Conduct Interviews")


class ResearchGraphBuilder:
    def __init__(self, interview_graph):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        self.builder = StateGraph(ResearchGraphState)
        self.memory = MemorySaver()
        self.interview_graph = interview_graph
        self._setup_nodes()
        self._setup_edges()

    def _setup_nodes(self):
        """Initialize all nodes for the research graph"""
        self.builder.add_node("conduct_interview", self.interview_graph)
        self.builder.add_node("write_report", self._write_report)
        self.builder.add_node("write_introduction", self._write_introduction)
        self.builder.add_node("write_conclusion", self._write_conclusion)
        self.builder.add_node("finalize_report", self._finalize_report)

    def _setup_edges(self):
        """Set up the flow between nodes"""
        self.builder.add_edge(START, "create_analysts")
        self.builder.add_edge("create_analysts", "human_feedback")
        self.builder.add_edge("conduct_interview", "write_report")
        self.builder.add_edge("conduct_interview", "write_introduction")
        self.builder.add_edge("conduct_interview", "write_conclusion")
        self.builder.add_edge(
            ["write_conclusion", "write_report", "write_introduction"],
            "finalize_report"
        )
        self.builder.add_edge("finalize_report", END)

        self.builder.add_conditional_edges(
            "human_feedback",
            self._initiate_all_interviews,
            ["create_analysts", "conduct_interview"]
        )

    def _initiate_all_interviews(self, state: ResearchGraphState):
        """Initiate all interviews in parallel"""
        human_analyst_feedback = state.get('human_analyst_feedback')
        if human_analyst_feedback:
            return "create_analysts"

        topic = state["topic"]
        return [
            Send("conduct_interview", {
                "analyst": analyst,
                "messages": [
                    HumanMessage(content=f"So you said you were writing an article on {topic}?")
                ]
            }) for analyst in state["analysts"]
        ]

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

        return {"final_report": final_report}

    def compile(self):
        """Compile the research graph"""
        return self.builder.compile(
            interrupt_before=['human_feedback'],
            checkpointer=self.memory
        )

    def visualize(self):
        """Generate a visual representation of the graph"""
        graph = self.compile()
        return Image(graph.get_graph(xray=1).draw_mermaid_png())
