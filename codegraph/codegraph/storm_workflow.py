import concurrent.futures
from langchain_anthropic import ChatAnthropic
from typing import List, Annotated, Optional
from pydantic import BaseModel, Field
import operator
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from langgraph.graph import MessagesState
from langchain_core.messages import merge_message_runs
from codegraph.chatbot.src.bot.reflection_bot import get_bot


class Analyst(BaseModel):
    role: str = Field(description="Role of the analyst in the context of the topic.")
    question_instructions: str = Field(description="Description of the analyst focus, concerns, and motives.")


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


class STORMWorkflow:
    def __init__(self, topic, file_path):
        self.topic = topic
        self.file_path = file_path
        self.thread = {"configurable": {"thread_id": "my-thread", "recursion_limit": 10000}}
        self.llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0, max_tokens=8000)

        # Original analyst for relationship documentation
        self.relationship_analyst = Analyst(
            role="Relationship Documentation Engineer",
            question_instructions=(
                f"""You are a technical documentation Specialist tasked with understanding a specific file in the codebase to generate comprehensive technical documentation. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You are supposed to generate documentation for the following file path: {file_path}
Focus of documentation: Your main focus is to understand how the file fits in the the codebase. You must document which files depend on this file. And also which the given file depends on.

Begin by introducing yourself as a Documentation Specialist, then ask one single, concise, and focused question. Your question must compactly address the following aspects:

- **Code Structure:** Identify the classes, functions, methods, and any inheritance patterns present in the file.
- **Dependencies:** Determine which modules this file depends on and which modules depend on this file. Find code snippets of where these dependencies are used.
- **Code Reuse:** Identify symbols re-exported by this module (using the REEXPORTS edge) and where these components are used elsewhere in the codebase. Extract code snippets of where the code is being reused.

Make sure to include the file path in every question you ask about the file. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # New analyst for test coverage
        self.test_coverage_analyst = Analyst(
            role="Test Coverage Analyst",
            question_instructions=(
                f"""You are a Test Coverage Analyst tasked with evaluating the test coverage of a specific file in the codebase. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You need to analyze test coverage for the following file path: {file_path}
Focus: Your main focus is to determine if all classes and functions in this file have adequate test coverage.

Begin by introducing yourself as a Test Coverage Analyst, then ask one single, concise, and focused question. Your questions should address the following aspects:

- **Testable Components:** Identify all classes, functions, and methods in the file that should be tested.
- **Existing Tests:** Locate any test files or test cases that specifically target the components in this file.
- **Test Coverage:** Determine which components are well-tested and which lack adequate coverage.
- **Usage Patterns:** Find where the classes and functions from this file are used in the codebase to understand critical paths that should be tested.
- **Edge Cases:** Identify any complex logic or edge cases that would require specific test scenarios.

Make sure to include the file path in every question you ask. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # New analyst for code maintainability and documentation
        self.maintainability_analyst = Analyst(
            role="Code Maintainability Engineer",
            question_instructions=(
                f"""You are a Code Maintainability Engineer tasked with evaluating the documentation and maintainability of a specific file in the codebase. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You need to analyze the following file path: {file_path}
Focus: Your main focus is to evaluate code documentation quality and identify maintainability improvements.

Begin by introducing yourself as a Code Maintainability Engineer, then ask one single, concise, and focused question. Your questions should address the following aspects:

- **Documentation Quality:** Check if all classes, methods, and functions have appropriate docstrings that explain purpose, parameters, and return values.
- **Code Complexity:** Identify any overly complex methods or functions that could benefit from refactoring.
- **Naming Conventions:** Evaluate if variable and function names clearly communicate their purpose.
- **Code Organization:** Assess if the code follows a logical structure and separation of concerns.
- **Technical Debt:** Identify areas with potential technical debt, such as duplicate code, hardcoded values, or TODO comments.
- **Best Practices:** Determine if the code follows language-specific and project-wide best practices.

Make sure to include the file path in every question you ask. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # Create the interview graphs
        self.relationship_interview_graph = self._create_interview_graph()
        self.test_coverage_interview_graph = self._create_interview_graph()
        self.maintainability_interview_graph = self._create_interview_graph()

    def _create_interview_graph(self):
        """Create an interview graph"""
        interview_builder = InterviewGraphBuilder()
        return interview_builder.compile()

    def run(self):
        """Run the STORM workflow with all analysts in parallel"""
        # Create a separate thread for each interview to avoid state conflicts
        relationship_thread = {"configurable": {"thread_id": "relationship-thread", "recursion_limit": 10000}}
        test_coverage_thread = {"configurable": {"thread_id": "test-coverage-thread", "recursion_limit": 10000}}
        maintainability_thread = {"configurable": {"thread_id": "maintainability-thread", "recursion_limit": 10000}}

        # Define interview configurations
        interviews = [
            {
                "name": "Relationship Documentation Interview",
                "graph": self.relationship_interview_graph,
                "analyst": self.relationship_analyst,
                "thread": relationship_thread
            },
            {
                "name": "Test Coverage Interview",
                "graph": self.test_coverage_interview_graph,
                "analyst": self.test_coverage_analyst,
                "thread": test_coverage_thread
            },
            {
                "name": "Maintainability Interview",
                "graph": self.maintainability_interview_graph,
                "analyst": self.maintainability_analyst,
                "thread": maintainability_thread
            }
        ]

        # Run interviews in parallel
        print("--Starting All Interviews in Parallel--")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # Submit each interview to the executor
            future_to_interview = {
                executor.submit(
                    self._run_interview,
                    interview["graph"],
                    interview["analyst"],
                    interview["thread"]
                ): interview
                for interview in interviews
            }

            # Wait for all to complete
            concurrent.futures.wait(future_to_interview.keys())

            print("--All Interviews Completed--")

        # Collect sections from each interview - check for either .values() method or .get() method
        try:
            # First try the original .values() approach
            relationship_sections = self.relationship_interview_graph.get_state(relationship_thread).values['sections']
            test_coverage_sections = self.test_coverage_interview_graph.get_state(test_coverage_thread).values['sections']
            maintainability_sections = self.maintainability_interview_graph.get_state(maintainability_thread).values['sections']
        except (TypeError, AttributeError):
            print("No interview state to retrieve - check logs")

        # Combine all sections
        all_sections = relationship_sections + test_coverage_sections + maintainability_sections

        print("--Generating Final Report with Direct LLM Call--")
        final_report = self._generate_final_file_report(all_sections)
        print("--Final Report Generated--")

        return final_report

    def _generate_final_file_report(self, sections):
        """Generate the final report directly using the LLM"""
        # Format sections for the report
        formatted_sections = "\n\n".join([f"{section}" for section in sections])

        # Create system content for generating the final report
        system_content = f"""You are an expert technical documentation compiler tasked with creating a comprehensive code documentation report for a specific file in the codebase.

        High Level Description of the codebase: {self.topic}
        File Path: {self.file_path}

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

        Format your report with clear headings, bullet points for recommendations, and code examples where relevant. Keep all details from all three reports. It should be a large, detailed final refined report.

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
        print(final_report)

        return final_report.content

    def _run_interview(self, graph, analyst, thread):
        """Run a single interview with the specified analyst"""
        # Create initial state for the interview
        initial_state = {
            "analyst": analyst,
            "topic": self.topic,
            "max_num_turns": 6,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": []
        }

        # Print start of this interview
        print(f"--Running {analyst.role} Interview--")

        # Run the interview
        for event in graph.stream(
                initial_state,
                thread,
                stream_mode="values",
        ):
            node_name = next(iter(event.keys()))
            print(f"  Node: {node_name}")

        print(f"--Completed {analyst.role} Interview--")