from .perspective_agent import ResearchGraphBuilder, InterviewGraphBuilder, Analyst


class STORMWorkflow:
    def __init__(self, topic, file_path):
        self.topic = topic
        self.file_path = file_path
        self.thread = {"configurable": {"thread_id": "my-thread", "recursion_limit": 10000}}

        # Original analyst for relationship documentation
        self.relationship_analyst = Analyst(
            role="Relationship Documentation Engineer",
            description="Documenting how this file fits in the codebase, including dependencies",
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
            description="Evaluating test coverage for all components in the file",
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
            description="Evaluating code documentation and maintainability",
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

        # Create interview graphs for each analyst
        self.relationship_interview_graph = self._create_interview_graph(self.relationship_analyst)
        self.test_coverage_interview_graph = self._create_interview_graph(self.test_coverage_analyst)
        self.maintainability_interview_graph = self._create_interview_graph(self.maintainability_analyst)

        # Create research graph with all interview graphs
        self.research_graph = ResearchGraphBuilder(
            self.relationship_interview_graph,
            self.test_coverage_interview_graph,
            self.maintainability_interview_graph
        ).compile()

    def _create_interview_graph(self, analyst):
        """Create an interview graph for a specific analyst"""
        interview_builder = InterviewGraphBuilder()
        return interview_builder.compile()

    def run(self):
        """Run the STORM workflow with all analysts"""
        # Setup the initial state with all analysts
        initial_state = {
            "topic": self.topic,
            "analysts": {
                "relationship": self.relationship_analyst,
                "test_coverage": self.test_coverage_analyst,
                "maintainability": self.maintainability_analyst
            }
        }

        # Stream the execution
        for event in self.research_graph.stream(
                initial_state,
                self.thread,
                stream_mode="values",
        ):
            print("--Node--")
            node_name = next(iter(event.keys()))
            print(node_name)

        # Get the final report
        final_state = self.research_graph.get_state(self.thread)
        article = final_state.values["final_report"]
        return article