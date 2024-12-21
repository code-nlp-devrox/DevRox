from IPython.display import Markdown
from .perspective_agent import ResearchGraphBuilder, InterviewGraphBuilder, Analyst

class STORMWorkflow:
    def __init__(self, topic, conn, file_path, file_content):
        self.topic = topic
        self.file_path = file_path
        self.file_content = file_content
        self.conn = conn
        self.thread = {"configurable": {"thread_id": "1"}}
        self.analysts = [
            Analyst(
                name="Basic Documentation Inquirer",
                role="Generic Documentation Interviewer",
                description=(
                    "Focuses on asking fundamental questions about how to generate generic, "
                    "comprehensive documentation for the code file. Ensures all basic details "
                    "are covered, from function usage to docstring presence."
                )
            ),
            Analyst(
                name="Repository Integration Analyst",
                role="Repo-Significance Interviewer",
                description=(
                    "Determines how this file fits into the overall repository, its relevance, "
                    "and the architectural relationships. Asks questions related to its broader "
                    "significance in the project."
                )
            ),
            Analyst(
                name="Quality and Coverage Analyst",
                role="Quality Improvement Interviewer",
                description=(
                    "Evaluates code standards, style guidelines, test coverage, and potential "
                    "improvements. Ensures best practices are followed and that the file is "
                    "adequately tested within the codebase."
                )
            )
        ]
        self.interview_graph = InterviewGraphBuilder(self.conn).compile()
        self.research_graph = ResearchGraphBuilder(
            self.interview_graph
        ).compile()

    def run(self):
        input_data = {
            "file_path": self.file_path,
            "file_content": self.file_content,
            "analysts": self.analysts,
            "topic": self.topic,
            "conn": self.conn
        }

        for event in self.research_graph.stream(
                input_data,
                self.thread,
                stream_mode="values"
        ):
            print("--Node--")
            node_name = next(iter(event.keys()))
            print(node_name)

        final_state = self.research_graph.get_state(self.thread)
        report = final_state.values.get('final_report')
        Markdown(report)
