from IPython.display import Markdown
from .perspective_agent import ResearchGraphBuilder, InterviewGraphBuilder, Analyst
from langchain_core.runnables import RunnableConfig

class STORMWorkflow:
    def __init__(self, topic, conn, file_path, file_content):
        self.topic = topic
        self.file_path = file_path
        self.file_content = file_content
        self.conn = conn
        self.thread = {"configurable": {"thread_id": "my-thread", "recursion_limit": 10000}}
        self.analyst = Analyst(
                name="Basic Documentation Inquirer",
                role="Generic Documentation Interviewer",
                description=(
                    "Focuses on asking questions to generate generic, "
                    "comprehensive documentation for the code file. Ensures all basic details "
                    "are covered, from function/classes usage to where these functions/classes are used in the repository."
                    "Determines how this file fits into the overall repository, its relevance, "
                    "and the architectural relationships. Asks questions related to its broader "
                    "significance in the project."
                )
            )
        self.interview_graph_1 = InterviewGraphBuilder(self.conn).compile()
        self.interview_graph_2 = InterviewGraphBuilder(self.conn).compile()
        self.interview_graph_3 = InterviewGraphBuilder(self.conn).compile()
        self.research_graph = ResearchGraphBuilder(
            self.interview_graph_1
        ).compile()

    def run(self):
        """Run the STORM workflow"""

        for event in self.research_graph.stream(
                {
                    "topic": self.topic,
                    "analyst": self.analyst
                },
                self.thread,
                stream_mode="values",
        ):
            print("--Node--")
            node_name = next(iter(event.keys()))
            print(node_name)

        final_state = self.research_graph.get_state(self.thread)
        article = final_state.values["final_report"]
        Markdown(article)
