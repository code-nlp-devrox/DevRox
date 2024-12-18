# storm_workflow.py
from .codexgraph_expert import CodexgraphExpert
from .perspective_agent import PerspectiveAgent

class APIPerspective(PerspectiveAgent):
    def initial_questions(self):
        return ["list_classes", "list_functions"]

    # Could add follow_up_questions logic if needed.

class STORMWorkflow:
    def __init__(self, conn, file_path):
        self.file_path = file_path
        self.expert = CodexgraphExpert(conn)
        self.perspectives = [APIPerspective("API", self.expert)]
        # Add Architecture, Performance, Integration perspectives as needed.

    def run(self):
        for p in self.perspectives:
            p.ask_questions(self.file_path)
        outline = self.synthesize_outline()
        return outline

    def synthesize_outline(self):
        # Merge from all perspectives:
        outline = {
            "Introduction": f"This file at {self.file_path} ...",
            "Classes": [],
            "Functions": []
        }
        for p in self.perspectives:
            for q, ans in p.gathered_info:
                if q == "list_classes":
                    # ans is a list of dict records from primary_agent
                    # Suppose each record has {'name': 'ClassName', ...}
                    outline["Classes"].extend([r['name'] for r in ans if 'name' in r])
                elif q == "list_functions":
                    outline["Functions"].extend([r['name'] for r in ans if 'name' in r])

        return outline
