from langgraph import LangGraph

class LangGraphManager:
    def __init__(self):
        self.langgraph = LangGraph()
        # Initialize shared context or other configurations if needed

    def get_langgraph(self):
        return self.langgraph
