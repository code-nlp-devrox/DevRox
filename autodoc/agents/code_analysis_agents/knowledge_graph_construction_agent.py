import networkx as nx

class KnowledgeGraphConstructionAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()
        self.graph = nx.DiGraph()

    def build_knowledge_graph(self, ast):
        for node_name, node_data in ast.items():
            self.graph.add_node(node_name, **node_data)
            # For this example, we're not adding edges
        # Store Knowledge Graph in context
        self.langgraph.context['knowledge_graph'] = self.graph
        # Optionally, save the graph to a file or database
