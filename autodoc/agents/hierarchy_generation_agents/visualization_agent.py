from pyvis.network import Network

class VisualizationAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()

    def visualize_structure(self, hierarchy):
        net = Network(height='750px', width='100%', directed=True)
        for topic, nodes in hierarchy.items():
            net.add_node(topic, label=topic, color='red')
            for node in nodes:
                net.add_node(node, label=node)
                net.add_edge(topic, node)
        net.show('hierarchy.html')
        print("Hierarchy visualization generated: hierarchy.html")
