class StructureGenerationAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()

    def generate_structure(self, aligned_structure):
        hierarchy = {}
        for topic, nodes in aligned_structure.items():
            hierarchy[topic] = nodes
        # Store hierarchy in context
        self.langgraph.context['hierarchy'] = hierarchy
        return hierarchy
