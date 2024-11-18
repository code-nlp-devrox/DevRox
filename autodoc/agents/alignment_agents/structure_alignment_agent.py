from utils.nlp_utils import compute_similarity

class StructureAlignmentAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()

    def align_structure(self, user_topics):
        knowledge_graph = self.langgraph.context.get('knowledge_graph')
        aligned_structure = {}
        for topic, subtopics in user_topics.items():
            aligned_structure[topic] = []
            for node in knowledge_graph.nodes(data=True):
                node_name = node[0]
                similarity = compute_similarity(topic, node_name)
                if similarity > 0.8:
                    aligned_structure[topic].append(node_name)
        # Store aligned structure in context
        self.langgraph.context['aligned_structure'] = aligned_structure
        return aligned_structure
