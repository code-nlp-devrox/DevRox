import os
from agents.user_interaction_agents.initial_prompt_processing_agent import InitialPromptProcessingAgent
from agents.code_analysis_agents.code_parsing_agent import CodeParsingAgent
from agents.code_analysis_agents.ast_generation_agent import ASTGenerationAgent
from agents.code_analysis_agents.knowledge_graph_construction_agent import KnowledgeGraphConstructionAgent
from agents.alignment_agents.structure_alignment_agent import StructureAlignmentAgent
from agents.hierarchy_generation_agents.structure_generation_agent import StructureGenerationAgent
from agents.hierarchy_generation_agents.visualization_agent import VisualizationAgent
from agents.approval_interface_agent import ApprovalInterfaceAgent
from interfaces.user_interface import UserInterface
from core.langgraph_setup import LangGraphManager

def main():
    # Initialize LangGraph Manager
    langgraph_manager = LangGraphManager()

    # Step 1: User provides initial prompt
    user_interface = UserInterface()
    initial_prompt = user_interface.get_initial_prompt()

    # Step 2: Process initial prompt
    initial_prompt_agent = InitialPromptProcessingAgent(langgraph_manager)
    user_topics = initial_prompt_agent.process_prompt(initial_prompt)

    # Step 3: Parse the codebase
    code_parsing_agent = CodeParsingAgent(langgraph_manager)
    code_parsing_agent.parse_codebase('data/codebase/')

    # Step 4: Generate AST
    ast_generation_agent = ASTGenerationAgent(langgraph_manager)
    ast = ast_generation_agent.generate_ast()

    # Step 5: Construct Knowledge Graph
    kg_construction_agent = KnowledgeGraphConstructionAgent(langgraph_manager)
    kg_construction_agent.build_knowledge_graph(ast)

    # Step 6: Align user input with Knowledge Graph
    structure_alignment_agent = StructureAlignmentAgent(langgraph_manager)
    aligned_structure = structure_alignment_agent.align_structure(user_topics)

    # Step 7: Generate hierarchical structure
    structure_generation_agent = StructureGenerationAgent(langgraph_manager)
    hierarchy = structure_generation_agent.generate_structure(aligned_structure)

    # Step 8: Visualize structure
    visualization_agent = VisualizationAgent(langgraph_manager)
    visualization_agent.visualize_structure(hierarchy)

    # Step 9: User approves or modifies the structure
    approval_agent = ApprovalInterfaceAgent(langgraph_manager)
    final_structure = approval_agent.get_approval(hierarchy)

    # Proceed to documentation generation (not covered here)
    print("Final structure approved.")

if __name__ == "__main__":
    main()
