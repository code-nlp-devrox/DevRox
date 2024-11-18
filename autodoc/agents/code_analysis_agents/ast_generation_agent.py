class ASTGenerationAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()

    def generate_ast(self):
        code_elements = self.langgraph.context.get('code_elements', [])
        # Construct AST from code elements
        ast = {}
        for element in code_elements:
            ast[element['name']] = element
        # Store AST in context
        self.langgraph.context['ast'] = ast
        return ast
