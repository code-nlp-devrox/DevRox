class ErrorHandlingAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()

    def handle_error(self, error):
        print(f"An error occurred: {error}")
        # Implement logging or other error handling mechanisms
