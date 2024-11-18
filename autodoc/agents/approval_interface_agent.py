class ApprovalInterfaceAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()

    def get_approval(self, hierarchy):
        # In a real application, this would be a web interface.
        # For simplicity, we'll ask for approval in the console.
        print("Please review the generated hierarchy.")
        print(hierarchy)
        approval = input("Do you approve the structure? (yes/no): ")
        if approval.lower() == 'yes':
            return hierarchy
        else:
            # Handle modifications (not implemented here)
            print("Please specify the changes you'd like to make.")
            # For this example, we'll assume the user approves after modifications
            return hierarchy
