class PerspectiveAgent:
    def __init__(self, name, expert):
        self.name = name
        self.expert = expert
        self.gathered_info = []

    def initial_questions(self):
        raise NotImplementedError()

    def follow_up_questions(self, previous_answers):
        return []

    def ask_questions(self, file_path):
        q_list = self.initial_questions()
        while q_list:
            q = q_list.pop(0)
            answers = self.handle_question(q, file_path)
            self.gathered_info.append((q, answers))
            fups = self.follow_up_questions(answers)
            q_list.extend(fups)

    def handle_question(self, question, file_path):
        # The question is a keyword we map to expert methods
        if question == "list_classes":
            return self.expert.query_classes(file_path)
        elif question == "list_functions":
            return self.expert.query_functions(file_path)
        # Add more logic as needed for docstrings, calls, etc.
        return []
