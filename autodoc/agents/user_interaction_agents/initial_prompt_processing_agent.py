import os
import openai
from utils.nlp_utils import extract_topics

class InitialPromptProcessingAgent:
    def __init__(self, langgraph_manager):
        self.langgraph = langgraph_manager.get_langgraph()
        openai.api_key = os.getenv('OPENAI_API_KEY')

    def process_prompt(self, prompt):
        # Use OpenAI API to process the prompt
        response = openai.Completion.create(
            engine="text-davinci-003",
            prompt=f"Extract main topics and subtopics from the following summary:\n{prompt}",
            max_tokens=500,
            n=1,
            stop=None,
            temperature=0.5,
        )
        extracted_data = response.choices[0].text.strip()
        topics = extract_topics(extracted_data)
        return topics
