from aws_cdk import App
from .chatbot_stack import ChatbotStack

app = App()
ChatbotStack(app, "CodebaseChatbotStack")
app.synth()