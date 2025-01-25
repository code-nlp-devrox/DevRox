from aws_cdk import (
    Stack,
    Duration,
    aws_lambda as _lambda,
    aws_apigateway as apigw,
    aws_logs as logs,
    SecretValue,
)
from constructs import Construct
from os import getenv
from dotenv import load_dotenv

load_dotenv()

class ChatbotStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Lambda function
        self.lambda_function = _lambda.Function(
            self, 'ChatbotFunction',
            runtime=_lambda.Runtime.PYTHON_3_9,
            handler='src.lambda_function.lambda_handler',
            code=_lambda.Code.from_asset('.'),
            timeout=Duration.seconds(30),
            memory_size=1024,
            environment={
                'NEO4J_URI': getenv('NEO4J_URI', 'bolt://localhost:7687'),
                'NEO4J_USER': getenv('NEO4J_USER', 'neo4j'),
                'NEO4J_PASSWORD': getenv('NEO4J_PASSWORD', ''),
                'ANTHROPIC_API_KEY': getenv('ANTHROPIC_API_KEY', ''),
            }
        )

        # API Gateway
        api = apigw.RestApi(
            self, 'ChatbotAPI',
            rest_api_name='Codebase Chatbot API',
            description='API for codebase analysis chatbot'
        )

        chat = api.root.add_resource('chat')
        chat.add_method(
            'POST',
            apigw.LambdaIntegration(self.lambda_function)
        )