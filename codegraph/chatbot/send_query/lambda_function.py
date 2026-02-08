import json
import logging
import uuid
import boto3
import time
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dynamo_chat_history import ChatHistoryManager

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')
chat_history = ChatHistoryManager()

def lambda_handler(event, context):
    """Creates job and triggers processing Lambda with conversation context"""
    logger.info(f"Received event: {json.dumps(event)}")
    
    try:
        # Extract parameters
        body = json.loads(event.get('body', '{}')) if isinstance(event.get('body'), str) else event
        query = body.get('query')
        conversation_id = body.get('conversationId')
        user_id = body.get('userId', 'anonymous')  # Default user if not provided
        
        if not query:
            return {
                'statusCode': 400,
                'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
                'body': json.dumps({'error': 'Query parameter is required'})
            }

        # Create new conversation if not provided
        if not conversation_id:
            conversation_id = chat_history.create_conversation(user_id)
            logger.info(f"Created new conversation: {conversation_id}")
        
        # Generate job ID
        job_id = str(uuid.uuid4())
        logger.info(f"Generated job ID: {job_id}")

        # Store user message in chat history
        chat_history.add_message(
            conversation_id=conversation_id,
            role='user',
            content=query,
            job_id=job_id
        )

        # Store initial job record
        table.put_item(
            Item={
                'jobId': job_id,
                'query': query,
                'conversationId': conversation_id,
                'userId': user_id,
                'status': 'PROCESSING',
                'timestamp': int(time.time())
            }
        )
        logger.info(f"Created DynamoDB record for {job_id}")

        # Invoke processing Lambda asynchronously with conversation context
        lambda_client = boto3.client('lambda')
        lambda_client.invoke(
            FunctionName='codebase-chatbot',  # Our second Lambda name
            InvocationType='Event',  # Makes it asynchronous
            Payload=json.dumps({
                'jobId': job_id,
                'query': query,
                'conversationId': conversation_id,
                'userId': user_id
            })
        )
        logger.info(f"Triggered processing Lambda for {job_id}")

        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({
                'jobId': job_id,
                'conversationId': conversation_id,
                'message': 'Thinking...'
            })
        }

    except Exception as e:
        logger.error(f"Error in handler: {str(e)}")
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({'error': str(e)})
        }