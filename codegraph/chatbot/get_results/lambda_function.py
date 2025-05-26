import json
import boto3
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dynamo_chat_history import ChatHistoryManager

# Initialize DynamoDB resource (ensure the region matches)
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')
chat_history = ChatHistoryManager()


def lambda_handler(event, context):
    """
    Retrieve the stored chatbot response from DynamoDB using the jobId provided
    as a query string parameter. Optionally include conversation history.
    """
    # Extract parameters from query string
    params = event.get('queryStringParameters', {})
    job_id = params.get('jobId') if params else None
    include_history = params.get('includeHistory', '').lower() == 'true' if params else False

    if not job_id:
        return {
            'statusCode': 400,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({'error': 'Missing jobId query parameter'})
        }

    try:
        result = table.get_item(Key={'jobId': job_id})
        item = result.get('Item')
        if not item:
            return {
                'statusCode': 404,
                'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
                'body': json.dumps({'error': 'Result not found'})
            }

        # Optionally include conversation history
        if include_history and item.get('conversationId'):
            try:
                history = chat_history.get_conversation_history(item['conversationId'])
                item['conversationHistory'] = history
            except Exception as e:
                # Log error but don't fail the entire request
                print(f"Error retrieving conversation history: {e}")
                item['historyError'] = str(e)

        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps(item)
        }
    except Exception as e:
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({'error': str(e)})
        }
