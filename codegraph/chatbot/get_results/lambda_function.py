import json
import boto3

# Initialize DynamoDB resource (ensure the region matches)
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')


def lambda_handler(event, context):
    """
    Retrieve the stored chatbot response from DynamoDB using the jobId provided
    as a query string parameter.
    """
    # Extract jobId from query string parameters
    params = event.get('queryStringParameters', {})
    job_id = params.get('jobId') if params else None
    include_history = params.get('includeHistory', 'true').lower() == 'true'

    if not job_id:
        return {
            'statusCode': 400,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({'error': 'Missing jobId query parameter'})
        }

    try:
        # Get the job item
        result = table.get_item(Key={'jobId': job_id})
        item = result.get('Item')
        if not item:
            return {
                'statusCode': 404,
                'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
                'body': json.dumps({'error': 'Result not found'})
            }
            
        # Include conversation history if requested
        response_item = item.copy()
        
        if include_history and 'conversationId' in item:
            # Query other items in the same conversation
            conversation_id = item['conversationId']
            response_item['conversationHistory'] = get_conversation_history(conversation_id, job_id)

        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps(response_item)
        }
    except Exception as e:
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({'error': str(e)})
        }

def get_conversation_history(conversation_id, current_job_id=None):
    """
    Get all messages in a conversation, ordered by timestamp.
    Excludes the current job if specified.
    """
    try:
        # Query items by conversation ID using a GSI (Global Secondary Index)
        # Note: You'll need to create this GSI on the DynamoDB table with conversationId as the partition key
        response = table.query(
            IndexName='ConversationIdIndex',
            KeyConditionExpression='conversationId = :cid',
            ExpressionAttributeValues={
                ':cid': conversation_id
            }
        )
        
        # Process items
        history_items = response.get('Items', [])
        
        # Filter out current job and incomplete items
        history = []
        for item in history_items:
            # Skip the current job
            if current_job_id and item.get('jobId') == current_job_id:
                continue
                
            # Skip incomplete jobs
            if item.get('status') != 'COMPLETED' or 'bot_response' not in item:
                continue
                
            # Add to history
            history.append({
                'jobId': item.get('jobId'),
                'query': item.get('query', ''),
                'response': item.get('bot_response', ''),
                'timestamp': item.get('timestamp', 0)
            })
        
        # Sort by timestamp
        history.sort(key=lambda x: x.get('timestamp', 0))
        
        return history
        
    except Exception as e:
        # Log error but don't fail the entire request
        print(f"Error retrieving conversation history: {e}")
        return []
