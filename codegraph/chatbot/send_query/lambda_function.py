import json
import logging
import uuid
import boto3
import time

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')

def lambda_handler(event, context):
    """Creates job and triggers processing Lambda"""
    logger.info(f"Received event: {json.dumps(event)}")
    
    try:
        query = event.get('query')
        conversation_id = event.get('conversationId')
        previous_job_id = event.get('previousJobId')
        
        if not query:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Query parameter is required'})
            }

        # Generate job ID and store initial record
        job_id = str(uuid.uuid4())
        logger.info(f"Generated job ID: {job_id}")

        # Create item for DynamoDB
        item = {
            'jobId': job_id,
            'query': query,
            'status': 'PROCESSING',
            'timestamp': int(time.time())
        }
        
        # If part of a conversation, store the conversation ID
        if conversation_id:
            item['conversationId'] = conversation_id
            logger.info(f"Request is part of conversation: {conversation_id}")
        else:
            # Generate a new conversation ID if one wasn't provided
            item['conversationId'] = str(uuid.uuid4())
            logger.info(f"Generated new conversation ID: {item['conversationId']}")
            
        # If this is a follow-up question, store reference to previous job
        if previous_job_id:
            item['previousJobId'] = previous_job_id
            logger.info(f"This is a follow-up to job: {previous_job_id}")

        # Save to DynamoDB
        table.put_item(Item=item)
        logger.info(f"Created DynamoDB record for {job_id}")

        # Retrieve conversation history if this is a follow-up question
        conversation_history = []
        if previous_job_id:
            # Get conversation history by traversing previous job IDs
            history = get_conversation_history(previous_job_id)
            if history:
                conversation_history = history
                logger.info(f"Retrieved conversation history with {len(conversation_history)} messages")

        # Invoke processing Lambda asynchronously
        lambda_client = boto3.client('lambda')
        lambda_client.invoke(
            FunctionName='codebase-chatbot',  # Our second Lambda name
            InvocationType='Event',  # Makes it asynchronous
            Payload=json.dumps({
                'jobId': job_id,
                'query': query,
                'conversationId': item['conversationId'],
                'previousJobId': previous_job_id,
                'conversationHistory': conversation_history
            })
        )
        logger.info(f"Triggered processing Lambda for {job_id}")

        return {
            'statusCode': 200,
            'body': json.dumps({
                'jobId': job_id,
                'conversationId': item['conversationId'],
                'message': 'Thinking...'
            })
        }

    except Exception as e:
        logger.error(f"Error in handler: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }

def get_conversation_history(job_id, max_history=5):
    """
    Retrieve conversation history by traversing previous job IDs.
    Returns a list of message pairs (query + response).
    """
    history = []
    current_job_id = job_id
    
    # Traverse up to max_history previous messages
    for _ in range(max_history):
        if not current_job_id:
            break
            
        try:
            # Get the job details
            response = table.get_item(Key={'jobId': current_job_id})
            if 'Item' not in response:
                break
                
            item = response['Item']
            
            # Only include completed messages in history
            if item.get('status') == 'COMPLETED' and 'bot_response' in item:
                history.insert(0, {
                    'query': item.get('query', ''),
                    'response': item.get('bot_response', ''),
                    'jobId': current_job_id
                })
                
            # Move to previous job in the conversation
            current_job_id = item.get('previousJobId')
            
        except Exception as e:
            logger.error(f"Error retrieving history for job {current_job_id}: {e}")
            break
    
    return history