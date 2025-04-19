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
        if not query:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Query parameter is required'})
            }

        # Generate job ID and store initial record
        job_id = str(uuid.uuid4())
        logger.info(f"Generated job ID: {job_id}")

        table.put_item(
            Item={
                'jobId': job_id,
                'query': query,
                'status': 'PROCESSING',
                'timestamp': int(time.time())
            }
        )
        logger.info(f"Created DynamoDB record for {job_id}")

        # Invoke processing Lambda asynchronously
        lambda_client = boto3.client('lambda')
        lambda_client.invoke(
            FunctionName='codebase-chatbot',  # Our second Lambda name
            InvocationType='Event',  # Makes it asynchronous
            Payload=json.dumps({
                'jobId': job_id,
                'query': query
            })
        )
        logger.info(f"Triggered processing Lambda for {job_id}")

        return {
            'statusCode': 200,
            'body': json.dumps({
                'jobId': job_id,
                'message': 'Thinking...'
            })
        }

    except Exception as e:
        logger.error(f"Error in handler: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }