import json
import os
import logging
import uuid
import boto3
from codegraph.chatbot.src.bot.reflection_bot import get_bot

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Initialize DynamoDB resource and table
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')  # Ensure this matches your DynamoDB table name

# Create a Lambda client for asynchronous invocation
lambda_client = boto3.client('lambda', region_name='us-east-1')

def lambda_handler(event, context):
    """
    AWS Lambda handler that returns a job ID immediately and triggers
    asynchronous processing of the query via another Lambda function.
    """
    logger.info("Received event: %s", json.dumps(event))

    # Parse input data (handle both string and dict events)
    if isinstance(event, str):
        try:
            input_data = json.loads(event)
        except Exception as e:
            logger.error("Failed to parse event string: %s", event)
            input_data = {}
    elif isinstance(event, dict):
        if 'body' in event:
            try:
                input_data = json.loads(event.get('body', '{}'))
            except Exception as e:
                logger.error("Failed to parse event body: %s", event.get('body'))
                input_data = {}
        else:
            input_data = event
    else:
        input_data = {}

    # Extract the 'query' parameter
    query = input_data.get('query')
    if not query:
        return {
            'statusCode': 400,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({'error': 'Query parameter is required'})
        }

    try:
        # Generate a unique job ID and store the initial status
        job_id = str(uuid.uuid4())
        table.put_item(
            Item={
                'jobId': job_id,
                'query': query,
                'status': 'PROCESSING'
                # Additional fields such as timestamps can be added here.
            }
        )

        # Return the job ID immediately to the caller
        immediate_response = {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'jobId': job_id,
                'message': 'Your request is being processed.'
            })
        }

        # Asynchronously trigger further processing by invoking another Lambda function.
        # Replace 'YourProcessingLambda' with the actual Lambda function name that handles the query.
        lambda_client.invoke(
            FunctionName='YourProcessingLambda',
            InvocationType='Event',  # This makes the invocation asynchronous.
            Payload=json.dumps({'jobId': job_id, 'query': query})
        )

        return immediate_response

    except Exception as e:
        logger.error("Error processing query: %s", str(e))
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({'error': str(e)})
        }
