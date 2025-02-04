import json
import os
import logging
import uuid
import boto3
from codegraph.chatbot.src.bot.reflection_bot import get_bot

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Initialize DynamoDB resource and table (assumes environment variable or hard-code)
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')  # Ensure this matches your DynamoDB table name


def lambda_handler(event, context):
    """AWS Lambda handler for chatbot API invoked via Step Functions"""
    logger.info("Received event: %s", json.dumps(event))

    # Determine input: handle string vs. dict (proxy integration vs. direct invocation)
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

    # Extract the query parameter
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
        # Process the query
        bot = get_bot()
        response = bot.analyze(query)

        # Generate a unique job ID (could be based on UUID or the Step Functions execution ARN)
        job_id = str(uuid.uuid4())

        # Store the final response in DynamoDB
        table.put_item(
            Item={
                'jobId': job_id,
                'response': response,
                'query': query,
                'status': 'COMPLETED'
                # You can add additional attributes such as timestamps here.
            }
        )

        # Return the job ID so that the front end can retrieve the result later.
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({'jobId': job_id, 'message': 'Your request is being processed.'})
        }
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
