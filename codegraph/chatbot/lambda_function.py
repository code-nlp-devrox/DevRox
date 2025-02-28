import json
import logging
import boto3
from codegraph.chatbot.src.bot.reflection_bot import get_bot

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')


def lambda_handler(event, context):
    """Processing Lambda that runs the bot analysis"""
    logger.info(f"Processing event: {json.dumps(event)}")

    job_id = event['jobId']
    query = event['query']

    try:
        # Execute the query using get_bot
        bot = get_bot()
        logger.info(f"Executing bot.analyze for job {job_id}")
        bot_response = bot.analyze(query)
        logger.info(f"Bot analysis complete for {job_id}")

        # Update DynamoDB with response
        table.update_item(
            Key={'jobId': job_id},
            UpdateExpression="SET #s = :status, #r = :resp",
            ExpressionAttributeNames={
                '#s': 'status',
                '#r': 'bot_response'
            },
            ExpressionAttributeValues={
                ':status': 'COMPLETED',
                ':resp': bot_response
            }
        )
        logger.info(f"Updated DynamoDB for job {job_id}")

        return {
            'statusCode': 200,
            'body': json.dumps({
                'status': 'success',
                'jobId': job_id
            })
        }

    except Exception as e:
        logger.error(f"Error processing job {job_id}: {str(e)}")
        table.update_item(
            Key={'jobId': job_id},
            UpdateExpression="SET #s = :status, #e = :err",
            ExpressionAttributeNames={
                '#s': 'status',
                '#e': 'error_message'
            },
            ExpressionAttributeValues={
                ':status': 'FAILED',
                ':err': str(e)
            }
        )
        raise