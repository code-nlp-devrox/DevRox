import json
import os
from codegraph.chatbot.src.bot.reflection_bot import get_bot


def lambda_handler(event, context):
    """AWS Lambda handler for chatbot API"""
    try:
        # Parse request body
        body = json.loads(event.get('body', '{}'))
        query = body.get('query')

        if not query:
            return {
                'statusCode': 400,
                'headers': {
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*'
                },
                'body': json.dumps({
                    'error': 'Query parameter is required'
                })
            }

        # Get bot response
        bot = get_bot()
        response = bot.analyze(query)

        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'response': response
            })
        }

    except Exception as e:
        print(f"Error: {str(e)}")
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'error': str(e)
            })
        }