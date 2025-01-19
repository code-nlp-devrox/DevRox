import json
import logging
from typing import Dict, Any
from .bot.reflection_bot import get_bot

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """AWS Lambda handler"""
    try:
        # Parse request
        body = json.loads(event.get('body', '{}'))
        message = body.get('message')
        conversation = body.get('conversation', [])

        if not message:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Message is required'})
            }

        # Get bot response
        bot = get_bot()
        response = bot.analyze(message, conversation)

        return {
            'statusCode': 200,
            'body': json.dumps({
                'response': response,
                'conversation': conversation + [
                    {'role': 'user', 'content': message},
                    {'role': 'assistant', 'content': response}
                ]
            }),
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            }
        }

    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }