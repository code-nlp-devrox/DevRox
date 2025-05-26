import json
import logging
import boto3
from codegraph.chatbot.src.bot.reflection_bot import get_bot
from codegraph.chatbot.dynamo_chat_history import ChatHistoryManager

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')
chat_history = ChatHistoryManager()


def lambda_handler(event, context):
    """Processing Lambda that runs the bot analysis with conversation context"""
    logger.info(f"Processing event: {json.dumps(event)}")

    job_id = event['jobId']
    query = event['query']
    conversation_id = event.get('conversationId')
    user_id = event.get('userId', 'anonymous')

    try:
        # Retrieve conversation history if conversation_id is provided
        history = []
        if conversation_id:
            logger.info(f"Retrieving conversation history for {conversation_id}")
            raw_history = chat_history.get_conversation_history(conversation_id, limit=10)
            history = chat_history.format_messages_for_bot(raw_history)
            logger.info(f"Retrieved {len(history)} messages from history")
        
        # Execute the query using get_bot with history context
        bot = get_bot()
        logger.info(f"Executing bot.analyze for job {job_id} with {len(history)} history messages")
        
        # Pass conversation history to the bot
        bot_response = bot.analyze_with_history(query, history) if history else bot.analyze(query)
        logger.info(f"Bot analysis complete for {job_id}")
        
        # Store assistant response in chat history
        if conversation_id:
            chat_history.add_message(
                conversation_id=conversation_id,
                role='assistant',
                content=bot_response,
                job_id=job_id
            )
            logger.info(f"Stored assistant response in conversation history")

        # Update DynamoDB with response
        table.update_item(
            Key={'jobId': job_id},
            UpdateExpression="SET #s = :status, #r = :resp, #c = :conv",
            ExpressionAttributeNames={
                '#s': 'status',
                '#r': 'bot_response',
                '#c': 'conversationId'
            },
            ExpressionAttributeValues={
                ':status': 'COMPLETED',
                ':resp': bot_response,
                ':conv': conversation_id
            }
        )
        logger.info(f"Updated DynamoDB for job {job_id}")

        return {
            'statusCode': 200,
            'body': json.dumps({
                'status': 'success',
                'jobId': job_id,
                'conversationId': conversation_id
            })
        }

    except Exception as e:
        logger.error(f"Error processing job {job_id}: {str(e)}", exc_info=True)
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