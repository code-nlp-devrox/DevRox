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
    conversation_id = event.get('conversationId')
    previous_job_id = event.get('previousJobId')
    conversation_history = event.get('conversationHistory', [])

    try:
        # Process conversation history if available
        history_context = ""
        summary = None
        
        if conversation_history:
            logger.info(f"Processing conversation with {len(conversation_history)} previous messages")
            
            # If more than 2 previous messages, create a summary
            if len(conversation_history) > 2:
                summary = summarize_conversation(conversation_history)
                logger.info("Created conversation summary")
                history_context = f"Conversation Summary:\n{summary}\n\nCurrent Query: {query}"
            else:
                # Just include the previous messages directly
                history_text = "\n\n".join([
                    f"User: {msg['query']}\nAssistant: {msg['response']}" 
                    for msg in conversation_history
                ])
                history_context = f"Previous Conversation:\n{history_text}\n\nCurrent Query: {query}"
        
        # Execute the query using get_bot
        bot = get_bot()
        logger.info(f"Executing bot.analyze for job {job_id}")
        
        # Pass either the original query or the history-enriched query
        effective_query = history_context if history_context else query
        bot_response = bot.analyze(effective_query)
        logger.info(f"Bot analysis complete for {job_id}")

        # Update DynamoDB with response
        update_expression = "SET #s = :status, #r = :resp"
        expression_attr_names = {
            '#s': 'status',
            '#r': 'bot_response'
        }
        expression_attr_values = {
            ':status': 'COMPLETED',
            ':resp': bot_response
        }
        
        # Add conversation summary if it was generated
        if summary:
            update_expression += ", #sum = :summary"
            expression_attr_names['#sum'] = 'conversation_summary'
            expression_attr_values[':summary'] = summary
        
        # Update the record
        table.update_item(
            Key={'jobId': job_id},
            UpdateExpression=update_expression,
            ExpressionAttributeNames=expression_attr_names,
            ExpressionAttributeValues=expression_attr_values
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

def summarize_conversation(conversation_history):
    """
    Create a summary of the conversation history.
    This helps reduce context size while maintaining important information.
    """
    try:
        # Import here to avoid circular dependencies
        from codegraph.codegraph.config import get_openai_llm
        
        # Use the smaller model for summarization
        summarizer = get_openai_llm(model_name="gpt-4.1-mini", temperature=0, max_tokens=2000)
        
        # Format conversation for summarization
        formatted_history = "\n\n".join([
            f"User: {msg['query']}\nAssistant: {msg['response']}" 
            for msg in conversation_history
        ])
        
        prompt = f"""
        Summarize the following conversation about a codebase. 
        Focus on the key questions asked and key information provided in the responses.
        Be concise but include important technical details and code-specific information.
        
        {formatted_history}
        
        Summary:
        """
        
        response = summarizer.invoke(prompt)
        summary = response.content.strip()
        
        return summary
    except Exception as e:
        logger.error(f"Error summarizing conversation: {e}")
        # Fallback to a basic approach if summarization fails
        return "Previous conversation covered " + ", ".join([
            f"'{msg['query']}'" for msg in conversation_history
        ])