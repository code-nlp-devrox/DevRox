import json
import logging
import boto3
from codegraph.chatbot.src.bot.reflection_bot import get_bot
from codegraph.chatbot.dynamo_chat_history import ChatHistoryManager
from codegraph.prd_workflow.prd_generator_workflow import generate_prd
from codegraph.codegraph.config import get_provider_llm

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')
chat_history = ChatHistoryManager()


def classify_query(query: str, llm) -> dict:
    """
    Classify the query into one of three categories:
    1. 'prd' - Request for PRD/task documentation generation
    2. 'codebase' - Query about the codebase (use reflection bot)
    3. 'general' - General query unrelated to codebase or PRD
    """
    classification_prompt = f"""You are a query classifier for a codebase analysis and PRD generation system.

Classify the following query into exactly ONE of these categories:

1. 'prd' - If the user is asking to generate a PRD, product requirements document, task documentation, 
   implementation tasks, or wants to document a feature/project. Look for keywords like:
   - "generate PRD", "create PRD", "make PRD"
   - "task documentation", "document tasks"
   - "implementation plan", "feature documentation"
   - "create requirements", "generate requirements"
   - "break down into tasks"
   - Describing a feature/project and asking for documentation

2. 'codebase' - If the user is asking about existing code, functions, files, architecture, 
   or how something works in the current codebase. This includes:
   - Questions about specific files, functions, or classes
   - How something is implemented
   - Code structure or architecture questions
   - Searching for code patterns
   - Understanding existing functionality

3. 'general' - Any other query not related to the codebase or PRD generation, including:
   - General programming questions
   - Non-code related topics
   - Casual conversation
   - Questions about the bot itself

Query: {query}

Respond with ONLY one word: 'prd', 'codebase', or 'general'.
"""
    
    try:
        response = llm.invoke(classification_prompt)
        classification = response.content.strip().lower()
        
        # Validate the classification
        if classification not in ['prd', 'codebase', 'general']:
            # Default to codebase if uncertain
            logger.warning(f"Invalid classification '{classification}', defaulting to 'codebase'")
            classification = 'codebase'
            
        return {'type': classification}
    except Exception as e:
        logger.error(f"Error classifying query: {e}")
        # Default to codebase on error
        return {'type': 'codebase'}


def extract_prd_info(query: str, llm) -> dict:
    """
    Extract project name and description from a PRD generation request.
    """
    extraction_prompt = f"""Extract the project/feature name and description from this PRD generation request.

Query: {query}

Respond in JSON format:
{{
    "project_name": "Brief name for the project/feature",
    "project_description": "Detailed description of what needs to be built"
}}

If the user hasn't provided clear details, use reasonable defaults based on the query.
"""
    
    try:
        response = llm.invoke(extraction_prompt)
        # Try to parse JSON from the response
        import re
        json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        else:
            # Fallback if JSON parsing fails
            return {
                "project_name": "Feature Documentation",
                "project_description": query
            }
    except Exception as e:
        logger.error(f"Error extracting PRD info: {e}")
        return {
            "project_name": "Feature Documentation", 
            "project_description": query
        }


def lambda_handler(event, context):
    """Processing Lambda that runs the appropriate analysis based on query type"""
    logger.info(f"Processing event: {json.dumps(event)}")

    job_id = event['jobId']
    query = event['query']
    conversation_id = event.get('conversationId')
    user_id = event.get('userId', 'anonymous')

    try:
        # Initialize LLM for classification
        small_llm = get_provider_llm(use_large_model=False)
        
        # Classify the query
        logger.info(f"Classifying query for job {job_id}")
        query_classification = classify_query(query, small_llm)
        query_type = query_classification['type']
        logger.info(f"Query classified as: {query_type}")
        
        # Retrieve conversation history if conversation_id is provided
        history = []
        if conversation_id:
            logger.info(f"Retrieving conversation history for {conversation_id}")
            raw_history = chat_history.get_conversation_history(conversation_id, limit=10)
            history = chat_history.format_messages_for_bot(raw_history)
            logger.info(f"Retrieved {len(history)} messages from history")
        
        # Route to appropriate handler based on query type
        if query_type == 'general':
            # Handle general queries with small LLM
            logger.info("Handling general query with small LLM")
            general_prompt = f"""You are a helpful assistant. This bot's primary purpose is to generate PRD/task documentation for software projects and answer questions about codebases.

User query: {query}

Please provide a helpful response and remind them that this bot specializes in:
1. Generating Product Requirements Documents (PRDs) and task documentation for features
2. Answering questions about existing code in the codebase

For PRD generation, they can describe a feature they want to build and ask for a PRD.
For codebase questions, they can ask about specific files, functions, or how something works."""
            
            response = small_llm.invoke(general_prompt)
            bot_response = response.content
            
        elif query_type == 'prd':
            # Handle PRD generation requests
            logger.info("Handling PRD generation request")
            
            # Extract project information
            prd_info = extract_prd_info(query, small_llm)
            project_name = prd_info['project_name']
            project_description = prd_info['project_description']
            
            logger.info(f"Generating PRD for project: {project_name}")
            
            # Generate the PRD
            try:
                result = generate_prd(
                    project_name=project_name,
                    project_description=project_description,
                    provider=None  # Use default provider from environment
                )
                
                # Format the response
                bot_response = f"""# PRD Generated Successfully! 📋

**Project Name:** {project_name}

I've generated a comprehensive Product Requirements Document (PRD) for your project. The PRD includes:

✅ **Executive Summary** - Brief overview of the project
✅ **Requirements Overview** - Key functional and non-functional requirements  
✅ **User Stories** - With acceptance criteria
✅ **Technical Requirements** - Constraints and integration needs
✅ **Implementation Tasks** - Detailed breakdown with:
   - Clear objectives and context
   - Comprehensive requirements
   - Dependencies and integration points
   - Detailed acceptance criteria
   - Testing considerations
   - Definition of done

📄 **Generated PRD:**

---

{result['prd']}"""
                
            except Exception as prd_error:
                logger.error(f"Error generating PRD: {prd_error}")
                bot_response = f"""I encountered an error while generating the PRD: {str(prd_error)}

Please try again with a clearer project description, or check that all required services are available."""
                
        else:  # query_type == 'codebase'
            # Handle codebase queries with reflection bot
            logger.info("Handling codebase query with reflection bot")
            bot = get_bot()
            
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
            UpdateExpression="SET #s = :status, #r = :resp, #c = :conv, #t = :qtype",
            ExpressionAttributeNames={
                '#s': 'status',
                '#r': 'bot_response',
                '#c': 'conversationId',
                '#t': 'query_type'
            },
            ExpressionAttributeValues={
                ':status': 'COMPLETED',
                ':resp': bot_response,
                ':conv': conversation_id,
                ':qtype': query_type  # Store query type for analytics
            }
        )
        logger.info(f"Updated DynamoDB for job {job_id} with query type {query_type}")

        return {
            'statusCode': 200,
            'body': json.dumps({
                'status': 'success',
                'jobId': job_id,
                'conversationId': conversation_id,
                'queryType': query_type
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