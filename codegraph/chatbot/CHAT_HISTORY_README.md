# Chat History Feature for Lambda-Deployed Chatbot

This document describes the chat history functionality added to the CodeGraph chatbot, enabling conversational context and memory across multiple queries.

## Overview

The chat history feature allows the chatbot to:
- Remember previous conversations within a session
- Provide contextual responses based on conversation history
- Store and retrieve conversation history from DynamoDB
- Support multiple users with separate conversation threads

## Architecture

### Components

1. **DynamoDB Table: ChatbotConversations**
   - Stores all conversation messages
   - Primary Key: `conversationId` (Partition) + `messageId` (Sort)
   - Global Secondary Index: `UserIdIndex` for user-based queries

2. **ChatHistoryManager** (`dynamo_chat_history.py`)
   - Manages conversation creation and message storage
   - Retrieves conversation history
   - Formats messages for the bot

3. **Lambda Functions**
   - `send_query`: Creates/continues conversations
   - Main processing Lambda: Uses history for context
   - `get_results`: Optionally returns conversation history

4. **ReflectionBot Enhancement**
   - New method `analyze_with_history()` for contextual responses
   - Incorporates previous messages into search and response generation

## Setup Instructions

### 1. Create DynamoDB Table

Run the setup script:
```bash
cd codegraph/chatbot
python setup_chat_history_table.py create --region us-east-1
```

### 2. Update Lambda Function Permissions

Ensure your Lambda functions have the following DynamoDB permissions:
```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "dynamodb:PutItem",
                "dynamodb:GetItem",
                "dynamodb:UpdateItem",
                "dynamodb:Query",
                "dynamodb:Scan"
            ],
            "Resource": [
                "arn:aws:dynamodb:us-east-1:*:table/ChatbotConversations",
                "arn:aws:dynamodb:us-east-1:*:table/ChatbotConversations/index/*"
            ]
        }
    ]
}
```

### 3. Deploy Updated Lambda Functions

Deploy the updated Lambda functions with the new code that includes chat history support.

## API Usage

### Starting a New Conversation

```json
POST /send-query
{
    "query": "What does the reflection_bot.py file do?",
    "userId": "user123"
}

Response:
{
    "jobId": "uuid",
    "conversationId": "uuid",
    "message": "Thinking..."
}
```

### Continuing an Existing Conversation

```json
POST /send-query
{
    "query": "Can you explain the AgentState class?",
    "conversationId": "existing-conversation-id",
    "userId": "user123"
}
```

### Retrieving Results with History

```
GET /get-results?jobId=uuid&includeHistory=true

Response includes conversationHistory array
```

## Implementation Details

### Message Storage Format

Each message in DynamoDB contains:
- `conversationId`: Unique conversation identifier
- `messageId`: Unique message identifier
- `timestamp`: Unix timestamp
- `role`: "user" or "assistant"
- `content`: Message content
- `jobId`: Associated job ID (optional)
- `metadata`: Additional metadata (optional)

### Conversation Metadata

Special record with `messageId = 'CONVERSATION_META'` stores:
- `userId`: Owner of the conversation
- `createdAt`: Creation timestamp
- `lastUpdatedAt`: Last activity timestamp
- `messageCount`: Total messages in conversation

### Context Window Management

- Bot uses last 6 messages (3 exchanges) for context
- Prevents token limit issues while maintaining relevance
- Older messages still stored but not used for context

## Testing

### Local Testing

```bash
cd codegraph/chatbot
python test_chat_history.py
```

### Lambda Testing

1. Send initial query:
```bash
curl -X POST https://your-api-gateway/send-query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is reflection_bot.py?", "userId": "test-user"}'
```

2. Continue conversation:
```bash
curl -X POST https://your-api-gateway/send-query \
  -H "Content-Type: application/json" \
  -d '{"query": "Tell me more about AgentState", "conversationId": "uuid-from-previous", "userId": "test-user"}'
```

## Best Practices

1. **Conversation Management**
   - Create new conversations for distinct topics
   - Use consistent user IDs for proper history tracking
   - Clean up old conversations periodically

2. **Performance Optimization**
   - Limit history retrieval to recent messages
   - Use the UserIdIndex for user-specific queries
   - Consider implementing conversation archival

3. **Privacy & Security**
   - Implement proper user authentication
   - Ensure users can only access their own conversations
   - Consider encryption for sensitive conversations

## Troubleshooting

### Common Issues

1. **"Table not found" error**
   - Run the setup script to create the table
   - Check AWS region consistency

2. **Permission errors**
   - Update Lambda IAM role with DynamoDB permissions
   - Verify table resource ARNs

3. **History not being used**
   - Ensure conversationId is passed correctly
   - Check that messages are being stored properly
   - Verify bot.analyze_with_history() is called

### Debug Logging

Enable detailed logging in Lambda:
```python
logger.setLevel(logging.DEBUG)
```

## Future Enhancements

1. **Conversation Management API**
   - List user conversations
   - Delete conversations
   - Export conversation history

2. **Advanced Features**
   - Conversation summarization
   - Topic detection and tagging
   - Multi-turn intent recognition

3. **Scalability**
   - Implement conversation archival
   - Add caching for frequently accessed history
   - Consider DynamoDB on-demand pricing

## Migration Notes

For existing deployments:
1. Create the new DynamoDB table
2. Update Lambda function code
3. Update IAM permissions
4. Test with new conversations (existing queries still work without history) 