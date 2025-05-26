import boto3
import json
import time
import uuid
from typing import List, Dict, Optional, Any
from boto3.dynamodb.conditions import Key
import logging

logger = logging.getLogger(__name__)

class ChatHistoryManager:
    """Manages chat history storage and retrieval in DynamoDB"""
    
    def __init__(self, table_name: str = 'ChatbotConversations', region_name: str = 'us-east-1'):
        self.dynamodb = boto3.resource('dynamodb', region_name=region_name)
        self.table = self.dynamodb.Table(table_name)
        
    def create_conversation(self, user_id: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Create a new conversation and return the conversation ID"""
        conversation_id = str(uuid.uuid4())
        timestamp = int(time.time())
        
        item = {
            'conversationId': conversation_id,
            'userId': user_id,
            'createdAt': timestamp,
            'lastUpdatedAt': timestamp,
            'messageCount': 0,
            'metadata': metadata or {}
        }
        
        try:
            self.table.put_item(Item=item)
            logger.info(f"Created new conversation: {conversation_id}")
            return conversation_id
        except Exception as e:
            logger.error(f"Error creating conversation: {e}")
            raise
    
    def add_message(self, conversation_id: str, role: str, content: str, 
                   job_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Add a message to a conversation"""
        timestamp = int(time.time())
        message_id = str(uuid.uuid4())
        
        # Create message item
        message = {
            'conversationId': conversation_id,
            'messageId': message_id,
            'timestamp': timestamp,
            'role': role,  # 'user' or 'assistant'
            'content': content,
            'jobId': job_id,
            'metadata': metadata or {}
        }
        
        try:
            # Store message
            self.table.put_item(Item=message)
            
            # Update conversation metadata
            self.table.update_item(
                Key={'conversationId': conversation_id, 'messageId': 'CONVERSATION_META'},
                UpdateExpression="SET lastUpdatedAt = :timestamp, messageCount = messageCount + :inc",
                ExpressionAttributeValues={
                    ':timestamp': timestamp,
                    ':inc': 1
                }
            )
            
            logger.info(f"Added message {message_id} to conversation {conversation_id}")
            return message
        except Exception as e:
            logger.error(f"Error adding message: {e}")
            raise
    
    def get_conversation_history(self, conversation_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve conversation history"""
        try:
            # Query all messages for this conversation, sorted by timestamp
            response = self.table.query(
                KeyConditionExpression=Key('conversationId').eq(conversation_id),
                ScanIndexForward=True,  # Sort by timestamp ascending
                Limit=limit
            )
            
            # Filter out the metadata item and return only messages
            messages = [item for item in response.get('Items', []) 
                       if item.get('messageId') != 'CONVERSATION_META']
            
            # Sort by timestamp to ensure correct order
            messages.sort(key=lambda x: x.get('timestamp', 0))
            
            logger.info(f"Retrieved {len(messages)} messages for conversation {conversation_id}")
            return messages
        except Exception as e:
            logger.error(f"Error retrieving conversation history: {e}")
            raise
    
    def get_recent_conversations(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent conversations for a user"""
        try:
            # This would require a GSI (Global Secondary Index) on userId
            # For now, we'll implement a simplified version
            response = self.table.scan(
                FilterExpression=Key('userId').eq(user_id) & Key('messageId').eq('CONVERSATION_META'),
                Limit=limit
            )
            
            conversations = response.get('Items', [])
            # Sort by lastUpdatedAt descending
            conversations.sort(key=lambda x: x.get('lastUpdatedAt', 0), reverse=True)
            
            return conversations[:limit]
        except Exception as e:
            logger.error(f"Error retrieving conversations for user: {e}")
            raise
    
    def format_messages_for_bot(self, messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Format conversation history for the reflection bot"""
        formatted = []
        for msg in messages:
            formatted.append({
                'role': msg.get('role', 'user'),
                'content': msg.get('content', ''),
                'timestamp': msg.get('timestamp', 0)
            })
        return formatted

# DynamoDB table schema (for reference/creation):
"""
Table Name: ChatbotConversations
Primary Key: 
  - Partition Key: conversationId (String)
  - Sort Key: messageId (String)

For conversation metadata, use messageId = 'CONVERSATION_META'
For actual messages, use messageId = unique UUID

Global Secondary Index (optional but recommended):
  - Name: UserIdIndex
  - Partition Key: userId (String)
  - Sort Key: lastUpdatedAt (Number)
""" 