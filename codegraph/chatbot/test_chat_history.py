#!/usr/bin/env python3
"""
Test script to demonstrate chat history functionality with the chatbot.
This shows how to use the chat history feature locally.
"""

import sys
from typing import List, Dict
from dynamo_chat_history import ChatHistoryManager
from src.bot.reflection_bot import get_bot

def test_chat_with_history():
    """Test the chatbot with conversation history"""
    
    # Initialize chat history manager
    chat_manager = ChatHistoryManager()
    
    # Create a new conversation
    user_id = "test-user-123"
    conversation_id = chat_manager.create_conversation(user_id)
    print(f"Created new conversation: {conversation_id}\n")
    
    # Get the bot instance
    bot = get_bot()
    
    # Simulate a conversation
    queries = [
        "What does the reflection_bot.py file do?",
        "Can you explain the AgentState class in more detail?",
        "How does it handle search results?",
        "What search engines does it use?"
    ]
    
    conversation_history = []
    
    for i, query in enumerate(queries):
        print(f"\n{'='*60}")
        print(f"Query {i+1}: {query}")
        print(f"{'='*60}")
        
        # Add user message to history
        chat_manager.add_message(
            conversation_id=conversation_id,
            role='user',
            content=query
        )
        
        # Get bot response with history
        if conversation_history:
            response = bot.analyze_with_history(query, conversation_history)
        else:
            response = bot.analyze(query)
        
        print(f"\nBot Response:\n{response}")
        
        # Add assistant response to history
        chat_manager.add_message(
            conversation_id=conversation_id,
            role='assistant',
            content=response
        )
        
        # Update local conversation history
        conversation_history.append({'role': 'user', 'content': query})
        conversation_history.append({'role': 'assistant', 'content': response})
        
        # Keep only last 6 messages (3 exchanges) for context
        if len(conversation_history) > 6:
            conversation_history = conversation_history[-6:]
    
    # Retrieve and display full conversation from DynamoDB
    print(f"\n{'='*60}")
    print("Full Conversation History from DynamoDB:")
    print(f"{'='*60}")
    
    stored_history = chat_manager.get_conversation_history(conversation_id)
    for msg in stored_history:
        role = msg.get('role', 'unknown')
        content = msg.get('content', '')
        print(f"\n[{role.upper()}]:\n{content[:200]}..." if len(content) > 200 else f"\n[{role.upper()}]:\n{content}")
    
    print(f"\nTotal messages in conversation: {len(stored_history)}")
    
    # Test retrieving recent conversations for a user
    print(f"\n{'='*60}")
    print(f"Recent conversations for user {user_id}:")
    print(f"{'='*60}")
    
    recent_convos = chat_manager.get_recent_conversations(user_id, limit=5)
    for conv in recent_convos:
        print(f"- Conversation {conv['conversationId']}: {conv.get('messageCount', 0)} messages")


def test_continue_existing_conversation():
    """Test continuing an existing conversation"""
    
    print("\n\nTEST: Continuing an existing conversation")
    print("="*60)
    
    # Initialize chat history manager
    chat_manager = ChatHistoryManager()
    
    # For this test, you would use an existing conversation_id
    # For demo purposes, we'll create a new one and simulate it being "existing"
    user_id = "test-user-456"
    conversation_id = chat_manager.create_conversation(user_id)
    
    # Simulate some existing history
    existing_messages = [
        ("user", "What is the purpose of the vector_index.py file?"),
        ("assistant", "The vector_index.py file manages semantic search functionality..."),
        ("user", "How does it integrate with Pinecone?"),
        ("assistant", "It integrates with Pinecone by creating embeddings...")
    ]
    
    # Store existing messages
    for role, content in existing_messages:
        chat_manager.add_message(conversation_id, role, content)
    
    # Now continue the conversation
    bot = get_bot()
    
    # Retrieve history
    stored_history = chat_manager.get_conversation_history(conversation_id)
    formatted_history = chat_manager.format_messages_for_bot(stored_history)
    
    # Ask a follow-up question that references previous context
    new_query = "What embedding model does it use for generating these embeddings?"
    
    print(f"Continuing conversation {conversation_id}")
    print(f"Previous messages: {len(formatted_history)}")
    print(f"New query: {new_query}")
    
    # Get response with history context
    response = bot.analyze_with_history(new_query, formatted_history)
    
    print(f"\nBot Response (with context):\n{response}")
    
    # Store the new exchange
    chat_manager.add_message(conversation_id, 'user', new_query)
    chat_manager.add_message(conversation_id, 'assistant', response)


if __name__ == "__main__":
    print("Testing Chatbot with Conversation History")
    print("="*60)
    
    try:
        # Test new conversation with history
        test_chat_with_history()
        
        # Test continuing existing conversation
        test_continue_existing_conversation()
        
    except Exception as e:
        print(f"\nError during testing: {e}")
        import traceback
        traceback.print_exc() 