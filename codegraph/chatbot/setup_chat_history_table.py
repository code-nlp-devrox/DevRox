#!/usr/bin/env python3
"""
Script to create the DynamoDB table for storing chat conversations.
Run this once to set up the infrastructure.
"""

import boto3
import sys

def create_chat_history_table(region='us-east-1'):
    """Create the ChatbotConversations DynamoDB table"""
    
    dynamodb = boto3.resource('dynamodb', region_name=region)
    
    table_name = 'ChatbotConversations'
    
    try:
        # Check if table already exists
        existing_tables = [table.name for table in dynamodb.tables.all()]
        if table_name in existing_tables:
            print(f"Table {table_name} already exists!")
            return dynamodb.Table(table_name)
        
        # Create the table
        table = dynamodb.create_table(
            TableName=table_name,
            KeySchema=[
                {
                    'AttributeName': 'conversationId',
                    'KeyType': 'HASH'  # Partition key
                },
                {
                    'AttributeName': 'messageId',
                    'KeyType': 'RANGE'  # Sort key
                }
            ],
            AttributeDefinitions=[
                {
                    'AttributeName': 'conversationId',
                    'AttributeType': 'S'
                },
                {
                    'AttributeName': 'messageId',
                    'AttributeType': 'S'
                },
                {
                    'AttributeName': 'userId',
                    'AttributeType': 'S'
                },
                {
                    'AttributeName': 'lastUpdatedAt',
                    'AttributeType': 'N'
                }
            ],
            GlobalSecondaryIndexes=[
                {
                    'IndexName': 'UserIdIndex',
                    'Keys': [
                        {
                            'AttributeName': 'userId',
                            'KeyType': 'HASH'
                        },
                        {
                            'AttributeName': 'lastUpdatedAt',
                            'KeyType': 'RANGE'
                        }
                    ],
                    'Projection': {
                        'ProjectionType': 'ALL'
                    },
                    'ProvisionedThroughput': {
                        'ReadCapacityUnits': 5,
                        'WriteCapacityUnits': 5
                    }
                }
            ],
            ProvisionedThroughput={
                'ReadCapacityUnits': 10,
                'WriteCapacityUnits': 10
            }
        )
        
        # Wait for table to be created
        print(f"Creating table {table_name}...")
        table.wait_until_exists()
        print(f"Table {table_name} created successfully!")
        
        # Print table info
        print(f"\nTable Details:")
        print(f"  Table Name: {table.table_name}")
        print(f"  Table Status: {table.table_status}")
        print(f"  Item Count: {table.item_count}")
        print(f"  Primary Key: conversationId (Partition), messageId (Sort)")
        print(f"  Global Secondary Index: UserIdIndex (userId, lastUpdatedAt)")
        
        return table
        
    except Exception as e:
        print(f"Error creating table: {e}")
        sys.exit(1)


def delete_table(region='us-east-1'):
    """Delete the ChatbotConversations table (use with caution!)"""
    
    dynamodb = boto3.resource('dynamodb', region_name=region)
    table_name = 'ChatbotConversations'
    
    try:
        table = dynamodb.Table(table_name)
        table.delete()
        print(f"Deleting table {table_name}...")
        table.wait_until_not_exists()
        print(f"Table {table_name} deleted successfully!")
    except Exception as e:
        print(f"Error deleting table: {e}")
        sys.exit(1)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Manage ChatbotConversations DynamoDB table')
    parser.add_argument('action', choices=['create', 'delete'], 
                       help='Action to perform on the table')
    parser.add_argument('--region', default='us-east-1', 
                       help='AWS region (default: us-east-1)')
    
    args = parser.parse_args()
    
    if args.action == 'create':
        create_chat_history_table(args.region)
    elif args.action == 'delete':
        # Ask for confirmation
        response = input(f"Are you sure you want to delete the ChatbotConversations table? (yes/no): ")
        if response.lower() == 'yes':
            delete_table(args.region)
        else:
            print("Table deletion cancelled.") 