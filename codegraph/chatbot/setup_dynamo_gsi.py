import boto3
import logging
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_dynamodb_gsi():
    """
    Sets up the Global Secondary Index on the ChatbotResults table
    to enable querying by conversationId.
    """
    # Initialize DynamoDB client
    dynamodb = boto3.client('dynamodb', region_name='us-east-1')
    table_name = 'ChatbotResults'
    
    try:
        # Check if the GSI already exists
        response = dynamodb.describe_table(TableName=table_name)
        
        gsi_exists = False
        for gsi in response.get('Table', {}).get('GlobalSecondaryIndexes', []):
            if gsi['IndexName'] == 'ConversationIdIndex':
                logger.info("ConversationIdIndex already exists")
                gsi_exists = True
                break
                
        if gsi_exists:
            logger.info("No changes needed")
            return
            
        # If the GSI doesn't exist, create it
        logger.info("Creating ConversationIdIndex GSI...")
        response = dynamodb.update_table(
            TableName=table_name,
            AttributeDefinitions=[
                {
                    'AttributeName': 'conversationId',
                    'AttributeType': 'S'  # String type
                }
            ],
            GlobalSecondaryIndexUpdates=[
                {
                    'Create': {
                        'IndexName': 'ConversationIdIndex',
                        'KeySchema': [
                            {
                                'AttributeName': 'conversationId',
                                'KeyType': 'HASH'  # Partition key
                            }
                        ],
                        'Projection': {
                            'ProjectionType': 'ALL'  # Include all attributes
                        },
                        'ProvisionedThroughput': {
                            'ReadCapacityUnits': 5,
                            'WriteCapacityUnits': 5
                        }
                    }
                }
            ]
        )
        
        logger.info("GSI creation initiated, waiting for completion...")
        
        # Wait for the GSI to be created (this can take several minutes)
        while True:
            response = dynamodb.describe_table(TableName=table_name)
            status = next(
                (gsi['IndexStatus'] for gsi in response['Table']['GlobalSecondaryIndexes'] 
                 if gsi['IndexName'] == 'ConversationIdIndex'),
                None
            )
            
            if status == 'ACTIVE':
                logger.info("GSI is now active and ready to use")
                break
                
            logger.info(f"GSI status: {status}, waiting...")
            time.sleep(30)  # Check every 30 seconds
        
    except dynamodb.exceptions.ResourceNotFoundException:
        logger.error(f"Table {table_name} does not exist. Please create it first.")
    except Exception as e:
        logger.error(f"Error setting up GSI: {str(e)}")

if __name__ == "__main__":
    setup_dynamodb_gsi() 