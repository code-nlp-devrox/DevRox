import os
import json
import logging
import time
import boto3
from github_knowledge_graph import GitHubRepoProcessor

# Configure logging for AWS Lambda
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Initialize DynamoDB client
dynamodb = boto3.resource('dynamodb')
user_table = dynamodb.Table(os.environ.get('USER_TABLE_NAME', 'Users'))


def get_user_data(cognito_user_id):
    """
    Retrieve user data from DynamoDB using the Cognito user ID.

    Args:
        cognito_user_id (str): The Cognito user ID

    Returns:
        dict: User data from DynamoDB or None if not found
    """
    try:
        # Construct the primary key for query
        pk = f"USER#{cognito_user_id}"
        sk = "PROFILE"

        response = user_table.get_item(
            Key={
                'PK': pk,
                'SK': sk
            }
        )

        # Check if the item was found
        if 'Item' not in response:
            logger.warning(f"User with Cognito ID {cognito_user_id} not found in DynamoDB")
            return None

        # Return the user data
        return response['Item']

    except Exception as e:
        logger.error(f"Error retrieving user data: {str(e)}", exc_info=True)
        return None


def lambda_handler(event, context):
    """
    AWS Lambda entry point.

    Expected event structure:
    {
        "cognitoUserId": "a41844c8-90d1-7074-27c9-fe5a1ec466a1",
        "branch": "main",  # Optional, defaults to "main"
        "clear_existing": true  # Optional, defaults to false
    }
    """
    start_time = time.time()

    # Extract parameters from the event
    cognito_user_id = event.get('cognitoUserId')
    branch = event.get('branch', 'main')
    clear_existing = event.get('clear_existing', False)

    if not cognito_user_id:
        logger.error("Missing required parameter: cognitoUserId")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': 'Missing required parameter: cognitoUserId'
            })
        }

    # Get Neo4j credentials from environment variables
    neo4j_uri = os.environ.get('NEO4J_URI')
    neo4j_user = os.environ.get('NEO4J_USER')
    neo4j_password = os.environ.get('NEO4J_PASSWORD')

    if not all([neo4j_uri, neo4j_user, neo4j_password]):
        logger.error("Missing required Neo4j environment variables")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'success': False,
                'error': 'Missing required Neo4j environment variables'
            })
        }

    # Get user data from DynamoDB
    user_data = get_user_data(cognito_user_id)

    if not user_data:
        return {
            'statusCode': 404,
            'body': json.dumps({
                'success': False,
                'error': f'User data not found for Cognito ID: {cognito_user_id}'
            })
        }

    # Extract GitHub token and current repository information
    try:
        # For GitHub token, we use the token from gitHubUserTokens
        github_token = user_data.get('gitHubUserTokens', {}).get('accessToken')

        # Get current repository information
        current_repo = user_data.get('currentRepo', {})
        repo_owner = current_repo.get('repoOwner')
        repo_name = current_repo.get('repoName')

        # Construct full repository name (owner/repo)
        repository = f"{repo_owner}/{repo_name}" if repo_owner and repo_name else None

        if not github_token or not repository:
            logger.error("GitHub token or repository information not found in user data")
            return {
                'statusCode': 400,
                'body': json.dumps({
                    'success': False,
                    'error': 'GitHub token or repository information not found in user data'
                })
            }

        logger.info(f"Processing GitHub repository: {repository}, branch: {branch}")

        # Process repository
        processor = GitHubRepoProcessor(
            github_repo=repository,
            github_token=github_token,
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
            branch=branch,
            clear_existing=clear_existing
        )

        result = processor.process()

        # Add Lambda execution information
        end_time = time.time()
        execution_time = end_time - start_time
        result['lambda_execution_time'] = execution_time

        if context:
            result['lambda_request_id'] = context.aws_request_id
            result['lambda_remaining_time_ms'] = context.get_remaining_time_in_millis()

        # ----- Trigger Fargate Task (asynchronous) -----
        ecs_client = boto3.client('ecs')
        try:
            # Trigger the task without needing to capture its output
            ecs_client.run_task(
                cluster='devrox-codegraph-cluster',
                launchType='FARGATE',
                taskDefinition='devrox-codegraph:5',
                count=1,
                overrides={
                    'containerOverrides': [
                        {
                            'name': 'devrox-container',
                            'environment': [
                                {'name': 'COGNITO_USER_ID', 'value': cognito_user_id},
                                {'name': 'REPO_NAME', 'value': repo_name},
                                {'name': 'REPO_OWNER', 'value': repo_owner}
                            ]
                        }
                    ]
                },
                networkConfiguration={
                    'awsvpcConfiguration': {
                        'subnets': ['subnet-05cd1403c6634fc9b'],
                        'securityGroups': ['sg-0a6053ef4e73fef20'],
                        'assignPublicIp': 'ENABLED'
                    }
                }
            )
            logger.info("Fargate task triggered successfully.")
        except Exception as task_error:
            logger.error("Error triggering Fargate task: %s", task_error, exc_info=True)
        # ----- End Triggering Fargate Task -----

        # Format for Step Functions
        return {
            'statusCode': 200 if result.get('success', False) else 500,
            'repository': repository,
            'branch': branch,
            'success': result.get('success', False),
            'symbols_indexed': result.get('symbols_indexed', 0),
            'execution_time': result.get('execution_time_seconds', 0),
            'error': result.get('error', '')
        }

    except Exception as e:
        logger.error(f"Unhandled error: {str(e)}", exc_info=True)
        return {
            'statusCode': 500,
            'repository': repository if 'repository' in locals() else 'unknown',
            'branch': branch,
            'success': False,
            'error': str(e)
        }