import os
import json
import logging
import time
import boto3
import requests
from datetime import datetime, timedelta
from github_knowledge_graph import GitHubRepoProcessor
from codegraph.chatbot.vector_index import index_module_code

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource('dynamodb')
user_table = dynamodb.Table(os.environ.get('USER_TABLE_NAME', 'Users'))

# Environment variables for GitHub OAuth
GITHUB_CLIENT_ID = os.environ.get('GITHUB_CLIENT_ID')
GITHUB_CLIENT_SECRET = os.environ.get('GITHUB_CLIENT_SECRET')

def get_user_data(cognito_user_id):
    """
    Retrieve user data from DynamoDB using the Cognito user ID.
    """
    try:
        pk = f"USER#{cognito_user_id}"
        sk = "PROFILE"
        response = user_table.get_item(Key={'PK': pk, 'SK': sk})

        if 'Item' not in response:
            logger.warning(f"User with Cognito ID {cognito_user_id} not found in DynamoDB")
            return None

        return response['Item']
    except Exception as e:
        logger.error(f"Error retrieving user data: {str(e)}", exc_info=True)
        return None

def update_user_tokens(cognito_user_id, new_tokens):
    """
    Update the user’s GitHub tokens in DynamoDB.
    new_tokens is a dict with fields like:
      {
        "access_token": "...",
        "expires_in": 28800,
        "refresh_token": "...",
        "refresh_token_expires_in": 15897600
      }
    """
    pk = f"USER#{cognito_user_id}"
    sk = "PROFILE"

    # Build the UpdateExpression & ExpressionAttributeValues
    # We assume you store them in gitHubUserTokens: { accessToken, accessTokenExpiresIn, refreshToken, refreshTokenExpiresIn }
    user_table.update_item(
        Key={'PK': pk, 'SK': sk},
        UpdateExpression="""
            SET gitHubUserTokens.accessToken = :access_token,
                gitHubUserTokens.accessTokenExpiresIn = :expires_in,
                gitHubUserTokens.refreshToken = :refresh_token,
                gitHubUserTokens.refreshTokenExpiresIn = :refresh_expires_in,
                updatedAt = :updated_at
        """,
        ExpressionAttributeValues={
            ':access_token': new_tokens['access_token'],
            ':expires_in': str(new_tokens['expires_in']),
            ':refresh_token': new_tokens['refresh_token'],
            ':refresh_expires_in': str(new_tokens['refresh_token_expires_in']),
            ':updated_at': datetime.utcnow().isoformat() + 'Z'
        }
    )

def is_token_expired(user_data):
    """
    Check if the current GitHub user access token is expired by comparing
    the user’s last update time plus the stored 'accessTokenExpiresIn' seconds.
    """
    git_tokens = user_data.get('gitHubUserTokens', {})
    if not git_tokens:
        # No tokens at all -> treat as expired
        return True

    updated_at_str = user_data.get('updatedAt')
    expires_in_str = git_tokens.get('accessTokenExpiresIn')

    if not updated_at_str or not expires_in_str:
        # Missing some crucial info -> treat as expired
        return True

    try:
        updated_at = datetime.fromisoformat(updated_at_str.replace("Z", "+00:00"))
        expires_in = int(expires_in_str)
    except Exception:
        # If parsing fails, treat as expired
        return True

    # The expiration time is updated_at + expires_in seconds
    expiration_time = updated_at + timedelta(seconds=expires_in)
    now = datetime.now(tz=expiration_time.tzinfo)

    return now >= expiration_time

def refresh_github_token(refresh_token):
    """
    Calls GitHub's OAuth endpoint to refresh an existing token.
    Documentation: https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/authorizing-oauth-apps

    Returns a dictionary with new tokens: {
        'access_token': ...,
        'expires_in': ...,
        'refresh_token': ...,
        'refresh_token_expires_in': ...
    }
    """
    url = "https://github.com/login/oauth/access_token"
    headers = {
        'Accept': 'application/json'
    }
    data = {
        'client_id': GITHUB_CLIENT_ID,
        'client_secret': GITHUB_CLIENT_SECRET,
        'grant_type': 'refresh_token',
        'refresh_token': refresh_token
    }

    resp = requests.post(url, headers=headers, data=data)
    if resp.status_code != 200:
        logger.error(f"Failed to refresh GitHub token. Status: {resp.status_code}, Body: {resp.text}")
        raise Exception("GitHub token refresh failed")

    token_data = resp.json()
    # The JSON typically includes: access_token, expires_in, refresh_token, refresh_token_expires_in, scope, token_type
    return {
        'access_token': token_data['access_token'],
        'expires_in': token_data['expires_in'],  # e.g. 28800
        'refresh_token': token_data.get('refresh_token', ''),  # May or may not be returned
        'refresh_token_expires_in': token_data.get('refresh_token_expires_in', 0)
    }

def lambda_handler(event, context):
    start_time = time.time()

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

    # Get Neo4j credentials from environment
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

    # Fetch user data from DynamoDB
    user_data = get_user_data(cognito_user_id)
    if not user_data:
        return {
            'statusCode': 404,
            'body': json.dumps({
                'success': False,
                'error': f'User data not found for Cognito ID: {cognito_user_id}'
            })
        }

    # Attempt to get GitHub OAuth user token from user_data
    github_user_tokens = user_data.get('gitHubUserTokens', {})
    github_token = github_user_tokens.get('accessToken')
    refresh_token = github_user_tokens.get('refreshToken')

    # Also get current repository info
    current_repo = user_data.get('currentRepo', {})
    repo_owner = current_repo.get('repoOwner')
    repo_name = current_repo.get('repoName')
    repository = f"{repo_owner}/{repo_name}" if repo_owner and repo_name else None

    if not github_token or not repository:
        logger.error("GitHub token or repository info not found in user data")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': 'GitHub token or repository information not found in user data'
            })
        }

    # ---------------------
    # 1) Check if token is expired
    # ---------------------
    try:
        if is_token_expired(user_data):
            logger.info("GitHub token is expired. Attempting refresh...")

            if not refresh_token:
                logger.error("No refresh token available to refresh GitHub token.")
                return {
                    'statusCode': 400,
                    'body': json.dumps({
                        'success': False,
                        'error': 'GitHub access token expired and no refresh token is available.'
                    })
                }

            # Refresh the token
            new_tokens = refresh_github_token(refresh_token)
            # Update user in DynamoDB with new tokens
            update_user_tokens(cognito_user_id, new_tokens)

            # Use the newly refreshed token for our repository processing
            github_token = new_tokens['access_token']
            logger.info("Token refresh successful.")
        else:
            logger.info("GitHub token is valid; no refresh needed.")
    except Exception as e:
        logger.error(f"Error during token expiration check/refresh: {str(e)}", exc_info=True)
        return {
            'statusCode': 500,
            'body': json.dumps({
                'success': False,
                'error': f"GitHub token check/refresh error: {str(e)}"
            })
        }

    # 2) Now proceed with the repository processing
    logger.info(f"Processing GitHub repository: {repository}, branch: {branch}")
    try:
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

        # Add Lambda execution info
        end_time = time.time()
        execution_time = end_time - start_time
        result['lambda_execution_time'] = execution_time

        if context:
            result['lambda_request_id'] = context.aws_request_id
            result['lambda_remaining_time_ms'] = context.get_remaining_time_in_millis()

        # ----- Trigger Fargate Task (asynchronous) -----
        ecs_client = boto3.client('ecs')
        try:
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

        # Generate vector index
        index_module_code()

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
