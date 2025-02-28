import os
import json
import logging
import time
from github_knowledge_graph import GitHubRepoProcessor

# Configure logging for AWS Lambda
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def lambda_handler(event, context):
    """
    AWS Lambda entry point.

    Expected event structure:
    {
        "repository": "username/repo",
        "branch": "main",  # Optional, defaults to "main"
        "clear_existing": true,  # Optional, defaults to false
        "github_token": "your-github-token"  # GitHub Personal Access Token
    }
    """
    start_time = time.time()

    # Extract parameters from the event
    repo = event.get('repository')
    branch = event.get('branch', 'main')
    clear_existing = event.get('clear_existing', False)
    github_token = event.get('github_token')

    # Get Neo4j credentials from environment variables
    neo4j_uri = os.environ.get('NEO4J_URI')
    neo4j_user = os.environ.get('NEO4J_USER')
    neo4j_password = os.environ.get('NEO4J_PASSWORD')

    if not repo or not github_token:
        logger.error("Missing required parameters: repository and/or github_token")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': 'Missing required parameters: repository and/or github_token'
            })
        }

    if not all([neo4j_uri, neo4j_user, neo4j_password]):
        logger.error("Missing required Neo4j environment variables")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'success': False,
                'error': 'Missing required Neo4j environment variables'
            })
        }

    logger.info(f"Processing GitHub repository: {repo}, branch: {branch}")

    try:
        # Process repository
        processor = GitHubRepoProcessor(
            github_repo=repo,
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

        # Format for Step Functions
        return {
            'statusCode': 200 if result.get('success', False) else 500,
            'repository': repo,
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
            'repository': repo,
            'branch': branch,
            'success': False,
            'error': str(e)
        }