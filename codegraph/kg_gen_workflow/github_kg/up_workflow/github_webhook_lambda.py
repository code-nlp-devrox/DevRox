import os
import json
import logging
import base64
import boto3
from github import Github
from github.GithubException import GithubException

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

def lambda_handler(event, context):
    """
    AWS Lambda function triggered by GitHub webhooks to process PR merges.
    
    This function:
    1. Validates the incoming webhook payload
    2. Updates the knowledge graph for changed files
    3. Triggers a Fargate task for documentation generation asynchronously
    """
    try:
        logger.info("Received webhook event")
        
        # Parse the webhook payload from API Gateway
        if 'body' in event:
            body = event['body']
            if event.get('isBase64Encoded', False):
                body = base64.b64decode(body).decode('utf-8')
                
            if isinstance(body, str):
                payload = json.loads(body)
            else:
                payload = body
        else:
            # Direct Lambda invocation
            payload = event
        
        # Validate the payload is a PR merge event
        if not is_valid_pr_merge_event(payload):
            logger.info("Not a valid PR merge event, ignoring")
            return {
                'statusCode': 200,
                'body': json.dumps({'status': 'ignored', 'reason': 'Not a valid PR merge event'})
            }
        
        # Extract repository details
        repo_owner = payload['repository']['owner']['login']
        repo_name = payload['repository']['name']
        repo_full_name = f"{repo_owner}/{repo_name}"
        pr_number = payload['pull_request']['number']
        base_branch = payload['pull_request']['base']['ref']
        
        logger.info(f"Processing PR merge for {repo_full_name} PR #{pr_number}")
        
        # Get GitHub token from environment
        github_token = os.environ.get('GITHUB_API_TOKEN')
        if not github_token:
            logger.error("GitHub API token not configured")
            return {
                'statusCode': 500,
                'body': json.dumps({'status': 'error', 'message': 'GitHub API token not configured'})
            }
        
        # Initialize GitHub client
        g = Github(github_token)
        repo = g.get_repo(repo_full_name)
        
        # Get the PR and changed files
        try:
            pr = repo.get_pull(pr_number)
            changed_files = list(pr.get_files())
            
            logger.info(f"Found {len(changed_files)} changed files in PR #{pr_number}")
            
            if not changed_files:
                return {
                    'statusCode': 200,
                    'body': json.dumps({'status': 'success', 'message': 'No files to update'})
                }
            
            # Categorize files by change type
            added_files = []
            modified_files = []
            deleted_files = []
            
            for file in changed_files:
                if file.status == 'added':
                    added_files.append(file.filename)
                elif file.status == 'modified':
                    modified_files.append(file.filename)
                elif file.status == 'removed':
                    deleted_files.append(file.filename)
            
            logger.info(f"Added: {len(added_files)}, Modified: {len(modified_files)}, Deleted: {len(deleted_files)}")
            
        except GithubException as e:
            logger.error(f"GitHub API error: {str(e)}")
            return {
                'statusCode': 500,
                'body': json.dumps({'status': 'error', 'message': f'GitHub API error: {str(e)}'})
            }
        
        # Update knowledge graph
        update_result = update_knowledge_graph(
            repo_full_name,
            added_files + modified_files,
            deleted_files,
            github_token,
            base_branch
        )
        
        if not update_result['success']:
            return {
                'statusCode': 500,
                'body': json.dumps({'status': 'error', 'message': update_result['message']})
            }
        
        # Trigger Fargate task for documentation generation asynchronously
        # We don't wait for the result - just trigger and continue
        trigger_fargate_task_async(
            repo_owner,
            repo_name,
            added_files + modified_files,
            deleted_files
        )
        
        # Return success immediately without waiting for Fargate task completion
        return {
            'statusCode': 200,
            'body': json.dumps({
                'status': 'success',
                'message': f"Knowledge graph updated and documentation generation task triggered for {len(changed_files)} files",
                'kg_update': update_result,
                'files': {
                    'added': len(added_files),
                    'modified': len(modified_files),
                    'deleted': len(deleted_files)
                }
            })
        }
        
    except Exception as e:
        logger.error(f"Error processing webhook: {str(e)}", exc_info=True)
        return {
            'statusCode': 500,
            'body': json.dumps({'status': 'error', 'message': str(e)})
        }


def is_valid_pr_merge_event(payload):
    """
    Validate that this is a PR merge event.
    """
    return (
        isinstance(payload, dict) and
        payload.get('action') == 'closed' and
        'pull_request' in payload and
        payload['pull_request'].get('merged') is True
    )


def update_knowledge_graph(repo_full_name, changed_files, deleted_files, github_token, branch):
    """
    Update the knowledge graph for changed files using GitHubRepoProcessor.
    """
    try:
        logger.info(f"Updating knowledge graph for {len(changed_files)} changed files and removing {len(deleted_files)} deleted files")
        
        # Neo4j connection parameters
        neo4j_uri = os.environ.get('NEO4J_URI')
        neo4j_user = os.environ.get('NEO4J_USER')
        neo4j_password = os.environ.get('NEO4J_PASSWORD')
        
        if not all([neo4j_uri, neo4j_user, neo4j_password]):
            return {'success': False, 'message': 'Neo4j connection parameters not configured'}
        
        # Import the GitHubRepoProcessor
        try:
            from codegraph.codegraph.github_repo_processor import GitHubRepoProcessor
        except ImportError:
            logger.error("Failed to import GitHubRepoProcessor. Check Lambda layer configuration.")
            return {'success': False, 'message': 'Failed to import GitHubRepoProcessor'}
        
        # Initialize repository processor
        repo_processor = GitHubRepoProcessor(
            github_repo=repo_full_name,
            github_token=github_token,
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
            branch=branch,
            clear_existing=False  # Don't clear existing data
        )
        
        # Process only specific files
        result = repo_processor.process_specific_files(changed_files, deleted_files)
        
        if result.get('success', False):
            logger.info(f"Knowledge graph updated successfully")
            return {'success': True, 'message': 'Knowledge graph updated successfully', 'details': result}
        else:
            logger.error(f"Error updating knowledge graph: {result.get('error', 'Unknown error')}")
            return {'success': False, 'message': f"Error updating knowledge graph: {result.get('error', 'Unknown error')}"}
        
    except Exception as e:
        logger.error(f"Error updating knowledge graph: {str(e)}", exc_info=True)
        return {'success': False, 'message': str(e)}


def trigger_fargate_task_async(repo_owner, repo_name, changed_files, deleted_files):
    """
    Trigger an AWS Fargate task to generate documentation for changed files asynchronously.
    Does not wait for task completion.
    """
    try:
        logger.info(f"Triggering Fargate task for documentation generation asynchronously")
        
        # Get task parameters from environment
        cluster = os.environ.get('ECS_CLUSTER')
        task_definition = os.environ.get('ECS_TASK_DEFINITION')
        subnet = os.environ.get('SUBNET_ID')
        security_group = os.environ.get('SECURITY_GROUP_ID')
        container_name = os.environ.get('CONTAINER_NAME', 'documentation-generator')
        
        if not all([cluster, task_definition, subnet, security_group]):
            logger.error('ECS task parameters not configured')
            return  # Just log and return - don't fail the Lambda
        
        # Prepare task input as environment variables
        environment = [
            {'name': 'REPO_OWNER', 'value': repo_owner},
            {'name': 'REPO_NAME', 'value': repo_name},
            {'name': 'CHANGED_FILES', 'value': json.dumps(changed_files)},
            {'name': 'DELETED_FILES', 'value': json.dumps(deleted_files)},
            {'name': 'NEO4J_URI', 'value': os.environ.get('NEO4J_URI', '')},
            {'name': 'NEO4J_USER', 'value': os.environ.get('NEO4J_USER', '')},
            {'name': 'NEO4J_PASSWORD', 'value': os.environ.get('NEO4J_PASSWORD', '')},
            {'name': 'S3_BUCKET_NAME', 'value': os.environ.get('S3_BUCKET_NAME', '')},
            {'name': 'REPO_DESCRIPTION', 'value': os.environ.get('REPO_DESCRIPTION', '')}
        ]
        
        # Create ECS client
        ecs_client = boto3.client('ecs')
        
        # Run Fargate task asynchronously
        try:
            response = ecs_client.run_task(
                cluster=cluster,
                taskDefinition=task_definition,
                count=1,
                launchType='FARGATE',
                networkConfiguration={
                    'awsvpcConfiguration': {
                        'subnets': [subnet],
                        'securityGroups': [security_group],
                        'assignPublicIp': 'ENABLED'
                    }
                },
                overrides={
                    'containerOverrides': [
                        {
                            'name': container_name,
                            'environment': environment
                        }
                    ]
                }
            )
            
            # Just log the task info but don't wait or check for completion
            if response['tasks']:
                task_arn = response['tasks'][0]['taskArn']
                logger.info(f"Fargate task started asynchronously: {task_arn}")
            else:
                failures = response.get('failures', [])
                failure_message = failures[0].get('reason', 'Unknown error') if failures else 'Unknown error'
                logger.error(f"Failed to start Fargate task: {failure_message}")
            
        except Exception as e:
            logger.error(f"Error starting Fargate task: {str(e)}")
        
    except Exception as e:
        logger.error(f"Error preparing Fargate task: {str(e)}")
        # Don't re-raise the exception - just log it and continue


# For local testing
if __name__ == "__main__":
    # Example event payload for testing
    test_event = {
        "body": json.dumps({
            "action": "closed",
            "pull_request": {
                "merged": True,
                "number": 1,
                "base": {"ref": "main"}
            },
            "repository": {
                "owner": {"login": "test-owner"},
                "name": "test-repo"
            }
        }),
        "isBase64Encoded": False
    }
    
    # Set required environment variables for testing
    os.environ['GITHUB_API_TOKEN'] = 'your-github-token'
    os.environ['NEO4J_URI'] = 'bolt://localhost:7687'
    os.environ['NEO4J_USER'] = 'neo4j'
    os.environ['NEO4J_PASSWORD'] = 'password'
    os.environ['ECS_CLUSTER'] = 'documentation-cluster'
    os.environ['ECS_TASK_DEFINITION'] = 'documentation-generator'
    os.environ['SUBNET_ID'] = 'subnet-12345678'
    os.environ['SECURITY_GROUP_ID'] = 'sg-12345678'
    os.environ['S3_BUCKET_NAME'] = 'your-documentation-bucket'
    
    result = lambda_handler(test_event, None)
    print(json.dumps(result, indent=2))