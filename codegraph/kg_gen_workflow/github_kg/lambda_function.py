import os
import json
import logging
import time
import boto3
import sys
import urllib.request
import urllib.parse
from datetime import datetime
from neo4j import GraphDatabase

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Report Python version
logger.info(f"Lambda function starting with Python version: {sys.version}")

# Don't import these modules at the top level to avoid circular imports
# from .github_py_graph import GitHubRepoProcessor
# from .github_js_kg import GitHubJsRepoProcessor

# GitHub App credentials from environment variables
GITHUB_APP_ID = os.environ.get('GITHUB_APP_ID')
GITHUB_APP_PRIVATE_KEY = os.environ.get('GITHUB_APP_PRIVATE_KEY', '').replace('\\n', '\n')

# AWS Resources
dynamodb = boto3.resource('dynamodb')
user_table = dynamodb.Table(os.environ.get('USER_TABLE_NAME', 'Users'))


def refresh_github_app_token(installation_id):
    """
    Refresh GitHub App installation token using JWT authentication.
    """
    try:
        import jwt

        if not GITHUB_APP_ID or not GITHUB_APP_PRIVATE_KEY:
            raise ValueError("GitHub App credentials not properly configured in environment variables")

        logger.info(f"Refreshing GitHub App token for installation ID: {installation_id}")

        # Create a JWT for GitHub App authentication
        now = int(time.time())
        payload = {
            'iat': now,  # issued at time
            'exp': now + 600,  # expires after 10 minutes
            'iss': GITHUB_APP_ID
        }

        jwt_token = jwt.encode(payload, GITHUB_APP_PRIVATE_KEY, algorithm='RS256')

        # Get installation access token
        url = f"https://api.github.com/app/installations/{installation_id}/access_tokens"

        headers = {
            'Authorization': f'Bearer {jwt_token}',
            'Accept': 'application/vnd.github.v3+json',
            'User-Agent': 'CodeGraph-Knowledge-Generator'
        }

        req = urllib.request.Request(url, headers=headers, method='POST')

        with urllib.request.urlopen(req) as response:
            response_data = json.loads(response.read().decode('utf-8'))

            token_data = {
                'token': response_data['token'],
                'expires_at': response_data['expires_at'],
                'permissions': response_data.get('permissions', {}),
                'repository_selection': response_data.get('repository_selection', 'all')
            }

            logger.info(f"Successfully refreshed GitHub App token (expires: {token_data['expires_at']})")
            return token_data

    except Exception as e:
        logger.error(f"Error refreshing GitHub App token: {str(e)}", exc_info=True)
        raise


def update_user_tokens(cognito_user_id, new_token_data):
    """
    Update the GitHub App token in DynamoDB.
    """
    try:
        pk = f"USER#{cognito_user_id}"
        sk = "PROFILE"

        # Update only the gitHubAppToken field
        user_table.update_item(
            Key={'PK': pk, 'SK': sk},
            UpdateExpression="SET gitHubAppToken = :app_token, updatedAt = :updated_at",
            ExpressionAttributeValues={
                ':app_token': new_token_data,
                ':updated_at': datetime.utcnow().isoformat() + 'Z'
            }
        )
        logger.info("GitHub App token updated in DynamoDB")
    except Exception as e:
        logger.error(f"Error updating GitHub App token in DynamoDB: {str(e)}")
        # Continue with execution even if update fails


def delete_existing_documentation(cognito_user_id):
    """
    Delete any existing documentation in S3 for the given user ID.
    """
    if not cognito_user_id:
        logger.warning("Cannot delete documentation: Empty cognito_user_id")
        return
    
    try:
        s3_client = boto3.client('s3')
        bucket_name = os.environ.get('S3_BUCKET_NAME', '')
        
        if not bucket_name:
            logger.warning("S3_BUCKET_NAME environment variable not set. Cannot delete existing documentation.")
            return
            
        # List objects with the user ID prefix in the bucket
        logger.info(f"Checking for existing documentation for user {cognito_user_id} in bucket {bucket_name}")
        prefix = f"{cognito_user_id}/"
        response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix=prefix)
        
        # If no objects are found, return early
        if 'Contents' not in response:
            logger.info(f"No existing documentation found for user {cognito_user_id}")
            return
            
        # Create a list of objects to delete
        objects_to_delete = [{'Key': obj['Key']} for obj in response['Contents']]
        count = len(objects_to_delete)
        
        if count > 0:
            logger.info(f"Deleting {count} existing documentation files for user {cognito_user_id}")
            # Delete the objects
            s3_client.delete_objects(
                Bucket=bucket_name,
                Delete={'Objects': objects_to_delete}
            )
            
            # Check if there are more objects (pagination)
            while response['IsTruncated']:
                response = s3_client.list_objects_v2(
                    Bucket=bucket_name,
                    Prefix=prefix,
                    ContinuationToken=response['NextContinuationToken']
                )
                if 'Contents' in response:
                    objects_to_delete = [{'Key': obj['Key']} for obj in response['Contents']]
                    count = len(objects_to_delete)
                    logger.info(f"Deleting {count} more documentation files for user {cognito_user_id}")
                    s3_client.delete_objects(
                        Bucket=bucket_name,
                        Delete={'Objects': objects_to_delete}
                    )
                    
            logger.info(f"Successfully deleted all existing documentation for user {cognito_user_id}")
        else:
            logger.info(f"No documentation files to delete for user {cognito_user_id}")
    except Exception as e:
        logger.error(f"Error deleting existing documentation for user {cognito_user_id}: {str(e)}")
        # Continue with execution even if deletion fails


def lambda_handler(event, context):
    start_time = time.time()
    
    # Import the necessary modules inside the handler to avoid circular imports
    from .github_py_graph import GitHubRepoProcessor
    from .github_js_kg import GitHubJsRepoProcessor

    # Extract user data directly from the event
    user_data = event  # The entire event is the user data
    
    # Get and validate cognito_user_id early
    cognito_user_id = user_data.get('cognitoUserId')
    if not cognito_user_id or not isinstance(cognito_user_id, str) or cognito_user_id.strip() == '':
        logger.error("Missing or invalid cognitoUserId in the event")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': 'Missing or invalid cognitoUserId in the event'
            })
        }
    
    # Set environment variables from apiKeys at the beginning of the function
    api_keys = user_data.get('apiKeys', {})
    
    # GitHub App Credentials
    if 'github_app_id' in api_keys:
        os.environ['GITHUB_APP_ID'] = api_keys.get('github_app_id')
    if 'github_app_private_key' in api_keys:
        os.environ['GITHUB_APP_PRIVATE_KEY'] = api_keys.get('github_app_private_key')
    
    # Neo4j Database Credentials
    if 'neo4j_uri' in api_keys:
        os.environ['NEO4J_URI'] = api_keys.get('neo4j_uri')
    if 'neo4j_user' in api_keys:
        os.environ['NEO4J_USER'] = api_keys.get('neo4j_user')
    if 'neo4j_password' in api_keys:
        os.environ['NEO4J_PASSWORD'] = api_keys.get('neo4j_password')
    
    # AI API Keys
    if 'openai' in api_keys:
        os.environ['OPENAI_API_KEY'] = api_keys.get('openai')
    if 'anthropic' in api_keys:
        os.environ['ANTHROPIC_API_KEY'] = api_keys.get('anthropic')
    if 'gemini' in api_keys:
        os.environ['GOOGLE_API_KEY'] = api_keys.get('gemini')
    
    # Pinecone Vector Database Keys
    if 'pinecone_api_key' in api_keys:
        os.environ['PINECONE_API_KEY'] = api_keys.get('pinecone_api_key')
    if 'pinecone_env' in api_keys:
        os.environ['PINECONE_ENV'] = api_keys.get('pinecone_env')
    if 'pinecone_index' in api_keys:
        os.environ['PINECONE_INDEX'] = api_keys.get('pinecone_index')
    
    branch = user_data.get('branch', 'main')
    
    # Always set clear_existing to True to clear any existing knowledge graph
    clear_existing = True
    logger.info("Setting clear_existing=True to always clear existing knowledge graph")
    
    # If clear_existing is True, delete all nodes and relationships in Neo4j
    if clear_existing:
        try:
            neo4j_uri = os.environ.get('NEO4J_URI')
            neo4j_user = os.environ.get('NEO4J_USER')
            neo4j_password = os.environ.get('NEO4J_PASSWORD')
            
            if not all([neo4j_uri, neo4j_user, neo4j_password]):
                logger.error("Neo4j credentials not found, skipping graph clearing.")
            else:
                with GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password)) as driver:
                    with driver.session() as session:
                        logger.info("Clearing existing knowledge graph in Neo4j...")
                        session.run("MATCH (n) DETACH DELETE n")
                        logger.info("Knowledge graph cleared successfully.")
        except Exception as e:
            logger.error(f"Error clearing Neo4j graph: {str(e)}")
            # Optionally, decide if you want to proceed or return an error
            # For now, let's log and continue

    # Get language parameter from user data or currentRepo
    language = user_data.get('language', None)
    
    # If language is not directly specified, check if it's in currentRepo.repoLanguage
    if not language and 'currentRepo' in user_data and 'repoLanguage' in user_data['currentRepo']:
        language = user_data['currentRepo']['repoLanguage']
    
    # Error if no language is provided
    if not language:
        logger.error("Missing required parameter: language. Must be provided directly or via currentRepo.repoLanguage")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': 'Missing required parameter: language. Must be provided directly or via currentRepo.repoLanguage'
            })
        }
    
    language = language.lower()
    
    # Get LLM provider parameter from llmPreferences instead of provider
    llm_preferences = user_data.get('llmPreferences', {})
    provider = llm_preferences.get('selectedProvider', None)
    
    # JavaScript specific parameters
    max_workers = user_data.get('max_workers', 10)
    debug_imports = user_data.get('debug_imports', False)
    skip_common_exclusions = user_data.get('skip_common_exclusions', False)
    parser = user_data.get('parser', 'typescript')

    # Validate language parameter
    valid_languages = ['python', 'javascript', 'typescript', 'js', 'ts']
    if language not in valid_languages:
        logger.error(f"Invalid language parameter: {language}. Must be one of {valid_languages}")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': f'Invalid language parameter: {language}. Must be one of {valid_languages}'
            })
        }
        
    # Map shorthand language codes to their full names
    if language in ['js', 'typescript', 'ts']:
        language = 'javascript'

    if not cognito_user_id:
        logger.error("Missing required parameter: cognitoUserId in the event")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': 'Missing required parameter: cognitoUserId'
            })
        }

    # Get repository info directly from the event
    current_repo = user_data.get('currentRepo', {})
    repo_owner = current_repo.get('repoOwner')
    repo_name = current_repo.get('repoName')
    repo_description = current_repo.get('repoDescription')
    repository = f"{repo_owner}/{repo_name}" if repo_owner and repo_name else None

    if not repository:
        logger.error("Repository information not found in event data")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': 'Repository information not found in event data'
            })
        }
    
    # Validate Neo4j credentials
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

    # Always refresh the GitHub App token using the installation ID
    installation_id = user_data.get('gitHubAppInstallationId')
    if not installation_id:
        logger.error("GitHub App installation ID not found in event data")
        return {
            'statusCode': 400,
            'body': json.dumps({
                'success': False,
                'error': 'GitHub App installation ID not found. Please reinstall the GitHub App.'
            })
        }

    # If this is a debug run, stop here and do not process the repository
    if (repo_description == "debug message from Marty === +++"):
        logger.info("Debug message from Marty === +++")
        return {
            'statusCode': 200,
            'body': json.dumps({
                'success': True,
                'message': 'Debug message from Marty === +++'
            })
        }
    
    # Check if GitHub App credentials are available
    has_github_app_credentials = GITHUB_APP_ID and GITHUB_APP_PRIVATE_KEY
    
    # Use existing token if GitHub App credentials are not available
    existing_token = user_data.get('gitHubAppToken', {}).get('token')
    if not has_github_app_credentials:
        logger.info("GitHub App credentials not found in environment variables or apiKeys. Using existing token.")
        if not existing_token:
            return {
                'statusCode': 500,
                'body': json.dumps({
                    'success': False,
                    'error': 'GitHub App credentials not available and no existing token found.'
                })
            }
        github_app_token = existing_token
    else:
        try:
            # Refresh GitHub App token
            new_token_data = refresh_github_app_token(installation_id)

            # Update the token in DynamoDB (but continue even if this fails)
            try:
                update_user_tokens(cognito_user_id, new_token_data)
            except Exception as update_error:
                logger.warning(f"Could not update token in DynamoDB: {str(update_error)}")

            # Use the new token for GitHub API access
            github_app_token = new_token_data['token']
        except Exception as e:
            logger.error(f"Failed to refresh GitHub App token: {str(e)}")

            # Fall back to the existing token if available
            if not existing_token:
                return {
                    'statusCode': 500,
                    'body': json.dumps({
                        'success': False,
                        'error': f'Failed to refresh GitHub App token and no existing token available: {str(e)}'
                    })
                }

            logger.warning("Using existing GitHub App token as fallback")
            github_app_token = existing_token

    # Process the repository using the GitHub API with the appropriate processor
    logger.info(f"Processing {language.upper()} GitHub repository: {repository}, branch: {branch} using GitHub App token")
    try:
        # Choose the appropriate processor based on the language parameter
        if language == 'python':
            processor = GitHubRepoProcessor(
                github_repo=repository,
                github_token=github_app_token,
                neo4j_uri=os.environ.get('NEO4J_URI'),
                neo4j_user=os.environ.get('NEO4J_USER'),
                neo4j_password=os.environ.get('NEO4J_PASSWORD'),
                branch=branch,
                clear_existing=clear_existing
            )
        else:  # javascript/typescript
            processor = GitHubJsRepoProcessor(
                github_repo=repository,
                github_token=github_app_token,
                neo4j_uri=os.environ.get('NEO4J_URI'),
                neo4j_user=os.environ.get('NEO4J_USER'),
                neo4j_password=os.environ.get('NEO4J_PASSWORD'),
                branch=branch,
                clear_existing=clear_existing,
                max_workers=max_workers,
                debug_imports=debug_imports,
                skip_common_exclusions=skip_common_exclusions,
                parser=parser
            )

        try:
            result_obj = processor.process()
        except Exception as github_error:
            # Check if it's a 404 error (repository not found)
            error_msg = str(github_error)
            if "404" in error_msg:
                logger.error(f"GitHub repository not found: {repository}")
                return {
                    'statusCode': 404,
                    'body': json.dumps({
                        'success': False,
                        'error': f"GitHub repository not found: {repository}. Please check that the repository exists and you have access to it."
                    })
                }
            else:
                # Re-raise for the outer exception handler
                raise
        
        # Convert result object to dictionary - ensure we have a proper dictionary
        result = {
            'success': False,
            'symbols_indexed': 0,
            'execution_time_seconds': 0,
            'error': '',
            'validation': {}
        }
        
        # Handle both dictionary and object return types
        if isinstance(result_obj, dict):
            # If result_obj is a dictionary, directly copy relevant keys
            result['success'] = result_obj.get('success', False)
            result['symbols_indexed'] = result_obj.get('symbols_indexed', 0)
            result['execution_time_seconds'] = result_obj.get('execution_time_seconds', 0)
            result['error'] = result_obj.get('error', '')
            if 'validation' in result_obj and result_obj['validation'] is not None:
                result['validation'] = result_obj['validation']
        else:
            # Copy attributes from result_obj to dictionary safely as in original code
            if hasattr(result_obj, 'success'):
                result['success'] = result_obj.success
                
            if hasattr(result_obj, 'symbols_indexed'):
                result['symbols_indexed'] = result_obj.symbols_indexed
                
            if hasattr(result_obj, 'execution_time_seconds'):
                result['execution_time_seconds'] = result_obj.execution_time_seconds
                
            if hasattr(result_obj, 'error'):
                result['error'] = result_obj.error
                
            if hasattr(result_obj, 'validation') and result_obj.validation is not None:
                result['validation'] = result_obj.validation
        
        # Add Lambda execution info
        end_time = time.time()
        execution_time = end_time - start_time
        result['lambda_execution_time'] = execution_time
        result['language'] = language

        if context:
            result['lambda_request_id'] = context.aws_request_id
            result['lambda_remaining_time_ms'] = context.get_remaining_time_in_millis()

        # ----- Trigger Fargate Task (asynchronous) -----
        ecs_client = boto3.client('ecs')
        try:
            # Create initial documentation status record in DynamoDB
            try:
                # Get necessary info for status record
                status_table = dynamodb.Table("docsWorkflowStatus")
                
                # Verify cognito_user_id exists and is not empty
                if not cognito_user_id or not isinstance(cognito_user_id, str) or cognito_user_id.strip() == '':
                    logger.error("Missing or invalid cognito_user_id - cannot create status record")
                    raise ValueError("Missing or invalid cognito_user_id")
                
                # Ensure cognito_user_id is a valid string
                cognito_user_id = cognito_user_id.strip()
                if not cognito_user_id:
                    logger.error("Empty cognito_user_id after stripping - cannot create status record")
                    raise ValueError("Empty cognito_user_id")
                
                # Count total repo files for tracking progress
                total_files = 0
                try:
                    with GraphDatabase.driver(os.environ.get('NEO4J_URI'), 
                                            auth=(os.environ.get('NEO4J_USER'), 
                                                    os.environ.get('NEO4J_PASSWORD'))) as driver:
                        with driver.session() as session:
                            neo4j_result = session.run("MATCH (m:MODULE) WHERE m.file_path IS NOT NULL RETURN count(m) AS count")
                            record = neo4j_result.single()
                            if record:
                                total_files = record["count"]
                except Exception as neo4j_error:
                    logger.error(f"Error counting files in Neo4j: {str(neo4j_error)}")
                    # Continue with total_files = 0
                
                # Create initial status record in DynamoDB
                status_table.put_item(
                    Item={
                        'COGNITO_USER_ID': cognito_user_id,
                        'docGenJobStatus': 'PROCESSING',
                        'repoName': repo_name,
                        'repoOwner': repo_owner,
                        'teamId': '',
                        'ownerType': '',
                        'filewiseStatus': 'PENDING',
                        'overallDocsStatus': 'PENDING',
                        'topicAndSubtopicStatus': 'PENDING',
                        'zipSaved': 'PENDING',
                        'totalRepoFileCount': total_files,
                        'targetFilewiseDocGenFileCount': 0,
                        'generatedFilewiseFileCount': 0,
                        'error': result.get('error', ''),  # Get error from result
                        'createdAt': datetime.utcnow().isoformat() + 'Z',
                        'updatedAt': datetime.utcnow().isoformat() + 'Z'
                    }
                )
                logger.info(f"Created initial documentation status record with all workflow statuses for cognito_user_id: {cognito_user_id}")
                
                # Validate cognito_user_id again before passing to Fargate
                if not cognito_user_id or cognito_user_id.strip() == '':
                    logger.warning("Cannot pass empty cognito_user_id to Fargate task")
                    cognito_user_id_value = ""  # Use empty string as fallback
                else:
                    cognito_user_id_value = cognito_user_id
                
                # Pass timestamp to Fargate task for status updates
                env_vars = [
                    {'name': 'COGNITO_USER_ID', 'value': cognito_user_id_value},
                    {'name': 'REPO_NAME', 'value': repo_name or ""},
                    {'name': 'REPO_OWNER', 'value': repo_owner or ""},
                    {'name': 'REPO_DESCRIPTION', 'value': repo_description or ""},
                    {'name': 'LANGUAGE', 'value': language or ""},
                    {'name': 'BRANCH', 'value': branch or ""},
                    {'name': 'PROVIDER', 'value': provider or ""},
                    {'name': 'NEO4J_URI', 'value': os.getenv("NEO4J_URI", "")},
                    {'name': 'NEO4J_USER', 'value': os.getenv("NEO4J_USER", "")},
                    {'name': 'NEO4J_PASSWORD', 'value': os.getenv("NEO4J_PASSWORD", "")},
                    {'name': 'OPENAI_API_KEY', 'value': os.getenv("OPENAI_API_KEY", "")},
                    {'name': 'ANTHROPIC_API_KEY', 'value': os.getenv("ANTHROPIC_API_KEY", "")},
                    {'name': 'GOOGLE_API_KEY', 'value': os.getenv("GOOGLE_API_KEY", "")},
                    {'name': 'PINECONE_API_KEY', 'value': os.getenv("PINECONE_API_KEY", "")},
                    {'name': 'PINECONE_ENV', 'value': os.getenv("PINECONE_ENV", "")},
                    {'name': 'PINECONE_INDEX', 'value': os.getenv("PINECONE_INDEX", "")},
                    {'name': 'S3_BUCKET_NAME', 'value': os.getenv("S3_BUCKET_NAME", "")},
                    {'name': 'DRY_RUN', 'value': os.getenv("DRY_RUN", "false")}
                ]
                
                # Log the status information for debugging
                logger.info(f"Created DynamoDB record with COGNITO_USER_ID={cognito_user_id}")
            except Exception as status_error:
                logger.error(f"Error creating documentation status record: {status_error}", exc_info=True)
                
                # Validate cognito_user_id for error case as well
                if not cognito_user_id or not isinstance(cognito_user_id, str) or cognito_user_id.strip() == '':
                    cognito_user_id_value = ""  # Use empty string as fallback
                else:
                    cognito_user_id_value = cognito_user_id
                    
                env_vars = [
                    {'name': 'COGNITO_USER_ID', 'value': cognito_user_id_value}, 
                    {'name': 'REPO_NAME', 'value': repo_name or ""},
                    {'name': 'REPO_OWNER', 'value': repo_owner or ""},
                    {'name': 'REPO_DESCRIPTION', 'value': repo_description or ""},
                    {'name': 'LANGUAGE', 'value': language or ""},
                    {'name': 'PROVIDER', 'value': provider or ""},
                    {'name': 'NEO4J_URI', 'value': os.getenv("NEO4J_URI", "")},
                    {'name': 'NEO4J_USER', 'value': os.getenv("NEO4J_USER", "")},
                    {'name': 'NEO4J_PASSWORD', 'value': os.getenv("NEO4J_PASSWORD", "")},
                    {'name': 'OPENAI_API_KEY', 'value': os.getenv("OPENAI_API_KEY", "")},
                    {'name': 'ANTHROPIC_API_KEY', 'value': os.getenv("ANTHROPIC_API_KEY", "")},
                    {'name': 'GOOGLE_API_KEY', 'value': os.getenv("GOOGLE_API_KEY", "")},
                    {'name': 'PINECONE_API_KEY', 'value': os.getenv("PINECONE_API_KEY", "")},
                    {'name': 'PINECONE_ENV', 'value': os.getenv("PINECONE_ENV", "")},
                    {'name': 'PINECONE_INDEX', 'value': os.getenv("PINECONE_INDEX", "")},
                    {'name': 'S3_BUCKET_NAME', 'value': os.getenv("S3_BUCKET_NAME", "")},
                ]
            
            # Check if knowledge graph generation was successful before triggering next task
            if not result.get('success', False):
                logger.error("Knowledge graph generation failed. Not triggering filewise documentation Fargate task.")
                
                # Update status to FAILED
                if status_table and cognito_user_id:
                    try:
                        status_table.update_item(
                            Key={'COGNITO_USER_ID': cognito_user_id},
                            UpdateExpression="SET docGenJobStatus = :status, #error_field = :error, updatedAt = :updatedAt",
                            ExpressionAttributeValues={
                                ':status': 'FAILED',
                                ':error': result.get('error', 'Knowledge graph generation failed'),
                                ':updatedAt': datetime.utcnow().isoformat() + 'Z'
                            },
                            ExpressionAttributeNames={
                                '#error_field': 'error'
                            }
                        )
                        logger.info(f"Updated status to FAILED for COGNITO_USER_ID={cognito_user_id}")
                    except Exception as update_error:
                        logger.error(f"Error updating status to FAILED: {update_error}")
                
                return {
                    'statusCode': 500,
                    'repository': repository,
                    'branch': branch,
                    'language': language,
                    'success': False,
                    'error': result.get('error', 'Knowledge graph generation failed')
                }
            
            # Delete any existing documentation for this user from S3. Now trigger the overall workflow Fargate task directly instead of the filewise documentation Fargate task
            delete_existing_documentation(cognito_user_id)
            
            # Continue with existing Fargate task trigger
            ecs_client.run_task(
                cluster_name = 'overall_workflow_cluster',
                #cluster='devrox-codegraph-cluster',
                launchType='FARGATE',
                taskDefinition='overall_workflow:7',
                #taskDefinition='devrox-codegraph:7',
                count=1,
                overrides={
                    'containerOverrides': [
                        {
                            'name': 'devrox-container',
                            'environment': env_vars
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

        # Javascript-specific validation results if applicable
        if language == 'javascript' and 'validation' in result:
            return {
                'statusCode': 200 if result.get('success', False) else 500,
                'repository': repository,
                'branch': branch,
                'language': language,
                'success': result.get('success', False),
                'symbols_indexed': result.get('symbols_indexed', 0),
                'execution_time': result.get('execution_time_seconds', 0),
                'validation': result.get('validation', {}),
                'error': result.get('error', '')
            }
        else:
            return {
                'statusCode': 200 if result.get('success', False) else 500,
                'repository': repository,
                'branch': branch,
                'language': language,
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
            'language': language,
            'success': False,
            'error': str(e)
        }