import json
import logging
import os
import boto3
from .hi_docs_workflow import DocumentationWorkflow

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def lambda_handler(event, context):
    """
    AWS Lambda handler for running the DocumentationWorkflow.
    """
    os.environ["COGNITO_USER_ID"] = event.get('cognito_user_id')
    os.environ["REPO_NAME"] = event.get('repo_name')
    os.environ["REPO_OWNER"] = event.get('repo_owner')
    repo_description = event.get('repo_description')

    logger.info("Starting DocumentationWorkflow Lambda execution.")
    workflow = DocumentationWorkflow(repo_description = repo_description)
    try:
        final_state = workflow.run()
        final_summary_text = final_state.get("final_summary", "No summary generated.")
        logger.info("Final Aggregated Summary: %s", final_summary_text)

        # ----- Trigger Fargate Task (asynchronous) -----
        ecs_client = boto3.client('ecs')
        try:
            # Trigger the task without needing to capture its output
            ecs_client.run_task(
                cluster='topicwise-documentation-cluster',
                launchType='FARGATE',
                taskDefinition='topicwise_documentation:1',
                count=1,
                overrides={
                    'containerOverrides': [
                        {
                            'name': 'topicwise_documentation',
                            'environment': [
                                {'name': 'COGNITO_USER_ID', 'value': event.get('cognito_user_id')},
                                {'name': 'REPO_NAME', 'value': event.get('repo_name')},
                                {'name': 'REPO_OWNER', 'value': event.get('repo_owner')}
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

        return {
            "statusCode": 200,
            "body": json.dumps({
                "summary": final_summary_text
            })
        }
    except Exception as e:
        logger.error("Error executing DocumentationWorkflow: %s", e, exc_info=True)
        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": str(e)
            })
        }
    finally:
        workflow.close()
