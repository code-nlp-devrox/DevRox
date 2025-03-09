import json
import logging
from .hi_docs_workflow import DocumentationWorkflow

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def lambda_handler(event, context):
    """
    AWS Lambda handler for running the DocumentationWorkflow.
    """
    logger.info("Starting DocumentationWorkflow Lambda execution.")
    workflow = DocumentationWorkflow()
    try:
        final_state = workflow.run()
        final_summary_text = final_state.get("final_summary", "No summary generated.")
        logger.info("Final Aggregated Summary: %s", final_summary_text)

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
