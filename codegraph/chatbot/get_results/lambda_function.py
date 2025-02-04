import json
import boto3

# Initialize DynamoDB resource (ensure the region matches)
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table('ChatbotResults')


def lambda_handler(event, context):
    """
    Retrieve the stored chatbot response from DynamoDB using the jobId provided
    as a query string parameter.
    """
    # Extract jobId from query string parameters
    params = event.get('queryStringParameters', {})
    job_id = params.get('jobId') if params else None

    if not job_id:
        return {
            'statusCode': 400,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({'error': 'Missing jobId query parameter'})
        }

    try:
        result = table.get_item(Key={'jobId': job_id})
        item = result.get('Item')
        if not item:
            return {
                'statusCode': 404,
                'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
                'body': json.dumps({'error': 'Result not found'})
            }

        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps(item)
        }
    except Exception as e:
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({'error': str(e)})
        }
