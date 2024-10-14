# AI-Driven Code Analysis Chatbot

This project is an AI-powered chatbot that helps you analyze and understand code from a GitHub repository using OpenAI's ChatGPT API. It uses Docker to containerize the application and deploys it on AWS Lambda using Amazon ECR.

## Prerequisites

Before you begin, ensure you have the following:

- Docker installed on your local machine.
- AWS CLI configured with your credentials.
- An Amazon ECR repository created.
- An AWS Lambda function set up to use the Docker image.
- A valid OpenAI API key.

## How to run locally (have to run 1 & 2 before docker)

### 1. Clone the GitHub Repository
```bash
python clone_repo.py
```

### 2. Process the Code and Create Embeddings
```bash
python embeddings.py
```

### 3. Run the Streamlit App
```bash
streamlit run app.py
```

## Docker Commands

### 1. Build the Docker Image

Build the Docker image from the `Dockerfile` in your project directory:

```bash
docker build -t code-analysis-chatbot .
```

### 2. Tag the Docker Image

```bash
docker tag code-analysis-chatbot:latest <aws_account_id>.dkr.ecr.<region>.amazonaws.com/<repository_name>:latest
```
Example
```bash
docker tag code-analysis-chatbot:latest 211125574503.dkr.ecr.us-east-2.amazonaws.com/code-analysis-chatbot:latest
```

### 3. Login to ECR

```bash
aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <aws_account_id>.dkr.ecr.<region>.amazonaws.com
```
Example
```bash
aws ecr get-login-password --region us-east-2 | docker login --username AWS --password-stdin 211125574503.dkr.ecr.us-east-2.amazonaws.com
```

### 4. Push the Docker Image to ECR

```bash
docker push <aws_account_id>.dkr.ecr.<region>.amazonaws.com/<repository_name>:latest
```
Example

```bash
docker push 211125574503.dkr.ecr.us-east-2.amazonaws.com/code-analysis-chatbot:latest
```

## Test in Lambda Console
```bash
{
  "version": "2.0",
  "routeKey": "POST /ask",
  "rawPath": "/ask",
  "rawQueryString": "",
  "headers": {
    "Content-Type": "application/json",
    "Authorization": "Bearer sample_token",
    "X-Forwarded-For": "127.0.0.1",
    "User-Agent": "Custom User Agent String",
    "Accept": "application/json"
  },
  "requestContext": {
    "accountId": "123456789012",
    "apiId": "api-id",
    "domainName": "api-id.execute-api.us-east-2.amazonaws.com",
    "domainPrefix": "api-id",
    "http": {
      "method": "POST",
      "path": "/ask",
      "protocol": "HTTP/1.1",
      "sourceIp": "127.0.0.1",
      "userAgent": "Custom User Agent String"
    },
    "requestId": "id",
    "routeKey": "POST /ask",
    "stage": "prod",
    "time": "12/Mar/2023:19:03:58 +0000",
    "timeEpoch": 1678653838000
  },
  "body": "{\"question\": \"How does quicksort work?\"}",
  "isBase64Encoded": false
}
```
```bash
{
  "resource": "/ask",
  "path": "/ask",
  "httpMethod": "POST",
  "headers": {
    "Content-Type": "application/json"
  },
  "queryStringParameters": null,
  "pathParameters": null,
  "stageVariables": null,
  "requestContext": {
    "resourceId": "123456",
    "resourcePath": "/ask",
    "httpMethod": "POST",
    "extendedRequestId": "test-request-id",
    "requestTime": "15/Oct/2023:12:00:00 +0000",
    "path": "/prod/ask",
    "accountId": "123456789012",
    "protocol": "HTTP/1.1",
    "stage": "prod",
    "domainPrefix": "a6xwwet883",
    "requestTimeEpoch": 1634299200000,
    "requestId": "test-request-id",
    "identity": {
      "cognitoIdentityPoolId": null,
      "accountId": null,
      "cognitoIdentityId": null,
      "caller": null,
      "sourceIp": "127.0.0.1",
      "principalOrgId": null,
      "accessKey": null,
      "cognitoAuthenticationType": null,
      "cognitoAuthenticationProvider": null,
      "userArn": null,
      "userAgent": "curl/7.64.1",
      "user": null
    },
    "domainName": "a6xwwet883.execute-api.us-east-2.amazonaws.com",
    "apiId": "a6xwwet883"
  },
  "body": "{\"question\": \"How does quicksort work?\"}",
  "isBase64Encoded": false
}

```