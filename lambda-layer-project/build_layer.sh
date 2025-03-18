#!/bin/bash
# Script to create a Lambda layer using Docker with the correct structure

# Exit on any error
set -e

echo "=== Creating Lambda Layer using Docker ==="

# Check if requirements.txt exists, create it if not
if [ ! -f "requirements.txt" ]; then
  echo "Creating requirements.txt..."
  cat > requirements.txt << EOL
PyGithub>=1.55
GitPython>=3.1.14
langchain-anthropic==0.3.5
langchain-core>=0.3.33,<0.4.0
python-dotenv==1.0.0
pydantic>=2.7.4,<3.0.0
pydantic_core
neo4j
pinecone-client
openai
langgraph
boto3
requests
EOL
fi

# Create/update the Dockerfile with the correct zip structure
echo "Creating/updating Dockerfile..."
cat > Dockerfile << EOL
FROM python:3.12-slim

# Install zip utility
RUN apt-get update && apt-get install -y zip

# Set working directory
WORKDIR /var/task

# Copy requirements file
COPY requirements.txt .

# Create the correct Lambda layer directory structure
RUN mkdir -p python/lib/python3.12/site-packages/

# Install Python dependencies
RUN pip install --upgrade pip && \\
    pip install -r requirements.txt -t python/lib/python3.12/site-packages/

# Create the zip file with python folder at root
RUN cd /var/task && \\
    zip -r lambda_layer.zip python/

# Default command
CMD echo "Lambda layer created successfully"
EOL

# Remove any existing container
if docker ps -a --format '{{.Names}}' | grep -q "^lambda-layer-container$"; then
  echo "Found existing container. Removing it..."
  docker rm lambda-layer-container
fi

# Build Docker image
echo "=== Building Docker image ==="
docker build -t lambda-layer-builder .

# Run container
echo "=== Creating layer ==="
docker run --name lambda-layer-container lambda-layer-builder

# Extract zip
echo "=== Extracting layer zip ==="
docker cp lambda-layer-container:/var/task/lambda_layer.zip ./

# Clean up
echo "=== Cleaning up container ==="
docker rm lambda-layer-container

echo "=== Layer created successfully ==="
echo "Your Lambda layer is at: $(pwd)/lambda_layer.zip"
echo "Size: $(du -h lambda_layer.zip | cut -f1)"

echo "=== Verifying layer structure ==="
echo "Checking for the 'python' folder at the root of the zip file..."
unzip -l lambda_layer.zip | grep -E "^[[:space:]]+[0-9]+[[:space:]]+[0-9]{2}-[0-9]{2}-[0-9]{2}[[:space:]]+[0-9]{2}:[0-9]{2}[[:space:]]+python/" || echo "ERROR: 'python' folder not found at root level!"

echo -e "\n=== Next Steps ==="
echo "1. Upload this lambda_layer.zip to AWS Lambda as a layer"
echo "2. Ensure your Lambda function uses the Python 3.12 runtime"
echo "3. Use git_initializer.py in your Lambda function code"
echo "4. Make sure to call initialize_git() before any GitPython imports"