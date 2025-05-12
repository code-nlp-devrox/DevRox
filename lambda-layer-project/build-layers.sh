#!/bin/bash

# Build and extract Python dependencies layer
echo "Building Python dependencies layer..."
docker build -t python-deps-layer -f Dockerfile.python .
docker run --name python-deps-container python-deps-layer
docker cp python-deps-container:/var/task/python_dependencies_layer.zip ./python_dependencies_layer.zip
docker rm python-deps-container
echo "Python dependencies layer created: python_dependencies_layer.zip"

# Build and extract Node.js runtime layer
echo "Building Node.js runtime layer..."
docker build -t nodejs-runtime-layer -f Dockerfile.nodejs .
docker run --name nodejs-runtime-container nodejs-runtime-layer
docker cp nodejs-runtime-container:/var/task/nodejs_runtime_layer.zip ./nodejs_runtime_layer.zip
docker rm nodejs-runtime-container
echo "Node.js runtime layer created: nodejs_runtime_layer.zip"

echo "Both layers have been created successfully."
echo "Use the following commands to upload them to AWS Lambda:"
echo
echo "aws lambda publish-layer-version \\"
echo "    --layer-name python-dependencies \\"
echo "    --zip-file fileb://python_dependencies_layer.zip \\"
echo "    --compatible-runtimes python3.12"
echo
echo "aws lambda publish-layer-version \\"
echo "    --layer-name nodejs-runtime \\"
echo "    --zip-file fileb://nodejs_runtime_layer.zip \\"
echo "    --compatible-runtimes python3.12"
echo
echo "Then update your Lambda function to use both layers." 