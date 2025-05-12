#!/bin/bash
set -e  # Exit on any error

echo "=== Building Lambda Layers ==="

# Clean up any existing artifacts
echo "=== Cleaning up previous builds... ==="
rm -f nodejs_runtime_layer.zip python_dependencies_layer.zip
docker system prune -f >/dev/null 2>&1 || true

# Build and extract Python dependencies layer
echo "=== Building Python dependencies layer... ==="
docker build -t python-deps-layer -f Dockerfile.python .
docker run --name python-deps-container python-deps-layer
docker cp python-deps-container:/var/task/python_dependencies_layer.zip ./python_dependencies_layer.zip
docker rm python-deps-container
echo "✓ Python dependencies layer created: python_dependencies_layer.zip ($(du -h python_dependencies_layer.zip | cut -f1))"

# Build and extract Node.js runtime layer
echo "=== Building Node.js runtime layer with TypeScript... ==="
docker build -t nodejs-runtime-layer -f Dockerfile.nodejs .
docker run --name nodejs-runtime-container nodejs-runtime-layer
docker cp nodejs-runtime-container:/var/task/nodejs_runtime_layer.zip ./nodejs_runtime_layer.zip
docker rm nodejs-runtime-container
echo "✓ Node.js runtime layer created: nodejs_runtime_layer.zip ($(du -h nodejs_runtime_layer.zip | cut -f1))"

# Check the content of the Node.js layer
echo "=== Inspecting Node.js layer content... ==="
mkdir -p temp_extract
unzip -q nodejs_runtime_layer.zip -d temp_extract
echo "Structure of the Node.js layer (this should NOT show 'opt/bin'):"
find temp_extract -type d | sort
echo

echo "Checking for Node.js binary:"
if [ -f "temp_extract/bin/node" ]; then
    echo "✓ CORRECT: Node binary found at 'bin/node' (will be /opt/bin/node in Lambda)"
    ls -la temp_extract/bin/node
else
    echo "✗ ERROR: Node binary not found at correct location!"
    echo "Available files:"
    find temp_extract -name node -type f
fi
echo

echo "Checking for TypeScript installation:"
if [ -d "temp_extract/node_modules/typescript" ]; then
    echo "✓ CORRECT: TypeScript found at 'node_modules/typescript' (will be /opt/node_modules/typescript in Lambda)"
    ls -la temp_extract/node_modules/typescript | head -5
else
    echo "✗ ERROR: TypeScript not found at correct location!"
    echo "Available node_modules:"
    ls -la temp_extract/node_modules || echo "No node_modules directory found"
fi
echo

# Clean up
rm -rf temp_extract

echo "=== Verifying test Lambda function... ==="
if [ -f "test_layer.py" ]; then
    echo "✓ Test Lambda function exists"
else
    echo "✗ WARNING: test_layer.py not found. This file is used to test the layer in AWS Lambda."
fi
echo

echo "=== Both layers have been created successfully. ==="
echo "=== Use the following commands to upload them to AWS Lambda: ==="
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
echo "=== Then update your Lambda function to use both layers. ==="
echo
echo "=== To test the layer, deploy the test_layer.py function and attach both layers to it. ===" 