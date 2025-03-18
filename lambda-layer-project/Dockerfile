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
RUN pip install --upgrade pip && \
    pip install -r requirements.txt -t python/lib/python3.12/site-packages/

# Create the zip file with python folder at root
RUN cd /var/task && \
    zip -r lambda_layer.zip python/

# Default command
CMD echo "Lambda layer created successfully"
