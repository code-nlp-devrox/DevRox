FROM python:3.12-slim

# Install zip utility and Node.js
RUN apt-get update && apt-get install -y zip curl
RUN curl -fsSL https://deb.nodesource.com/setup_18.x | bash - && \
    apt-get install -y nodejs

# Set working directory
WORKDIR /var/task

# Copy requirements file
COPY requirements.txt .

# Create the correct Lambda layer directory structure
RUN mkdir -p python/lib/python3.12/site-packages/

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install -r requirements.txt -t python/lib/python3.12/site-packages/

# Install TypeScript for JS/TS parsing
RUN npm install -g typescript@4.9.5

# Create bin directory for executables and copy Node.js binaries
RUN mkdir -p bin/
RUN cp $(which node) bin/
RUN cp $(which npm) bin/
RUN cp $(which npx) bin/

# Create the zip file with both python folder and binaries at root
RUN cd /var/task && \
    zip -r lambda_layer.zip python/ bin/

# Default command
CMD echo "Lambda layer created successfully"
