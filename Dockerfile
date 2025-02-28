FROM python:3.9-slim

# Set working directory to match your project structure
WORKDIR /app/DevRox

# Copy requirements file
COPY codegraph/filewise_documentation/requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project structure
COPY . .

# Set environment variables
ENV NEO4J_URI="neo4j+ssc://c6bb245b.databases.neo4j.io"
ENV NEO4J_USER="neo4j"
ENV NEO4J_PASSWORD="TWK7M-PZ0OglsrTZk_gLjTkYNoWfq29sF9nYvbt4fqo"
ENV S3_BUCKET_NAME="devrox.ai"
ENV S3_PREFIX="root"

# Run the main orchestrator file with the exact path
CMD ["python", "-m", "codegraph.filewise_documentation.filewise_documentation_workflow"]