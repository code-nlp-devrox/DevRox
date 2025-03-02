FROM python:3.9-slim

# Set working directory to match your project structure
WORKDIR /app/DevRox

# Copy requirements file
COPY codegraph/filewise_documentation/requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project structure (excluding virtual environment)
COPY . .

# Set environment variables (placeholders - will be overridden by ECS)
ENV NEO4J_URI=neo4j+ssc://c6bb245b.databases.neo4j.io
ENV NEO4J_USER=neo4j
ENV NEO4J_PASSWORD="placeholder"
ENV S3_BUCKET_NAME=devrox.ai
ENV S3_PREFIX=root/
ENV PYTHONPATH=/app/DevRox
ENV OPENAI_API_KEY="placeholder"
ENV LANGCHAIN_API_KEY="placeholder"
ENV LANGCHAIN_TRACING_V2="true"
ENV ANTHROPIC_API_KEY="placeholder"
ENV PINECONE_API_KEY="placeholder"
ENV PINECONE_ENV="us-east-1"
ENV PINECONE_INDEX="codegraph"

# Run the main orchestrator file with the exact path
CMD ["python", "-m", "codegraph.filewise_documentation.filewise_documentation_workflow"]