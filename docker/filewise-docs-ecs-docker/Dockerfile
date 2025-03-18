# docker build -t devrox-codegraph -f docker/filewise-docs-ecs-docker/Dockerfile .

FROM python:3.9-slim

# 1) Choose your working directory
WORKDIR /app/DevRox

# 2) Copy in requirements.txt
COPY codegraph/filewise_documentation/requirements.txt ./requirements.txt

# 3) Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 4) Copy the entire DevRox project into the container
COPY . .

# 5) Environment variables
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
ENV PINECONE_INDEX="codegraph-code"
ENV COGNITO_USER_ID=""
ENV REPO_NAME=""
ENV REPO_OWNER=""

# 6) Run the workflow via module path
CMD ["python", "-m", "codegraph.filewise_documentation.filewise_documentation_workflow"]
