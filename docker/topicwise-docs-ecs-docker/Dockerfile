# docker build -t topicwise_documentation -f docker/topicwise-docs-ecs-docker/Dockerfile .

FROM python:3.9-slim

# 1) Choose your working directory
WORKDIR /app/DevRox

# 2) Copy in requirements.txt
COPY codegraph/filewise_documentation/requirements.txt ./requirements.txt

# 3) Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 4) Copy the entire DevRox project into the container
COPY . .

# 5) Run the workflow via module path
CMD ["python", "-m", "codegraph.hi_docs.topicwise_documentation_workflow"]
