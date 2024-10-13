# Use the AWS Lambda Python 3.8 base image
FROM public.ecr.aws/lambda/python:3.8

# Install system dependencies (if any)
RUN yum install -y git

# Set the working directory inside the container
WORKDIR ${LAMBDA_TASK_ROOT}

# Copy your application code into the container
COPY . ${LAMBDA_TASK_ROOT}

# Install the necessary dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Command for Lambda to execute your function
CMD ["app.handler"]
