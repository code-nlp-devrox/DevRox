# Lambda Function Intelligent Routing Guide

## Overview

The enhanced Lambda function now intelligently routes queries to three different handlers based on the query type:
1. **General Queries** - Handled by small LLM with guidance about bot capabilities
2. **Codebase Queries** - Handled by Reflection Bot for code analysis
3. **PRD Generation** - Handled by PRD Generator Workflow for task documentation

## Query Classification

The system uses an LLM-based classifier to categorize incoming queries:

### 1. PRD Generation Queries
Detected when users ask to:
- Generate PRD, product requirements document
- Create task documentation or implementation tasks
- Document a feature or project
- Break down requirements into tasks
- Create implementation plans

**Keywords**: "generate PRD", "create PRD", "task documentation", "document tasks", "implementation plan", "feature documentation", "create requirements", "break down into tasks"

**Example queries**:
- "Generate a PRD for adding OAuth authentication"
- "Create task documentation for a real-time chat feature"
- "I need to implement user notifications. Can you create a PRD?"
- "Break down the requirements for a file upload system"

### 2. Codebase Queries
Detected when users ask about:
- Existing code, functions, or files
- How something is implemented
- Code structure or architecture
- Searching for code patterns
- Understanding existing functionality

**Example queries**:
- "How does the authentication system work?"
- "Show me the implementation of the user service"
- "What files handle database connections?"
- "Find all uses of the Redis cache"

### 3. General Queries
Everything else, including:
- General programming questions
- Non-code related topics
- Casual conversation
- Questions about the bot itself

**Example queries**:
- "What's the weather today?"
- "Explain Python decorators"
- "Hello, how are you?"
- "What can you do?"

## Response Handling

### PRD Generation Response
When a PRD is requested:
1. Extracts project name and description from the query
2. Runs the comprehensive PRD generator with 2 analyst personas
3. Returns a formatted response with the complete PRD
4. Includes all sections: Executive Summary, Requirements, User Stories, Tasks, etc.

**Response format**:
```markdown
# PRD Generated Successfully! 📋

**Project Name:** [Extracted Name]

I've generated a comprehensive Product Requirements Document...

📄 **Generated PRD:**

---

[Full PRD Content]
```

### Codebase Query Response
When asking about code:
1. Uses Reflection Bot with multi-modal search (BM25, Vector, Cypher)
2. Searches through code, documentation, and knowledge graph
3. Returns relevant code snippets and explanations
4. Maintains conversation context for follow-up questions

### General Query Response
For non-technical queries:
1. Provides a helpful response using small LLM
2. Reminds users about the bot's primary capabilities
3. Suggests how to use PRD generation or codebase search

**Response includes reminder**:
```
[Answer to query]

Note: This bot specializes in:
1. Generating Product Requirements Documents (PRDs) and task documentation
2. Answering questions about existing code in the codebase
```

## DynamoDB Storage

The Lambda function now stores additional metadata:
- `query_type`: Classification result ('prd', 'codebase', or 'general')
- This enables analytics on usage patterns

## Error Handling

### PRD Generation Errors
- If PRD generation fails, returns user-friendly error message
- Suggests clarifying project description
- Logs detailed error for debugging

### Classification Errors
- Defaults to 'codebase' type if classification fails
- Ensures queries are still processed

### General Errors
- All errors are logged with full stack traces
- DynamoDB is updated with error status
- User receives informative error messages

## Usage Examples

### Example 1: PRD Generation
**User**: "I need to build a notification system that sends emails and push notifications. Can you create a PRD?"

**System**:
1. Classifies as 'prd'
2. Extracts: 
   - Project: "Notification System"
   - Description: "System that sends emails and push notifications"
3. Generates comprehensive PRD with tasks
4. Returns formatted PRD document

### Example 2: Codebase Query
**User**: "How does the user authentication work in this codebase?"

**System**:
1. Classifies as 'codebase'
2. Uses Reflection Bot to search
3. Finds relevant auth files and functions
4. Returns code snippets and explanation

### Example 3: General Query
**User**: "What's the difference between REST and GraphQL?"

**System**:
1. Classifies as 'general'
2. Provides explanation using small LLM
3. Adds reminder about PRD/codebase capabilities

## Configuration

The system uses environment variables:
- `PROVIDER`: LLM provider (anthropic/openai/google)
- Neo4j and Pinecone credentials for codebase search
- DynamoDB configuration for result storage

## Performance Considerations

- **PRD Generation**: 2-5 minutes (runs comprehensive interviews)
- **Codebase Queries**: 10-30 seconds (parallel search engines)
- **General Queries**: 2-5 seconds (simple LLM call)

## Best Practices

1. **For PRD Generation**:
   - Provide clear project descriptions
   - Mention constraints and requirements
   - Specify integration points

2. **For Codebase Queries**:
   - Be specific about what you're looking for
   - Reference file names or function names if known
   - Ask follow-up questions for clarity

3. **For Better Classification**:
   - Use clear keywords when requesting PRDs
   - Mention "code" or "implementation" for codebase queries
   - The classifier errs on the side of 'codebase' when uncertain 