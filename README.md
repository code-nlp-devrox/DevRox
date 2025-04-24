# DevRox Knowledge Graph and Documentation Pipeline

This repository contains the code for the DevRox knowledge graph generation and documentation pipeline. The pipeline is designed to analyze GitHub repositories, detect their primary language, generate a knowledge graph of the codebase, and create detailed documentation.

## Workflow Overview

The workflow consists of the following steps:

1. **Language Detection**: The `LanguageDetector` class analyzes a GitHub repository to determine its primary programming language.
2. **Knowledge Graph Generation**: Based on the detected language, the appropriate knowledge graph generator is triggered:
   - JavaScript/TypeScript: `github_js_kg.py`
   - Python: `github_knowledge_graph.py`
3. **Documentation Generation**:
   - **Filewise Documentation**: Generates documentation for individual files, clustered by semantic similarity.
   - **High-level Documentation**: Creates an overview of the entire repository (triggered by Lambda).
   - **Topicwise Documentation**: Organizes documentation by topics or features.

## Language Detection and Workflow Coordination

The `LanguageDetector` class in `language_detector.py` serves as the entry point for the entire workflow. It:
1. Detects the primary language using GitHub's API
2. Maps the detected language to broader categories (JavaScript/TypeScript or Python)
3. Stores the language information in S3 for later use
4. Triggers the appropriate knowledge graph generation process
5. Sets environment variables to pass language information to subsequent steps

Language information is made available to all subsequent workflow steps through:
- Environment variables (`PRIMARY_LANGUAGE`, `LANGUAGE_CATEGORY`)
- S3 storage (`language_info.json`)

## Running the Pipeline

```bash
python -m codegraph.kg_gen_workflow.language_detector --repo owner/repo_name --github_token YOUR_TOKEN
```

### Required Parameters
- `--repo`: GitHub repository in format `owner/repo_name`
- `--github_token`: GitHub API token

### Optional Parameters
- `--branch`: GitHub branch to analyze (default: 'main')
- `--clear`: Clear existing data for this repository
- `--neo4j_uri`: Neo4j URI (defaults to environment variable)
- `--neo4j_user`: Neo4j username (defaults to environment variable)
- `--neo4j_password`: Neo4j password (defaults to environment variable)

## Environment Variables

The following environment variables must be set:
- `NEO4J_URI`: URI for Neo4j database
- `NEO4J_USER`: Neo4j username
- `NEO4J_PASSWORD`: Neo4j password
- `S3_BUCKET_NAME`: S3 bucket for storing documentation and language information

## Architecture Diagram

```
┌─────────────────┐     ┌─────────────────────┐     ┌───────────────────────────┐
│                 │     │                     │     │                           │
│ LanguageDetector│────▶│ Knowledge Graph Gen │────▶│ Filewise Documentation    │
│                 │     │ (JS or Python)      │     │                           │
└─────────────────┘     └─────────────────────┘     └───────────────────────────┘
                                                                │
                                                                ▼
                                                     ┌───────────────────────────┐
                                                     │                           │
                                                     │ High-level Documentation  │
                                                     │ (Lambda Triggered)        │
                                                     │                           │
                                                     └───────────────────────────┘
                                                                │
                                                                ▼
                                                     ┌───────────────────────────┐
                                                     │                           │
                                                     │ Topicwise Documentation   │
                                                     │                           │
                                                     └───────────────────────────┘
```

## Documentation Storage

Documentation is stored in:
1. **Neo4j**: Each module node has a `documentation` property with the generated content
2. **S3**: Documentation files are stored as Markdown files preserving the repository structure 