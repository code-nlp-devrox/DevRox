## System Architecture

DevRox is architected as a layered, modular system:

- **Presentation Layer**: User interfaces (CLI, chatbot, API endpoints) for interacting with documentation, search, and Q&A.
- **Orchestration & Workflow Layer**: Automated pipelines for documentation generation, knowledge graph construction, and topic clustering.
- **Service Layer**: LLM-powered engines, search modules, and code analysis services.
- **Data Layer**: Knowledge graph (Neo4j), vector database (Pinecone), object storage (S3), and configuration management.

**Major Product Features & Codebase Mapping:**

| Product Feature                                 | Codebase Location(s)                                 |
|-------------------------------------------------|------------------------------------------------------|
| Automated Multi-Level Documentation             | `codegraph/hi_docs/`, `codegraph/filewise_documentation/`, `codegraph/hi_docs/topicwise_documentation_workflow.py` |
| Knowledge Graph Generation                      | `codegraph/kg_gen_workflow/github_kg/`               |
| Semantic Codebase Search & Summarization        | `codegraph/codegraph/text_to_cypher.py`, `codegraph/chatbot/src/bot/search_engines.py`, `codegraph/chatbot/src/bot/summarizer.py` |
| Codebase Clustering & Embedding Analysis        | `codegraph/codegraph/topological_order.py`, `codegraph/chatbot/vector_index.py` |
| Intelligent Codebase Chatbot & Query Agent      | `codegraph/chatbot/src/bot/reflection_bot.py`, `codegraph/chatbot/lambda_function.py` |
| System Configuration & Data Access Foundation   | `codegraph/codegraph/config.py`, `codegraph/hi_docs/retrieval_helpers.py` |
| Operational Quality Assurance                   | `codegraph/hi_docs/test_memory_usage.py`, `codegraph/hi_docs/test_driver_serialization.py` |
| Deployment, Infrastructure, & Observability     | `codegraph/codegraph/.env`, `codegraph/codegraph/utils/logger.py`, `docker/`, `.dockerignore` |
| Cross-Runtime Lambda Layer Packaging            | `lambda-layer-project/`                              |

### Mermaid Component Diagram

```mermaid
graph TD
  UI["User&nbsp;Interfaces<br/>(CLI, Chatbot, API)"]
  DocsGen[Documentation Workflows]
  KG[Knowledge Graph Generation]
  Search[Semantic Search & Summarization]
  Chatbot[Intelligent Query Agent]
  Clustering[Clustering & Embedding]
  Config[Config & Data Access]
  QA[Operational QA]
  Infra[Deployment & Observability]
  Lambda[Lambda Layer Packaging]
  Data[(Neo4j<br/>S3<br/>Pinecone<br/>DynamoDB)]

  UI --> Chatbot
  UI --> DocsGen
  Chatbot --> Search
  Chatbot --> DocsGen
  DocsGen --> KG
  DocsGen --> Clustering
  DocsGen --> Data
  KG --> Data
  Search --> Data
  Clustering --> Data
  DocsGen --> Data
  Config --> DocsGen
  Config --> KG
  Config --> Search
  Config --> Chatbot
  QA --> DocsGen
  Infra --> DocsGen
  Infra --> Chatbot
  Lambda --> Infra
```

---

## Codebase Navigation Guide

**Repository Layout:**

- `codegraph/` – Main application code
  - `hi_docs/` – High-level documentation workflows, clustering, helpers, tests
  - `filewise_documentation/` – File-level documentation orchestration
  - `kg_gen_workflow/` – Knowledge graph generation (Python & JS/TS)
  - `chatbot/` – Chatbot agent, search engines, summarizer, vector index
  - `codegraph/` (subdir) – Core config, topological analysis, utilities
- `docker/` – Dockerfiles for deployment
- `lambda-layer-project/` – Cross-runtime Lambda layer build/test scripts
- `.human/` – Human-readable documentation artifacts (see below)
- `.cursor/` – Coding tool/AI-optimized documentation artifacts

**Where to Find Generated Documentation:**

- **File-level docs:**  
  - Human-readable: `.human/rules/module/<module>.md`
  - Coding tool/AI: `.cursor/rules/module/<module>.mdc`
- **Component/topic-level docs:**  
  - `.human/rules/topic/<topic>.md`, `.cursor/rules/topic/<topic>.mdc`
- **High-level summaries:**  
  - `.human/README.md`, `.cursor/README.mdc`

**Tips for Navigating & Searching:**

- Use the **knowledge graph** (Neo4j) to trace dependencies and relationships.
- For a specific file or module, start with its `.human/rules/module/` doc, then follow referenced components.
- To understand a feature, locate its topic doc in `.human/rules/topic/`.
- Use the **search engines** (BM25, vector, Cypher) via the chatbot or CLI for semantic exploration.
- For code-level changes, consult the relevant workflow or engine in `codegraph/`.

**Common Tasks Table:**

| Task                                    | Where to Start / Key Files                                      |
|------------------------------------------|-----------------------------------------------------------------|
| Run file-level documentation             | [`filewise_documentation_workflow.py`](./codegraph/filewise_documentation/filewise_documentation_workflow.py) |
| Generate high-level docs                 | [`hi_docs_workflow.py`](./codegraph/hi_docs/hi_docs_workflow.py) |
| Add new LLM provider                     | [`config.py`](./codegraph/codegraph/config.py)                  |
| Debug chatbot answers                    | [`test_chatbot.py`](./codegraph/chatbot/test_chatbot.py)        |
| Update knowledge graph schema            | [`github_py_graph.py`](./codegraph/kg_gen_workflow/github_kg/github_py_graph.py), [`github_js_kg.py`](./codegraph/kg_gen_workflow/github_kg/github_js_kg.py) |
| Tune clustering/scoring                  | [`topological_order.py`](./codegraph/codegraph/topological_order.py) |
| Find generated docs for a module         | `.human/rules/module/<module>.md`                               |
| Run all tests                            | `pytest` in `codegraph/hi_docs/`                                |
| Build/deploy Docker image                | [`Dockerfile`](./docker/highlevel-docs-ecs-docker/Dockerfile)   |
| Validate Lambda layer                    | [`test_layer.py`](./lambda-layer-project/test_layer.py)         |

---

## Components & Sub-Components (Topics)

### 1. Automated Multi-Level Codebase Documentation

**Purpose:**  
Automates the generation of documentation at file, component, and topic levels using LLMs, clustering, and workflow orchestration. Produces both human- and machine-readable artifacts.

**Key APIs:**  
- Workflow orchestrators (`run()`, `main()`)
- LLM-powered summary/interview engines

**Files:**
- [`hi_docs_workflow.py`](./codegraph/hi_docs/hi_docs_workflow.py)
- [`filewise_documentation_workflow.py`](./codegraph/filewise_documentation/filewise_documentation_workflow.py)
- [`topicwise_documentation_workflow.py`](./codegraph/hi_docs/topicwise_documentation_workflow.py)
- [`storm_workflow.py`](./codegraph/codegraph/storm_workflow.py)
- [`test_storm.py`](./codegraph/codegraph/test_storm.py)

#### a. High-Level Documentation Generation
- Orchestrates codebase-wide summaries, relationships, and topic structures.
- Files: [`hi_docs_workflow.py`](./codegraph/hi_docs/hi_docs_workflow.py)

#### b. Filewise Documentation Generation
- Generates detailed docs for individual files, manages storage and workflow.
- Files: [`filewise_documentation_workflow.py`](./codegraph/filewise_documentation/filewise_documentation_workflow.py), [`storm_workflow.py`](./codegraph/codegraph/storm_workflow.py), [`test_storm.py`](./codegraph/codegraph/test_storm.py)

#### c. Topicwise Documentation Generation
- Produces docs for high-level topics/subtopics using LLM interviews.
- Files: [`topicwise_documentation_workflow.py`](./codegraph/hi_docs/topicwise_documentation_workflow.py)

#### d. Documentation Workflow Initialization & Orchestration
- Handles authentication, environment setup, and pipeline triggers.
- Files: [`lambda_function.py`](./codegraph/kg_gen_workflow/github_kg/lambda_function.py)

---

### 2. Knowledge Graph Generation for Codebases

**Purpose:**  
Extracts and constructs rich, language-aware knowledge graphs from Python and JS/TS repositories for analytics, documentation, and cross-language understanding.

**Files:**
- [`github_py_graph.py`](./codegraph/kg_gen_workflow/github_kg/github_py_graph.py)
- [`github_js_kg.py`](./codegraph/kg_gen_workflow/github_kg/github_js_kg.py)

#### a. Python Codebase Knowledge Graph Generation
- Extracts structure/dependencies from Python code and notebooks.
- Files: [`github_py_graph.py`](./codegraph/kg_gen_workflow/github_kg/github_py_graph.py)

#### b. JavaScript/TypeScript Codebase Knowledge Graph Generation
- Extracts structure/dependencies from JS/TS codebases.
- Files: [`github_js_kg.py`](./codegraph/kg_gen_workflow/github_kg/github_js_kg.py)

---

### 3. Semantic Codebase Search and Summarization

**Purpose:**  
Enables advanced, multi-modal search and summarization across code and docs using keyword, vector, and graph-based approaches.

**Files:**
- [`text_to_cypher.py`](./codegraph/codegraph/text_to_cypher.py)
- [`search_engines.py`](./codegraph/chatbot/src/bot/search_engines.py)
- [`summarizer.py`](./codegraph/chatbot/src/bot/summarizer.py)

#### a. Natural Language to Graph Query Translation
- Translates English queries to Cypher for knowledge graph search.
- Files: [`text_to_cypher.py`](./codegraph/codegraph/text_to_cypher.py)

#### b. Hybrid Code Search Engines
- Combines BM25, vector, and Cypher search for best results.
- Files: [`search_engines.py`](./codegraph/chatbot/src/bot/search_engines.py)

#### c. Contextual Search Result Summarization
- LLM-powered, query-specific summaries of search results.
- Files: [`summarizer.py`](./codegraph/chatbot/src/bot/summarizer.py)

---

### 4. Codebase Clustering and Embedding Analysis

**Purpose:**  
Performs vector embedding, scoring, and adaptive clustering to support semantic search, navigation, and documentation.

**Files:**
- [`topological_order.py`](./codegraph/codegraph/topological_order.py)
- [`vector_index.py`](./codegraph/chatbot/vector_index.py)

#### a. Code and Documentation Embedding & Indexing
- Generates and manages vector embeddings in Pinecone.
- Files: [`vector_index.py`](./codegraph/chatbot/vector_index.py)

#### b. File Relevance Scoring and Clustering
- Scores and clusters files for downstream features.
- Files: [`topological_order.py`](./codegraph/codegraph/topological_order.py)

---

### 5. Intelligent Codebase Chatbot and Query Agent

**Purpose:**  
Provides an LLM-powered chatbot that answers complex codebase questions by orchestrating multi-modal search, reasoning, and synthesis.

**Files:**
- [`reflection_bot.py`](./codegraph/chatbot/src/bot/reflection_bot.py)
- [`lambda_function.py`](./codegraph/chatbot/lambda_function.py)
- [`test_chatbot.py`](./codegraph/chatbot/test_chatbot.py)
- [`llm_example.py`](./llm_example.py)

#### a. ReflectionBot Agent and Orchestration
- Fuses search/LLM results for robust answers.
- Files: [`reflection_bot.py`](./codegraph/chatbot/src/bot/reflection_bot.py)

#### b. Chatbot Deployment and Testing Interfaces
- Serverless deployment, job tracking, CLI testing.
- Files: [`lambda_function.py`](./codegraph/chatbot/lambda_function.py), [`test_chatbot.py`](./codegraph/chatbot/test_chatbot.py)

#### c. LLM Usage Demonstration
- Example scripts for LLM instantiation and prompt engineering.
- Files: [`llm_example.py`](./llm_example.py)

---

### 6. System Configuration and Data Access Foundation

**Purpose:**  
Centralizes environment config, schema definitions, LLM instantiation, and data retrieval utilities.

**Files:**
- [`config.py`](./codegraph/codegraph/config.py)
- [`retrieval_helpers.py`](./codegraph/hi_docs/retrieval_helpers.py)

#### a. Centralized Configuration and LLM Management
- Manages env vars, schema, and LLM clients.
- Files: [`config.py`](./codegraph/codegraph/config.py)

#### b. Knowledge Graph Data Retrieval Utilities
- Functions for extracting data from Neo4j.
- Files: [`retrieval_helpers.py`](./codegraph/hi_docs/retrieval_helpers.py)

---

### 7. Operational Quality Assurance for Documentation Workflows

**Purpose:**  
Ensures reliability, scalability, and security of documentation workflows via targeted testing.

**Files:**
- [`test_memory_usage.py`](./codegraph/hi_docs/test_memory_usage.py)
- [`test_driver_serialization.py`](./codegraph/hi_docs/test_driver_serialization.py)

#### a. Memory Usage and Content Trimming Tests
- Validates memory monitoring and content trimming.
- Files: [`test_memory_usage.py`](./codegraph/hi_docs/test_memory_usage.py)

#### b. Neo4j Driver Serialization and Cleanup Tests
- Ensures safe driver injection/cleanup in workflow state.
- Files: [`test_driver_serialization.py`](./codegraph/hi_docs/test_driver_serialization.py)

---

### 8. Deployment, Infrastructure, and Observability

**Purpose:**  
Provides foundational infrastructure for configuration, logging, and containerized deployment.

**Files:**
- [`codegraph/.env`](./codegraph/codegraph/.env)
- [`logger.py`](./codegraph/codegraph/utils/logger.py)
- [`Dockerfile`](./docker/highlevel-docs-ecs-docker/Dockerfile)
- [`.dockerignore`](./.dockerignore)

#### a. Environment Configuration and Logging
- Centralizes env var management and logging.
- Files: [`codegraph/.env`](./codegraph/codegraph/.env), [`logger.py`](./codegraph/codegraph/utils/logger.py)

#### b. Containerization and Build Optimization
- Docker build processes and context filtering.
- Files: [`Dockerfile`](./docker/highlevel-docs-ecs-docker/Dockerfile), [`.dockerignore`](./.dockerignore)

---

### 9. Cross-Runtime Lambda Layer Packaging and Validation

**Purpose:**  
Automates building, packaging, and validation of AWS Lambda layers for Python and Node.js/TypeScript.

**Files:**
- [`test_layer.py`](./lambda-layer-project/test_layer.py)
- [`Dockerfile`](./lambda-layer-project/Dockerfile)
- [`requirements.txt`](./lambda-layer-project/requirements.txt)

#### a. Lambda Layer Build and Packaging
- Docker-based build and dependency management.
- Files: [`Dockerfile`](./lambda-layer-project/Dockerfile), [`requirements.txt`](./lambda-layer-project/requirements.txt)

#### b. Lambda Layer Environment Validation
- Automated tests for runtime and dependency presence.
- Files: [`test_layer.py`](./lambda-layer-project/test_layer.py)

---

## Feature Interactions

- **Knowledge Graph Generation → Documentation Workflows**
  - Knowledge graph modules ([`github_py_graph.py`](./codegraph/kg_gen_workflow/github_kg/github_py_graph.py), [`github_js_kg.py`](./codegraph/kg_gen_workflow/github_kg/github_js_kg.py)) populate Neo4j, which is then consumed by documentation workflows ([`hi_docs_workflow.py`](./codegraph/hi_docs/hi_docs_workflow.py), [`filewise_documentation_workflow.py`](./codegraph/filewise_documentation/filewise_documentation_workflow.py)).

- **Documentation Workflows → Semantic Search & Chatbot**
  - Generated docs and metadata are indexed by vector engines ([`vector_index.py`](./codegraph/chatbot/vector_index.py)), enabling semantic search ([`search_engines.py`](./codegraph/chatbot/src/bot/search_engines.py)) and chatbot Q&A ([`reflection_bot.py`](./codegraph/chatbot/src/bot/reflection_bot.py)).

- **Clustering & Embedding → Documentation & Navigation**
  - Clustering ([`topological_order.py`](./codegraph/codegraph/topological_order.py)) informs topicwise documentation and improves navigation in generated docs.

- **Configuration & Data Access → All Features**
  - Central config ([`config.py`](./codegraph/codegraph/config.py)) and retrieval helpers ([`retrieval_helpers.py`](./codegraph/hi_docs/retrieval_helpers.py)) are used by nearly every module for consistent environment, schema, and LLM access.

- **Operational QA → Documentation Workflows**
  - QA tests ([`test_memory_usage.py`](./codegraph/hi_docs/test_memory_usage.py), [`test_driver_serialization.py`](./codegraph/hi_docs/test_driver_serialization.py)) ensure that documentation workflows are robust and resource-safe.

- **Deployment Infrastructure → All Features**
  - Docker and Lambda layer packaging ([`Dockerfile`](./docker/highlevel-docs-ecs-docker/Dockerfile), [`lambda-layer-project/`](./lambda-layer-project/)) enable scalable, reproducible deployment of all system components.

### Mermaid Flow Diagram: Documentation Pipeline

```mermaid
flowchart TD
  KG[Knowledge Graph Generation] --> Filewise[Filewise Documentation]
  Filewise --> HighLevel[High-Level Documentation]
  HighLevel --> Topicwise[Topicwise Documentation]
  Filewise --> Embedding[Embedding & Clustering]
  Embedding --> Search[Semantic Search]
  Search --> Chatbot[Chatbot/Query Agent]
  HighLevel --> Search
  Topicwise --> Search
```

---

## Developer Workflow & Best Practices

- **Running the System:**
  - Use the provided Dockerfiles for local or cloud deployment.
  - Trigger documentation workflows via CLI, Lambda, or ECS Fargate as appropriate.
  - Use the chatbot CLI (`test_chatbot.py`) for interactive Q&A.

- **Testing:**
  - Run `pytest` in `codegraph/hi_docs/` for operational QA.
  - Use `test_storm.py` for filewise documentation testing.
  - Validate Lambda layers with `test_layer.py`.

- **Extending the System:**
  - Add new LLM providers in [`config.py`](./codegraph/codegraph/config.py).
  - Extend documentation workflows by adding new workflow nodes in `hi_docs/`.
  - Update or add Cypher queries in `retrieval_helpers.py` for new data access patterns.

- **Coding Rules & Documentation:**
  - Refer to `.cursor/rules/` for coding standards and AI-optimized docs.
  - Use `.human/rules/` for human-readable documentation and onboarding.

- **CI/CD & Deployment:**
  - Use Docker for reproducible builds; `.dockerignore` ensures clean images.
  - Lambda layers are built and validated in `lambda-layer-project/`.
  - Environment variables are managed via `.env` and ECS/Lambda configs.

---

## Open Questions

- • What are the most common pain points for new developers onboarding to a large codebase, and how can DevRox's documentation be further tailored to address them?
- • Which LLM provider (Anthropic, OpenAI, Gemini) yields the best results for code summarization and why?
- • How should the topic hierarchy and clustering parameters be tuned for very large, polyglot repositories?
- • What are the most valuable metadata fields to expose in the generated documentation for different user personas (e.g., backend devs vs. data scientists)?
- • How should sensitive information (e.g., credentials, proprietary algorithms) be redacted or handled in automated documentation?
- • What is the optimal balance between human-readable and machine-optimized documentation artifacts for downstream AI tools?
- • How can the system be extended to support additional languages (e.g., Java, Go) with minimal disruption?
- • What are the best practices for integrating DevRox documentation outputs into existing developer portals or wikis?
- • How should the system handle codebases with non-standard or legacy structures that don't fit the current knowledge graph schema?
- • What are the most effective ways to measure the impact of improved documentation on developer productivity and code quality?

---

## Glossary (Optional)

- **LLM**: Large Language Model (e.g., OpenAI GPT, Anthropic Claude)
- **BM25**: A ranking function used by search engines for keyword-based retrieval
- **Cypher**: Query language for Neo4j graph databases
- **Pinecone**: Managed vector database for embeddings
- **ECS Fargate**: AWS service for running containers without managing servers
- **S3**: Amazon Simple Storage Service (object storage)
- **DynamoDB**: AWS NoSQL database, used for workflow/job tracking
- **Neo4j**: Graph database used for codebase knowledge graph
- **.human/**: Directory for human-readable documentation artifacts
- **.cursor/**: Directory for coding tool/AI-optimized documentation artifacts
- **Lambda Layer**: A package of libraries/dependencies for AWS Lambda functions