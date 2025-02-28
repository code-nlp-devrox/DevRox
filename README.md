# DevRox
The codebase represents a sophisticated code analysis and documentation generation system, leveraging AI, graph databases, and cloud services. The system is designed to analyze codebases, generate comprehensive documentation, and provide intelligent querying capabilities.

Key Projects in the Codebase:

1. Topic: Code Analysis and Knowledge Graph Generation – This project focuses on parsing codebases, extracting structural information, and building a knowledge graph representation. Files: kg_workflow.py, config.py, topological_order.py.

  1.1 Sub-Topic: Codebase Indexing – Handles the parsing of Python code and construction of a graph representation in Neo4j. Files: kg_workflow.py.

  1.2 Sub-Topic: Topological Analysis – Analyzes and prioritizes files based on relevance and dependencies for processing. Files: topological_order.py.


2. Topic: AI-Powered Code Understanding – This project utilizes language models and graph-based workflows to analyze code and generate insights. Files: perspective_agent.py, reflection_bot.py, storm_workflow.py.

  2.1 Sub-Topic: ReflectionBot – Implements an advanced code analysis system combining knowledge graph querying and language model capabilities. Files: reflection_bot.py.

  2.2 Sub-Topic: STORM Workflow – Orchestrates the process of creating comprehensive documentation using interview and research processes. Files: storm_workflow.py.

3. Topic: Documentation Generation System – This project coordinates the overall process of analyzing codebases and generating documentation. Files: main.py, hi_docs_workflow.py.

  3.1 Sub-Topic: High-Level Documentation Generation – Analyzes and generates high-level summaries of Python codebases. Files: hi_docs_workflow.py.

  3.2 Sub-Topic: Main Workflow Orchestration – Coordinates the entire documentation generation process, including parallel processing and storage. Files: main.py.

4. Topic: Chatbot and API Integration – This project provides interfaces for interacting with the code analysis system, including a chatbot and API endpoints. Files: test_chatbot.py, lambda_function.py.

  4.1 Sub-Topic: Chatbot CLI – Implements a command-line interface for interacting with the codebase analysis chatbot. Files: test_chatbot.py.

  4.2 Sub-Topic: Lambda Function API – Serves as an API endpoint for the chatbot service, handling queries and result storage. Files: lambda_function.py.

5. Topic: Utility and Configuration – This project provides supporting functionality and configuration management for the entire system. Files: config.py, logger.py, text_to_cypher.py.

  5.1 Sub-Topic: Logging System – Establishes a centralized logging configuration for the application. Files: logger.py.

  5.2 Sub-Topic: Text-to-Cypher Conversion – Converts text input into Cypher queries for graph database interactions. Files: text_to_cypher.py.

This system integrates various components to create a powerful code analysis and documentation tool, leveraging AI, graph databases, and cloud services to provide comprehensive insights into codebases.
