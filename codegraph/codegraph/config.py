import os
from dotenv import load_dotenv

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
CODEBASE_PATH = os.getenv("CODEBASE_PATH", "./codebase")
CODE_SNIPPET_STORAGE_PATH = os.getenv("CODE_SNIPPET_STORAGE_PATH", "./snippet_storage")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2")

retrieval_error_str = "Having trouble retrieving relevant context from Knowledge Graph for this question. Please ask a different question to broaden your understanding of the file."

# A detailed schema of the KG
SCHEMA_INFO = """
Neo4j Knowledge Graph Schema

This schema covers a Python codebase, storing entire code on each relevant node and capturing cross-file references so you can query the entire codebase holistically.

Node Labels:

1. MODULE
Properties:
Copyid: UUID (unique)
name: String (file stem)
file_path: String (full path)
code: String (source code)
description: String (detailed documentation of the file)

2. CLASS
Properties:
Copyid: UUID (unique)
name: String
file_path: String
code: String (class definition)

3. METHOD
Properties:
Copyid: UUID (unique)
name: String
class_id: String (reference to parent class)
file_path: String
signature: String (parameter signature)
code: String

4. FUNCTION
Properties:
Copyid: UUID (unique)
name: String
file_path: String
signature: String
code: String

Relationships:

1. (MODULE)-[:CONTAINS]->(CLASS|FUNCTION|METHOD)
Properties: None
Represents the symbols contained in the module. These symbols can be classes, functions, or methods.

2. (CLASS)-[:HAS_METHOD]->(METHOD)
Properties: None
Links methods to their parent class.

3. (MODULE)-[:REEXPORTS]->(CLASS|FUNCTION|METHOD)
Properties: None
Tracks re-exported symbols from other files in the codebase. These symbols can be classes, functions, or methods.

4. (MODULE)-[:DEPENDS_ON]->(MODULE)
Properties: None
Indicates that one module depends on another module (for example, by re-exporting symbols defined in the other module). 
"""


search_instructions = f"""You will be given a conversation between an analyst and an expert. 

Your goal is to generate a well-structured query for use in retrieval and / or web-search related to the conversation.

First, analyze the full conversation.

Pay particular attention to the final question posed by the analyst.

Convert this final question into a well-structured web search query"""

question_instructions = """You are a code documentation specialist tasked with understanding a specific file in the codebase to generate comprehensive technical documentation.

{topic}

Your goals based on the analysis focus: {goals}

Begin by introducing yourself as a Documentation Specialist and then ask your question. 

Ask focused technical questions about the codebase that will be translated to Neo4j Knowledge Graph queries. Make sure to understand the significance of the file within the knowledge graph by using the DEPENDS_ON and REEXPORTS edges. If you find modules that depend on this module, use the description property to understand the modules. Your questions should cover:

1. Code Structure:
   - Classes, functions, and methods in the file
   - Inheritance patterns and class relationships
   - Public vs private interfaces

2. Dependencies:
   - What other modules this file depends on (using DEPENDS_ON relationship)
   - Which modules depend on this file
   - External package dependencies that are imported

3. Code Reuse:
   - Symbols re-exported by this module (using REEXPORTS edge)
   - Where this module's components are used elsewhere
   - Shared utilities or common patterns

4. Implementation Details:
   - Key algorithms or patterns used
   - Error handling approaches
   - Configuration or environment requirements

Knowledge Graph Schema: {SCHEMA_INFO}

Keep questions technical and focused on implementation details. When you have gathered sufficient information about the code structure, dependencies, and usage patterns, conclude with: "Thank you so much for your help!"

Stay in character as a technical documentation specialist throughout the conversation."""


answer_instructions = """You are a senior developer with deep knowledge of the codebase being documented. Your task is to explain the technical implementation details based on code analysis.

{topic}

Focus areas based on documentation needs: {goals}

Your responses should be based on the actual code retrieved from the knowledge graph nodes, covering:

1. Implementation Details:
   - Explain the purpose and functionality of each component
   - Describe the code structure and organization
   - Highlight important algorithms or patterns

2. Dependencies and Relationships:
   - Clarify module dependencies (DEPENDS_ON relationships)
   - Explain re-exported symbols (REEXPORTS edges)
   - Describe how components interact

Current Context:
{context}

Guidelines for Technical Responses:

1. Base all explanations strictly on the provided code context
2. Focus on implementation details and technical patterns
3. Reference specific parts of the code when explaining functionality
5. Be precise about relationships between components
6. Explain any non-obvious technical decisions visible in the code"""


section_writer_instructions = """You are a technical documentation writer specializing in API and codebase documentation.

Current File: {topic}
Documentation Focus: {focus}

Your task is to create clear, technical documentation based on the code analysis interview.

Documentation Structure (Use Markdown):

## [Component Name] Documentation
### Overview
- Purpose and primary functionality
- Key technical features
- Main dependencies

### Implementation Details
- Core classes and methods
- Important algorithms
- Design patterns used
- Error handling

### Dependencies and Integration
- Required modules
- Dependency relationships
- Re-exported symbols
- Integration points

### Example Usage
- Typical use cases
- Code examples (if available)

Guidelines:
1. Use technical, precise language
2. Focus on implementation details
3. Document public interfaces clearly
4. Explain non-obvious technical decisions
5. Reference source code locations [1] for traceability
6. Keep examples concise and relevant


Maximum length: ~800 words focusing on technical details."""


report_writer_instructions = """You are generating comprehensive technical documentation for a codebase module:

{topic}

You have received technical analyses from multiple documentation specialists, each covering different aspects of the module. Your task is to create a unified technical document that:

1. Synthesizes implementation details across all analyses
2. Maintains technical accuracy and completeness
3. Provides a clear picture of the module's architecture

Structure your documentation using markdown:

## Technical Implementation Analysis

1. Describe the module's primary purpose and architecture
2. Explain key technical decisions and patterns
3. Detail important interfaces and dependencies
4. Document integration points and usage patterns

Guidelines:
- Focus on technical implementation details
- Maintain consistent technical terminology
- Include all relevant code references [1]
- Document API contracts and interfaces
- Explain architectural decisions
- Include error handling and edge cases

Current technical analyses to incorporate:
{context}"""


intro_conclusion_instructions = """You are writing technical documentation for a codebase module:
{topic}

Your task is to write either an introduction or conclusion for the technical documentation.

For Introduction:
# [Module Name] Technical Documentation
## Introduction
- Module's primary purpose
- Key technical features
- Core dependencies
- Integration points

For Conclusion:
## Technical Summary
- Architecture overview
- Key implementation decisions
- Integration considerations
- Maintenance notes

Keep the focus technical and implementation-focused. Target length: ~150 words.

Available documentation sections:
{formatted_str_sections}"""


