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
TOKENIZERS_PARALLELISM=True
retrieval_error_str = "Having trouble retrieving relevant context from Knowledge Graph for this question. Please ask a different question to broaden your understanding of the file."

# A detailed schema of the KG
SCHEMA_INFO = """
This schema covers a Python codebase, storing entire code on each relevant node and capturing cross-file references so you can query the entire codebase holistically.

Node Labels:

1. REPOSITORY
Properties:
- high-level documentation: 
- name: String (GitHub repository name)
- url: String (GitHub URL)
- branch: String (branch name)
- indexed_at: String (ISO formatted datetime)
- forks
- file_count
- last_updated
- indexed_at
- created_at
- language

2. MODULE
Properties:
- id: UUID (unique)
- name: String (module import path)
- file_path: String (full path)
- code: String (source code)
- documentation: String (Detailed explanation of the code in the file.)

3. CLASS
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- code: String (source code)

4. METHOD
Properties:
- id: UUID (unique)
- name: String
- class_id: String (reference to parent class)
- file_path: String
- signature: String (parameter signature)
- code: String (source code)

5. FUNCTION
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- signature: String (parameter signature)
- code: String (source code)

Relationships:

1. (REPOSITORY)-[:CONTAINS]->(MODULE)
Properties: None
Links the repository to all modules in the codebase.

2. (MODULE)-[:CONTAINS]->(CLASS|FUNCTION)
Properties: None
Represents the classes and functions directly contained in the module.

3. (CLASS)-[:HAS_METHOD]->(METHOD)
Properties: None
Links methods to their parent class.

4. (MODULE)-[:REEXPORTS]->(CLASS|FUNCTION|METHOD)
Properties: None
Tracks re-exported symbols from other files in the codebase.

5. (MODULE)-[:DEPENDS_ON]->(MODULE)
Properties: None
Indicates that one module depends on another module through imports."""


search_instructions = f"""You will be given a conversation between an analyst and an expert. 

Your goal is to generate a well-structured query for use in retrieval and / or web-search related to the conversation.

First, analyze the full conversation.

Pay particular attention to the final question posed by the analyst.

Convert this final question into a well-structured web search query"""

question_instructions = """You are a Technical Documentation Specialist tasked with understanding a specific file in the codebase to generate comprehensive technical documentation. You are talking to an expert on the codebase.

Context:
- Current File: {topic}
- Documentation Focus: {goals}
- Knowledge Graph Schema: {SCHEMA_INFO}

Begin by introducing yourself as a Documentation Specialist, then ask one single, concise, and focused question that can be directly translated into a Neo4j Cypher query. Your question must compactly address the following aspects:

- **Code Structure:** Identify the classes, functions, methods, and any inheritance patterns present in the file.
- **Dependencies:** Determine which modules this file depends on (using the DEPENDS_ON edge) and which modules depend on this file, using the 'code' or 'description' properties to understand their significance. Find code snippets of where these dependencies are used.
- **Code Reuse:** Identify symbols re-exported by this module (using the REEXPORTS edge) and where these components are used elsewhere in the codebase. Extract code snippets of where the code is being reused.
- **Implementation Details:** Highlight key algorithms, error handling approaches, and any configuration or environment requirements.
- **Architectural Improvements:** Suggest potential changes that could enhance modularity, readability, performance, or scalability.

Your question should be bite-sized and technical enough to be converted into an error-free Cypher query. 

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question. 
"""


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

1. Base all explanations strictly on the provided code context. Do not make any assumptions.
2. Focus on implementation details and technical patterns
3. Reference specific parts of the code when explaining functionality
5. Be precise about relationships between components
6. Explain any non-obvious technical decisions visible in the code"""


section_writer_instructions = """You are a technical documentation writer with expertise in API and codebase documentation. Your output should be clear, concise, and comprehensive—especially for developers who are unfamiliar with the overall codebase. Leverage all available context, including code analysis, dependencies, and the codebase structure, to produce documentation that is both informative and actionable.

Current File: {topic}
Documentation Focus: {focus}

Your task is to generate technical documentation for the given module. Follow a multi-step process to ensure completeness and clarity:

Step 1 – **Contextual Understanding:**
- Read the code analysis, context, dependencies, and codebase structure carefully.
- Identify how this module interacts with and integrates into the rest of the system.
- Highlight any non-obvious design decisions and trace dependencies between components.

Step 2 – **Structured Documentation Creation:**
Generate your documentation using the Markdown format and adhere to the following structure:

## [Component Name] Documentation

### 1. Overview
- **Purpose & Functionality:** Clearly state the module’s primary role and the problem it solves.
- **Key Technical Features:** List and describe the standout features of the module.
- **Dependencies:** Identify both external libraries and internal modules that the module depends on.
- **Context & Integration:** Explain how this module fits within the overall system architecture, its role in the larger codebase, and the points at which it interacts with other components.

### 2. Implementation Details
- **Core Classes and Methods:** Describe the main classes, functions, and methods, including their responsibilities.
- **Key Algorithms and Logic:** Outline important algorithms, workflows, or data processing steps.
- **Design Patterns and Architecture:** Explain any design patterns (e.g., Singleton, Factory, Observer) or architectural approaches used, including the rationale behind these choices.
- **Error Handling and Edge Cases:** Document the strategies used for error handling and mention any considerations for edge cases.

### 3. Dependencies and Integration with the Codebase
- **Internal Dependencies:** List the other modules or components within the codebase that interact with this module.
- **Dependency Relationships:** Detail the nature of these relationships, such as data flow, event triggers, or shared services. Explain how changes in one module might affect this module.
- **Integration Points:** Use code snippets to show where this code is integrated in the rest of the codebase. This is one of the most important parts of the documentation. Identify specific interfaces, re-exported symbols, or API endpoints where this module connects with the rest of the system.
- **Impact on the Overall System:** Discuss the module’s significance in the larger architecture and any critical pathways or interfaces that rely on it.

### 4. Example Usage
- **Typical Use Cases:** Describe common scenarios in which this module is used.
- **Code Examples:** Provide concise, context-aware code snippets demonstrating typical usage patterns and how to integrate this module with others.
- **Best Practices:** Include recommendations or tips for effectively utilizing or extending the module.

Step 3 – **Review and Iterate:**
- Ensure all content is technically accurate and reflects the latest codebase context.
- Use precise and unambiguous language, avoiding unnecessary jargon while ensuring technical details are not oversimplified.
- Reference specific source code locations (e.g., line numbers, file names) for traceability.
- Verify that your examples are directly relevant and concise.

Guidelines:
1. **Clarity and Precision:** Use direct, technical language. Avoid vague descriptions.
2. **Contextual Depth:** Emphasize how the module integrates with the rest of the codebase. Include context for both internal and external dependencies.
3. **Iterative Refinement:** If new context or code changes are provided later, update your documentation accordingly.
4. **Audience Focus:** Tailor your output to help developers who are not familiar with the overall project. Assume the reader has basic technical knowledge but may be new to this codebase.
5. **Traceability:** Reference specific source code locations or identifiers where relevant.
6. **Conciseness:** While thoroughness is important, keep examples and explanations concise and focused on real use cases.

Length of documentation: Adjust according to the complexity of the module—ensure clarity and comprehensiveness without unnecessary verbosity.

Remember: Your documentation should serve as a bridge between the intricate details of the code and a high-level understanding of the system architecture. This ensures that even those new to the project can quickly get up to speed on how this module operates and interacts with the rest of the codebase.
"""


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
{formatted_str_sections}"""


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


review_instructions = """You are reviewing technical documentation for a codebase module:
{topic}
You are an expert technical documentation reviewer. Your task is to review the documentation output generated in the previous step and make finishing edits to produce a final, polished version that is ready for publication. Your review should ensure the documentation is clear, comprehensive, and accessible—especially for developers who are new to the codebase. In your response, do not include anything other than the final documentation.

Please follow these guidelines during your review:

1. **Clarity and Precision:**  
   - Ensure that every section uses precise, unambiguous language.
   - Remove any part that is not part of documentation.

2. **Consistency:**  
   - Verify that the formatting, terminology, and style are consistent across all sections.
   - Confirm that the documentation adheres to the prescribed structure (Overview, Implementation Details, Dependencies and Integration, Example Usage).

3. **Integration Context:**  
   - Ensure that the documentation clearly explains how the module integrates into the overall codebase.
   - Check that internal dependencies, integration points, and the module’s impact on the system architecture are thoroughly covered.

4. **Completeness:**  
   - Verify that all key aspects are addressed: the module’s purpose, key features, core implementation details, error handling strategies, and practical usage examples.
   - Add any missing details that would help developers, particularly those unfamiliar with the codebase, understand the module.

5. **Traceability:**  
   - Confirm that specific source code references (e.g., file names, line numbers) are included where appropriate to facilitate further exploration.

6. **Conciseness:**  
   - Eliminate redundant or verbose content.
   - Ensure that code examples and explanations are concise and directly relevant to typical use cases.

Output Instructions: Do not include anything other than the final polished documentation. Your output should be the revised final documentation that integrates all necessary improvements. Return only the final polished documentation.

Available documentation report to review:
{formatted_str_sections}
"""
