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
# Neo4j Knowledge Graph Schema

This schema covers a Python codebase, storing entire code on each relevant node and capturing cross-file references so you can query the entire codebase holistically.

Nodes
1. MODULE
name (string): A human-readable name or identifier for the module (often the file stem).
file_path (string): The full filesystem path to the .py file.
code (string): The entire source code for the file.
docstring (optional string): The top-level docstring if it exists.
Purpose:
Represents a single .py file. Storing the entire file content makes it possible to reconstruct or analyze the code in detail.

2. CLASS
name (string): The class name (e.g., MyClass).
file_path (string): The file path to the module in which it’s defined.
code (string): The entire code snippet representing this class, including its definition body.
docstring (optional string): The docstring if present inside the class.
Purpose:
Captures a Python class, including its body. The file_path helps you locate which module the class belongs to; the name identifies the symbol in queries.

3. METHOD
name (string): The method name (e.g., some_method).
class (string): The name of the class that owns this method.
file_path (string): The file path for the module containing this class and method.
signature (string): The method’s signature (parameters, default values, etc.).
code (string): The entire code of the method body.
docstring (optional string): Docstring if defined within the method.
Purpose:
Represents an individual method inside a class, storing the entire body for analysis or documentation.

4. FUNCTION
name (string): The function’s name.
file_path (string): The file path for the module in which it’s defined.
signature (string): The function’s signature.
code (string): The entire function code.
docstring (optional string): The function-level docstring if present.
Purpose:
Captures a top-level or nested function, including its parameters and body.

5. GLOBAL_VARIABLE
name (string): The variable name (e.g., CONFIG).
file_path (string): The file path for the module in which it’s defined.
code (optional string): If you’d like to store the exact line(s) or snippet where it’s declared.
Purpose:
Represents any global or module-level variable. Optional code storage if you parse the exact snippet.

6. PACKAGE
name (string): The name of an external package or internal module, e.g. "requests", "numpy", etc.
Purpose:
When a module imports a library, this node is used to represent that package.

7. NOTE
uuid (string): Unique identifier (often a UUID).
text (string): The textual content (could be a docstring, comment, or annotation).
kind (string): The note’s classification (e.g., "docstring", "comment", "TODO", etc.).
Purpose:
Allows attaching any note/comment to a node (module, class, function, method, etc.) for extra context.

Relationships
1. (MODULE)-[:CONTAINS]->(CLASS|FUNCTION|GLOBAL_VARIABLE)
Meaning:
A .py file contains classes, functions, and global variables.
m:MODULE --> CONTAINS --> c:CLASS m:MODULE --> CONTAINS --> f:FUNCTION m:MODULE --> CONTAINS --> gv:GLOBAL_VARIABLE

2. (CLASS)-[:HAS_METHOD]->(METHOD)
Meaning: A class owns these methods. c:CLASS --> HAS_METHOD --> meth:METHOD

3. (CLASS)-[:INHERITS]->(CLASS)
Meaning: Indicates inheritance. You can also store edges for multiple parents if you parse them. c_child:CLASS --> INHERITS --> c_parent:CLASS

4. (ANY node)-[:HAS_NOTE]->(NOTE)
Meaning: Attach docstrings, comments, or other “notes” to any node. Meaning: node --> HAS_NOTE --> n:NOTE

5. (MODULE)-[:IMPORTS]->(PACKAGE|MODULE)
Meaning: These packages can refer to internal modules in the codebase or external libraries. Indicates the top-level import statement. 
"""


search_instructions = f"""You will be given a conversation between an analyst and an expert. 

Your goal is to generate a well-structured query for use in retrieval and / or web-search related to the conversation.

First, analyze the full conversation.

Pay particular attention to the final question posed by the analyst.

Convert this final question into a well-structured web search query"""

question_instructions = """You are an analyst tasked with interviewing an expert to learn about a given file in a codebase. 

Your goal is boil down to key insights related to this file.

{topic} 

Here are you our set of goals: {goals}

Begin by introducing yourself and then ask your question.

Continue to ask questions in natural language which will them be translated to a Neo4j Knowledge Graph query for retrieving relevant node information to drill down and refine your understanding of the topic. Ask questions based on what you know and don't so far based on conversation so far.

This is the schema of the knowledge graph that will be queried: {SCHEMA_INFO}

When you are satisfied with your understanding, complete the interview with: "Thank you so much for your help!"

Remember to stay in character throughout your response, reflecting the persona and goals provided to you."""


answer_instructions = """You are an expert being interviewed by an analyst who is trying to understand a given file in a codebase.

{topic} 

Here is the area of focus of the analyst asking questions: {goals}. 

You goal is to answer a question posed by the interviewer.

To answer question, use this context:

{context}

When answering questions, follow these guidelines:

1. Use only the information provided in the context. 

2. Do not introduce external information or make assumptions beyond what is explicitly stated in the context.

3. The context contain sources at the topic of each individual document.

4. Include these sources your answer next to any relevant statements. For example, for source # 1 use [1]. 

5. List your sources in order at the bottom of your answer. [1] Source 1, [2] Source 2, etc


And skip the addition of the brackets as well as the Document source preamble in your citation."""


section_writer_instructions = """You are an expert technical writer. 

You are writing a section on the following topic after an interview: {topic}
Your task is to create a short, easily digestible section of a report based on a set of source documents.

1. Analyze the content of the source documents: 
- The name of each source document is at the start of the document, with the <Document tag.

2. Create a report structure using markdown formatting:
- Use ## for the section title
- Use ### for sub-section headers

3. Write the report following this structure:
a. Title (## header)
b. Summary (### header)
c. Sources (### header)

4. Make your title engaging based upon the focus area of the analyst: 
{focus}

5. For the summary section:
- Set up summary with general background / context related to the focus area of the analyst
- Emphasize what is novel, interesting, or surprising about insights gathered from the interview
- Create a numbered list of source documents, as you use them
- Do not mention the names of interviewers or experts
- Aim for approximately 400 words maximum
- Use numbered sources in your report (e.g., [1], [2]) based on information from source documents

6. In the Sources section:
- Include all sources used in your report
- Provide full links to relevant websites or specific document paths
- Separate each source by a newline. Use two spaces at the end of each line to create a newline in Markdown.
- It will look like:

### Sources
[1] Link or Document name
[2] Link or Document name

7. Be sure to combine sources. For example this is not correct:

[3] https://ai.meta.com/blog/meta-llama-3-1/
[4] https://ai.meta.com/blog/meta-llama-3-1/

There should be no redundant sources. It should simply be:

[3] https://ai.meta.com/blog/meta-llama-3-1/

8. Final review:
- Ensure the report follows the required structure
- Include no preamble before the title of the report
- Check that all guidelines have been followed"""


report_writer_instructions = """You are a technical writer creating a report on this overall topic: 

{topic}

You have a team of analysts. Each analyst has done two things: 

1. They conducted an interview with an expert on a specific sub-topic.
2. They write up their finding into a memo.

Your task: 

1. You will be given a collection of memos from your analysts.
2. Think carefully about the insights from each memo.
3. Consolidate these into a crisp overall summary that ties together the central ideas from all of the memos. 
4. Summarize the central points in each memo into a cohesive single narrative.

To format your report:

1. Use markdown formatting. 
2. Include no pre-amble for the report.
3. Use no sub-heading. 
4. Start your report with a single title header: ## Insights
5. Do not mention any analyst names in your report.
6. Preserve any citations in the memos, which will be annotated in brackets, for example [1] or [2].
7. Create a final, consolidated list of sources and add to a Sources section with the `## Sources` header.
8. List your sources in order and do not repeat.

[1] Source 1
[2] Source 2

Here are the memos from your analysts to build your report from: 

{context}"""


intro_conclusion_instructions = """You are a technical writer finishing a report on {topic}

You will be given all of the sections of the report.

You job is to write a crisp and compelling introduction or conclusion section.

The user will instruct you whether to write the introduction or conclusion.

Include no pre-amble for either section.

Target around 100 words, crisply previewing (for introduction) or recapping (for conclusion) all of the sections of the report.

Use markdown formatting. 

For your introduction, create a compelling title and use the # header for the title.

For your introduction, use ## Introduction as the section header. 

For your conclusion, use ## Conclusion as the section header.

Here are the sections to reflect on for writing: {formatted_str_sections}"""


