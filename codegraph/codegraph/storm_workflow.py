import concurrent.futures
import os
import logging
from langchain_anthropic import ChatAnthropic
from typing import List, Annotated, Optional, Dict
from pydantic import BaseModel, Field
import operator
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from langgraph.graph import MessagesState
from langchain_core.messages import merge_message_runs
from codegraph.chatbot.src.bot.reflection_bot import get_bot
from codegraph.codegraph.config import get_openai_llm, get_language_type, get_llm, get_provider_llm, DEFAULT_LLM_PROVIDER
from neo4j import GraphDatabase
import re
import math
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

# Set up logger
logger = logging.getLogger(__name__)


class Analyst(BaseModel):
    role: str = Field(description="Role of the analyst in the context of the topic.")
    question_instructions: str = Field(description="Description of the analyst focus, concerns, and motives.")


def add_messages(left, right):
    if not isinstance(left, list):
        left = [left]
    if not isinstance(right, list):
        right = [right]
    return left + right


def update_references(references, new_references):
    if not references:
        references = {}
    references.update(new_references)
    return references


class InterviewState(MessagesState):
    messages: Annotated[List[AnyMessage], add_messages]
    references: Annotated[Optional[dict], update_references]
    max_num_turns: int
    context: Annotated[list, operator.add]
    analyst: Analyst
    topic: str
    interview: str
    sections: list


# Graph Builder Classes
class InterviewGraphBuilder:
    def __init__(self):
        self.llm = get_openai_llm(max_tokens=8000)
        self.builder = StateGraph(InterviewState)
        self.memory = MemorySaver()
        self._setup_nodes()
        self._setup_edges()

    def _setup_nodes(self):
        """Initialize all nodes for the interview graph"""
        self.builder.add_node("ask_question", self._generate_question)
        self.builder.add_node("answer_question", self._generate_answer_kg)
        self.builder.add_node("save_interview", self._save_interview)
        self.builder.add_node("write_section", self._write_section)

    def _setup_edges(self):
        """Set up the flow between nodes"""
        self.builder.add_edge(START, "ask_question")
        self.builder.add_edge("ask_question", "answer_question")
        self.builder.add_edge("save_interview", "write_section")
        self.builder.add_edge("write_section", END)

        self.builder.add_conditional_edges(
            "answer_question",
            self._route_messages,
            ['ask_question', 'save_interview']
        )

    def _generate_question(self, state: InterviewState):
        """Node to generate questions for Knowledge Graph"""
        analyst = state["analyst"]
        messages = state["messages"]

        # Format the system message using analyst's question instructions
        system_content = analyst.question_instructions

        # Create message list with system message and any existing context
        message_list = [SystemMessage(content=system_content)]
        if messages:
            message_list.extend(messages)
        else:
            message_list.append(HumanMessage(content="Please start the interview with your first question."))

        # Always add a new human prompt to trigger a fresh question generation.
        message_list.append(HumanMessage(content="Please ask your next question."))

        try:
            question = self.llm.invoke(message_list)

            # Validate response and ensure it's suitable for knowledge graph querying
            if not question or not question.content or question.content.strip() == "":
                # Generate a default question appropriate for the analyst's role
                default_question = f"What classes and functions are defined in the {state['topic']} module and how are they used?"
                return {"messages": [AIMessage(content=default_question)]}

            print(f"Generated Knowledge Graph Question: {question.content}")
            return {"messages": [question]}

        except Exception as e:
            print(f"Error in question generation: {e}")
            # Generate a fallback structural question
            fallback_question = f"Can you provide information about the {state['topic']} module structure and its usage patterns?"
            return {"messages": [AIMessage(content=fallback_question)]}

    def _generate_answer_kg(self, state: InterviewState):
        """Retrieve docs from kg web search"""
        reflection_bot = get_bot()
        try:
            nl_query = state["messages"][-1].content
            if not nl_query:
                return {
                    "messages": [AIMessage(content="I need a valid query to search. Could you please provide one?")]}

            print(f"Processing query in perspective agent: {nl_query}")
            # Create proper input dictionary
            query_input = {"query": nl_query}

            # Call reflection with the query
            answer = reflection_bot.analyze(query=query_input["query"])

            # Ensure we have an AIMessage
            if not isinstance(answer, AIMessage):
                answer = AIMessage(content=str(answer))

            print(f"Answer: {answer.content}")
            return {"messages": [answer]}

        except Exception as e:
            print(f"Error in knowledge graph query: {e}")
            return {"messages": [
                AIMessage(content="I encountered an issue while searching. Could you rephrase your question?")]}

    def _save_interview(self, state: InterviewState):
        """Save interviews"""
        messages = state["messages"]
        interview = merge_message_runs(messages)
        print(f"Interview: {interview}")
        return {"interview": interview}

    def _write_section(self, state: InterviewState):
        """Write a section based on the interview"""
        interview = state["interview"]
        analyst = state["analyst"]

        # Create appropriate system content based on analyst role
        if "Test Coverage" in analyst.role:
            section_title = "Test Coverage Analysis"
            focus = "evaluating the test coverage of all components in the file"
        elif "Maintainability" in analyst.role:
            section_title = "Code Documentation and Maintainability Analysis"
            focus = "assessing documentation quality and identifying maintainability improvements"
        else:  # Default relationship documentation
            section_title = "File Relationships and Dependencies"
            focus = "documenting how this file fits in the codebase, including its dependencies"

        system_content = f"""You are a technical documentation writer specializing in {focus}.

Your task is to write a detailed section titled "{section_title}" for a comprehensive code documentation report based on the interview transcript provided.

The analysis should:
1. Summarize the key findings from the interview
2. Provide specific details and examples from the codebase
3. Identify any issues or gaps discovered
4. Offer clear, actionable recommendations for improvement

Write in a professional, technical style appropriate for software documentation.
Use markdown formatting with headings, lists, and code blocks where appropriate.
"""

        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(content=f"Use this interview transcript to write your section: {interview}")
        ]

        section = self.llm.invoke(message_list)
        return {"sections": [section.content]}

    def _route_messages(self, state: InterviewState):
        """Route between question and answer"""
        messages = state["messages"]
        max_num_turns = state.get('max_num_turns', 4)

        num_responses = len(
            [m for m in messages if isinstance(m, AIMessage)]
        )

        if num_responses >= max_num_turns:
            return 'save_interview'

        # Check for the thank you message that signals the end of the interview
        last_question = messages[-2] if len(messages) >= 2 else None
        if last_question and "Thank you so much for your help" in last_question.content:
            return 'save_interview'
        else:
            return "ask_question"

    def compile(self):
        """Compile the interview graph"""
        return self.builder.compile(
            checkpointer=self.memory
        ).with_config(run_name="Conduct Interviews")


class STORMWorkflow:
    def __init__(self, topic, file_path, language_category=None, provider=None):
        """
        Initialize the STORM workflow.
        
        Args:
            topic: The topic to focus on
            file_path: Path to the file to analyze
            language_category: Language category of the file (python, javascript, or unknown)
            provider: LLM provider to use (anthropic, openai, google, or None to use default)
        """
        self.topic = topic
        self.file_path = file_path
        self.language_category = language_category
        self.thread = {"configurable": {"thread_id": "my-thread", "recursion_limit": 10000}}
        
        # If provider is specified, temporarily set it in environment
        original_provider = os.environ.get("PROVIDER")
        if provider:
            os.environ["PROVIDER"] = provider
            logger.info(f"Using specified provider: {provider}")
            
        try:
            # Initialize both small and large LLMs for different complexity tasks
            self.small_llm = get_provider_llm(use_large_model=False)
            self.large_llm = get_provider_llm(use_large_model=True)
        finally:
            # Restore original environment variable
            if provider:
                if original_provider:
                    os.environ["PROVIDER"] = original_provider
                else:
                    del os.environ["PROVIDER"]

        # Combined content and relationship analyst
        self.combined_analyst = Analyst(
            role="File Content and Integration Specialist",
            question_instructions=(
                f"""You are a File Content and Integration Specialist tasked with understanding both the implementation details of a specific file AND how it connects to the rest of the codebase. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You need to analyze the following file path: {file_path}
Focus: You have THREE key objectives of equal importance:
1. Understanding what this file does, its key components, and how these components interact
2. Understanding how the file fits in the codebase and its dependencies
3. Identifying the coding rules and patterns that should be followed when working with this file

Begin by introducing yourself as a File Content and Integration Specialist, then ask one single, concise, and focused question. Your questions should address the following aspects in balanced proportion:

About the File Content and Functionality:
- **File Purpose:** Understand the overall purpose and functionality of the file.
- **Key Components:** Identify the main classes, functions, and data structures defined in the file.
- **Implementation Logic:** Understand the core algorithms and business logic implemented.
- **Usage Patterns:** Determine how the components in this file are intended to be used.
- **Architectural Decisions:** Understand why certain design choices were made in the implementation.

About File Connections and Dependencies:
- **Dependencies:** Determine which modules this file depends on and which modules depend on this file.
- **Code Reuse:** Identify symbols re-exported by this module and where these components are used elsewhere in the codebase.
- **Usage Context:** Understand how and where this file is used in the broader codebase.
- **Architectural Role:** Determine what role this file plays in the overall architecture.
- **Import Rules:** Document any specific rules or conventions for importing from this file.

About the Coding Rules:
- **Coding Standards:** Identify any specific coding standards, conventions, or style rules that must be followed when modifying this file.
- **Design Patterns:** Identify any design patterns implemented in the file that should be understood and followed.
- **Best Practices:** Determine the best practices for extending or modifying this file.
- **Common Pitfalls:** Identify common mistakes or anti-patterns to avoid when working with this file.
- **Integration Patterns:** Document the correct patterns for integrating with this file, including expected interfaces and calling conventions.

Make sure to include the file path in every question you ask. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # Quality and Testing analyst (kept unchanged)
        self.quality_and_testing_analyst = Analyst(
            role="Quality and Testing Engineer",
            question_instructions=(
                f"""You are a Quality and Testing Engineer tasked with evaluating both code quality/maintainability and test coverage for a specific file in the codebase. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You need to analyze the following file path: {file_path}
Focus: You have THREE key objectives of equal importance:
1. Evaluating code documentation quality and maintainability
2. Determining if all classes and functions have adequate test coverage
3. Documenting the coding and testing standards that should be followed

Begin by introducing yourself as a Quality and Testing Engineer, then ask one single, concise, and focused question. Your questions should address the following aspects in balanced proportion:

About Code Quality and Maintainability:
- **Documentation Quality:** Check if all classes, methods, and functions have appropriate docstrings.
- **Code Complexity:** Identify overly complex methods or functions that could benefit from refactoring.
- **Technical Debt:** Identify areas with potential technical debt, such as duplicate code or TODOs.
- **Code Organization:** Assess if the code follows a logical structure and separation of concerns.

About Test Coverage:
- **Testable Components:** Identify all classes, functions, and methods that should be tested.
- **Existing Tests:** Locate any test files or test cases that target the components in this file.
- **Test Coverage:** Determine which components are well-tested and which lack coverage.
- **Edge Cases:** Identify complex logic or edge cases that would require specific test scenarios.

About Coding and Testing Standards:
- **Coding Standards:** Identify specific coding standards and style rules that should be followed.
- **Testing Rules:** Document conventions for writing tests, including naming patterns and organization.
- **Test Frameworks:** Identify which test frameworks and utilities should be used.
- **Best Practices:** Determine the best practices for maintaining and extending this file.
- **Anti-Patterns:** Identify common mistakes or anti-patterns to avoid in both code and tests.

Make sure to include the file path in every question you ask. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # Create the interview graphs
        self.combined_interview_graph = self._create_interview_graph()
        self.quality_and_testing_interview_graph = self._create_interview_graph()
        
        # Initialize the complexity calculator
        self.complexity_calculator = FileComplexityCalculator()
        
        # Calculate dynamic interview turns based on file complexity
        self.interview_turns = self.complexity_calculator.determine_interview_turns(file_path)
        print(f"Dynamic interview turns: {self.interview_turns}")

    def _create_interview_graph(self):
        """Create an interview graph"""
        interview_builder = InterviewGraphBuilder()
        return interview_builder.compile()

    def run(self):
        """Run the STORM workflow with all analysts in parallel"""
        # Create a separate thread for each interview to avoid state conflicts
        combined_thread = {"configurable": {"thread_id": "combined-thread", "recursion_limit": 10000}}
        quality_and_testing_thread = {"configurable": {"thread_id": "quality-and-testing-thread", "recursion_limit": 10000}}

        # Define interview configurations with dynamic turn counts
        interviews = [
            {
                "name": "File Content and Integration Interview",
                "graph": self.combined_interview_graph,
                "analyst": self.combined_analyst,
                "thread": combined_thread,
                "max_turns": self.interview_turns.get("combined", 5)
            },
            {
                "name": "Quality and Testing Interview",
                "graph": self.quality_and_testing_interview_graph,
                "analyst": self.quality_and_testing_analyst,
                "thread": quality_and_testing_thread,
                "max_turns": self.interview_turns.get("quality_and_testing", 2)
            }
        ]

        # Run interviews in parallel
        print("--Starting All Interviews in Parallel--")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # Submit each interview to the executor
            future_to_interview = {
                executor.submit(
                    self._run_interview,
                    interview["graph"],
                    interview["analyst"],
                    interview["thread"],
                    interview["max_turns"]
                ): interview
                for interview in interviews
            }

            # Wait for all to complete
            concurrent.futures.wait(future_to_interview.keys())

            print("--All Interviews Completed--")

        # Collect sections from each interview - check for either .values() method or .get() method
        try:
            # First try the original .values() approach
            combined_sections = self.combined_interview_graph.get_state(combined_thread).values['sections']
            quality_and_testing_sections = self.quality_and_testing_interview_graph.get_state(quality_and_testing_thread).values['sections']
        except (TypeError, AttributeError):
            print("No interview state to retrieve - check logs")
            combined_sections = []
            quality_and_testing_sections = []

        # Combine all sections
        all_sections = combined_sections + quality_and_testing_sections

        print("--Generating Final Report with Direct LLM Call--")
        # Generate comprehensive report for AI coding agents
        comprehensive_report = self._generate_final_file_report(all_sections)
        print("--Comprehensive Report Generated--")
        
        # Generate human-oriented file documentation
        print("--Generating Human-Oriented File Documentation--")
        human_report = self.generate_concise_integration_report()
        print("--Human-Oriented Documentation Generated--")
        
        # Close the complexity calculator
        self.complexity_calculator.close()

        # Return both reports
        return {
            "comprehensive_report": comprehensive_report,
            "human_report": human_report,
            # Keep old key for backward compatibility so callers won't break immediately
            "concise_report": human_report
        }

    def _generate_open_questions(self, file_path, documentation_content):
        """
        Generate a set of open questions about the file that would benefit from human developer input.
        These questions address aspects that are difficult for AI tools to infer from code alone.
        
        Args:
            file_path: Path to the file being documented
            documentation_content: Existing documentation content to avoid duplicate questions
            
        Returns:
            str: Markdown section containing open questions for human clarification
        """
        # Get filename for reference in the prompt
        filename = os.path.basename(file_path)
        
        # Create prompt for generating file-specific questions
        system_prompt = f"""You are analyzing the file '{filename}' to identify aspects that would benefit from human developer insight.

Your task: Generate 3-5 specific questions about this file that:
1. Address information AI coding tools can't easily infer from reading the code alone
2. Focus on design decisions, business logic rationale, or historical context specific to this file
3. Are not already answered in the existing documentation
4. Would genuinely help an AI coding tool understand this file better

THE QUESTIONS SHOULD:
- Be specific to this particular file, not generic questions
- Not ask for information that could be inferred from reading the code
- Focus on "why" decisions more than "what" functionality
- Address constraints, requirements, or goals that influenced the implementation
- Include questions about non-obvious edge cases or domain-specific knowledge

IMPORTANT:
- Generate questions that developers with contextual knowledge could answer to help AI tools
- Do not generate questions about code quality or patterns that are visible in the source
- Focus on business context, historical decisions, and intent that's not captured in comments
"""

        user_prompt = f"""Generate 3-5 high-value questions about the file "{filename}" that human developers should answer to provide context that AI tools can't discover from the code alone.

File path: {file_path}

Here is the existing documentation content (to avoid duplicate questions):
{documentation_content[:3000] if documentation_content else "No existing documentation"}

Format your response as a Markdown section titled "## Questions for Human Clarification".
"""
        
        try:
            # Use the large LLM for better question quality
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            response = self.large_llm.invoke(messages)
            questions_content = response.content.strip()
            
            # Make sure the response has the right section title
            if not questions_content.startswith("## Questions for Human Clarification"):
                questions_content = "## Questions for Human Clarification\n\n" + questions_content
            
            # Add a note about the purpose of these questions
            note = ("\n\n> Note: These questions are designed to capture contextual information that "
                   "AI coding tools cannot infer from the code alone. Human developers should provide answers "
                   "to improve the documentation and help AI coding tools better understand this file's "
                   "implementation details, design decisions, and business context.")
            
            questions_content += note
            
            return questions_content
        except Exception as e:
            logger.error(f"Error generating open questions for file {filename}: {e}")
            # Return a fallback set of questions
            return f"""## Questions for Human Clarification

1. What was the original business need or technical requirement that led to the creation of the file `{filename}`?

2. Are there any non-obvious constraints or requirements that influenced how this file was implemented?

3. What are the most important edge cases or unusual situations this code needs to handle that might not be immediately apparent from reading the source?

4. Are there any performance considerations or optimizations in this file that would be important to maintain when making changes?

5. What historical decisions or legacy requirements explain certain aspects of this file's implementation that might otherwise seem unusual?

> Note: These questions are designed to capture contextual information that AI coding tools cannot infer from the code alone. Human developers should provide answers to improve the documentation and help AI coding tools better understand this file's implementation details, design decisions, and business context.
"""

    def _generate_final_file_report(self, sections):
        """Generate the final report directly using the LLM"""
        # Format sections for the report
        formatted_sections = "\n\n".join([f"{section}" for section in sections])
        
        # Get dependency information in text format instead of a Mermaid diagram
        dependency_text = self._generate_dependency_text(self.file_path)
        
        # Get just the filename without the path
        filename = os.path.basename(self.file_path)

        # Create system content for generating the final report
        system_content = f"""You are an expert technical documentation compiler tasked with creating clear and comprehensive code documentation for a specific file. The documentation will be used by AI coding tools like Cursor to help developers work with this file correctly.

        High Level Description of the codebase: {self.topic}
        File Path: {self.file_path}

        You have been provided with analysis from three different specialists who reviewed this file. Your primary task is to explain how this file fits within the overall codebase architecture and its relationships with other components, followed by implementation details and coding standards.

        Please compile a well-structured documentation with the following sections:

        1. "File Purpose and Overview" (2-3 sentences):
           - A clear description of what this file does and its core purpose in the codebase.
           - The key problems it solves or functionality it provides.

        2. "Codebase Integration" (comprehensive, detailed section):
           - ARCHITECTURAL ROLE: How this file fits into the overall system architecture.
           - KEY RESPONSIBILITIES: The specific responsibilities this file has in the broader codebase context.
           - UPSTREAM DEPENDENCIES: Which modules/files this file depends on and exactly how they're used.
           - DOWNSTREAM DEPENDENTS: Which modules/files depend on this file and how they use it.
           - INTERFACES & INTERACTIONS: The main ways other code interacts with this file, including APIs, events, and data flows.
           - INITIALIZATION & LIFECYCLE: When and how this file is loaded, initialized, and used within the application flow.
           This should be the most detailed section, providing comprehensive information about the file's connections.
        
        3. "Dependency Information":
           - A text-based description of the file's dependencies and components.
           - Use the provided dependency information below.
           
        4. "File Structure" (bullet list):
           - List the key classes, functions, and data structures in this file.
           - Brief explanation of what each main component does and how they relate to each other.
           
        5. "Coding Rules and Guidelines" (numbered list):
           - Focus ONLY on codebase-specific rules and patterns unique to this file or project.
           - DO NOT include obvious programming best practices or standard conventions.
           - Include only specific patterns, naming conventions, and unique approaches required for this file.
           - If there are no significant specific rules beyond standard practices, keep this section very brief.
           
        6. "Anti-Patterns to Avoid" (numbered list):
           - Include ONLY file-specific anti-patterns that would not be obvious to an AI coding tool.
           - Focus on codebase-specific issues rather than general programming practices.
           - If there are no significant specific anti-patterns, keep this section very brief or note that standard practices apply.
           
        7. "Testing Requirements" (brief bullet list):
           - Focus on project-specific testing approaches, not general testing practices.
           - Only include if there are specific testing conventions for this file.

        When describing this file, refer to it as '@{filename}' instead of just the filename.

        Format your documentation for optimal use by AI tools:
        - Emphasize architectural relationships and codebase integration as the primary focus
        - Use clear, direct language and concrete examples
        - Provide specific file/module names when discussing dependencies and interactions
        - Include significant implementation details that affect how the file integrates with the rest of the codebase
        - Focus on codebase-specific insights rather than general programming principles
        - Be comprehensive about the file's place in the overall architecture

        The documentation should thoroughly explain how this file fits within the codebase architecture and ecosystem, with particular emphasis on its relationships, dependencies, and integration points.

        Source material:
        {formatted_sections}
        
        Dependency Information (Include this in the "Dependency Information" section):
        {dependency_text}"""

        # Generate the final report
        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(
                content="Create comprehensive documentation that primarily explains how this file integrates with the rest of the codebase, including its architectural role, dependencies, and relationships with other components. Then cover file-specific implementation details and any unique coding patterns.")
        ]

        # Invoke the large LLM to create the final report - complex reasoning required here
        final_report = self.large_llm.invoke(message_list)
        comprehensive_content = final_report.content
        
        # Generate open questions for human clarification
        open_questions = self._generate_open_questions(self.file_path, comprehensive_content)
        
        # Append open questions to the documentation
        comprehensive_content_with_questions = comprehensive_content + "\n\n" + open_questions
        
        # Create a brief description for the MDC header
        description_system_prompt = f"""Create a concise one-line description of the file '{self.file_path}'. 
        Focus on its primary purpose and role in the codebase. 
        Keep it under 100 characters and make it informative for AI tools."""
        
        description_message = [
            SystemMessage(content=description_system_prompt),
            HumanMessage(content=f"Describe the purpose of '@{filename}' in one short sentence.")
        ]
        
        # Use the large LLM for the one-line description as well so that all parts of
        # the AI-coding-tool documentation come from the same higher-quality model.
        description_response = self.large_llm.invoke(description_message)
        file_description = description_response.content.strip().strip('"').strip("'")
        
        # Limit description length and remove any newlines
        file_description = file_description[:100].replace('\n', ' ')
        
        # Get related files for the globs pattern
        related_files = self._identify_related_files(self.file_path)
        
        # Format globs pattern - always include the primary file
        if related_files:
            # If we have related files, include them in a comma-separated list without spaces
            globs_pattern = f"{self.file_path},{','.join(related_files)}"
        else:
            # Otherwise just use the primary file path
            globs_pattern = self.file_path
        
        # Create the MDC header
        mdc_header = f"""---
description: {file_description}
globs: {globs_pattern}
alwaysApply: false
---

"""
        
        # Prepend the header to the report
        final_report_with_header = mdc_header + comprehensive_content_with_questions

        return final_report_with_header

    def _identify_related_files(self, file_path):
        """
        Identify closely connected files to include in the globs pattern.
        Returns a list of file basenames that are closely related to the given file.
        """
        if not hasattr(self, 'complexity_calculator') or not self.complexity_calculator.driver:
            logger.warning("Cannot identify related files: Neo4j connection unavailable")
            return []
        
        try:
            with self.complexity_calculator.driver.session() as session:
                try:
                    # Use file-specific language category information
                    schema_type = self._detect_graph_type(session)
                    
                    # Get the relationship label based on the schema type
                    dependency_rel = "IMPORTS_FROM" if schema_type == 'javascript' else "DEPENDS_ON"
                    
                    # Query to find strongly related files
                    # Strong relationship means:
                    # 1. Files that this file directly depends on AND are depended on by this file (bidirectional relationship)
                    # 2. Files that frequently appear together with this file in imports
                    query = f"""
                    MATCH (m:MODULE {{file_path: $file_path}})
                    
                    // Find files with bidirectional dependency (strong connection)
                    OPTIONAL MATCH (m)-[:{dependency_rel}]->(dep:MODULE)-[:{dependency_rel}]->(m)
                    
                    // Find files that are directly imported
                    OPTIONAL MATCH (m)-[:{dependency_rel}]->(imp:MODULE)
                    
                    // Find files that directly import this module
                    OPTIONAL MATCH (dependent:MODULE)-[:{dependency_rel}]->(m)
                    
                    // Collect all relevant files
                    WITH m, 
                         collect(DISTINCT dep.file_path) AS bidirectional_deps,
                         collect(DISTINCT imp.file_path) AS imports,
                         collect(DISTINCT dependent.file_path) AS dependents
                    
                    RETURN 
                        bidirectional_deps,
                        imports,
                        dependents
                    """
                    
                    result = session.run(query, {"file_path": file_path})
                    record = result.single()
                    
                    if not record:
                        return []
                    
                    # Bidirectional dependencies are most important (highest priority)
                    bidirectional_deps = [path for path in record["bidirectional_deps"] if path]
                    
                    # Direct imports are next in priority
                    imports = [path for path in record["imports"] if path]
                    
                    # Direct dependents are last priority
                    dependents = [path for path in record["dependents"] if path]
                    
                    # Limit the number of related files (max 3-5)
                    # Prioritize bidirectional dependencies, then imports, then dependents
                    related_files = []
                    
                    # First add bidirectional dependencies (most important)
                    related_files.extend(bidirectional_deps[:2])
                    
                    # Then add most important direct imports (up to 2 more)
                    remaining = 4 - len(related_files)
                    if remaining > 0:
                        related_files.extend(imports[:remaining])
                    
                    # Finally add most important dependents if we still have space
                    remaining = 4 - len(related_files)
                    if remaining > 0:
                        related_files.extend(dependents[:remaining])
                    
                    return list(set(related_files))  # Remove duplicates
                    
                except Exception as e:
                    logger.error(f"Error identifying related files: {e}")
                    return []
        except Exception as e:
            logger.error(f"Error in Neo4j session for related files: {e}")
            return []

    def _generate_dependency_text(self, file_path):
        """
        Generate a text representation of the file's dependencies and components.
        This is a simpler alternative to the Mermaid diagram.
        
        Args:
            file_path: Path to the file to analyze
            
        Returns:
            String containing a text description of dependencies
        """
        fallback_text = f"File: {file_path}\nNo dependency information available."
        
        if not hasattr(self, 'complexity_calculator') or not self.complexity_calculator.driver:
            logger.warning("Cannot generate dependency text: Neo4j connection unavailable")
            return fallback_text
        
        try:
            with self.complexity_calculator.driver.session() as session:
                try:
                    # Use file-specific language category information
                    schema_type = self._detect_graph_type(session)
                    
                    # Get the relationship label based on the schema type
                    dependency_rel = "IMPORTS_FROM" if schema_type == 'javascript' else "DEPENDS_ON"
                    export_rel = "EXPORTS" if schema_type == 'javascript' else "REEXPORTS"
                    
                    # Log which schema type we're using
                    logger.info(f"Using schema type '{schema_type}' for dependency analysis of {file_path}")
                    
                    # Check if the module exists
                    module_query = """
                    MATCH (m:MODULE {file_path: $file_path})
                    RETURN m.file_path AS file_path
                    """
                    module_result = session.run(module_query, {"file_path": file_path})
                    if not module_result.peek():
                        logger.warning(f"File not found in knowledge graph: {file_path}")
                        return f"File: {file_path}\nNot found in knowledge graph."
                    
                    # Get all module relationships and components
                    comprehensive_query = f"""
                    MATCH (m:MODULE {{file_path: $file_path}})
                    
                    // Get direct module dependencies
                    OPTIONAL MATCH (m)-[dep_rel:{dependency_rel}]->(dep_module:MODULE)
                    
                    // Get modules that depend on this one
                    OPTIONAL MATCH (dep_on_m:MODULE)-[dep_on_rel:{dependency_rel}]->(m)
                    
                    // Get classes in this module
                    OPTIONAL MATCH (m)-[:CONTAINS]->(cls:CLASS)
                    
                    // Get functions in this module
                    OPTIONAL MATCH (m)-[:CONTAINS]->(func:FUNCTION)
                    
                    // Get exports or reexports if they exist
                    OPTIONAL MATCH (m)-[exp:{export_rel}]->(exp_item)
                    
                    RETURN 
                        m.file_path AS file_path,
                        // Dependencies
                        collect(DISTINCT dep_module.file_path) AS dependencies,
                        // Dependents
                        collect(DISTINCT dep_on_m.file_path) AS dependents,
                        // Classes
                        collect(DISTINCT cls.name) AS classes,
                        // Functions
                        collect(DISTINCT func.name) AS functions,
                        // Exports
                        collect(DISTINCT {{
                            type: CASE 
                                WHEN 'CLASS' IN labels(exp_item) THEN 'class'
                                WHEN 'FUNCTION' IN labels(exp_item) THEN 'function'
                                WHEN 'METHOD' IN labels(exp_item) THEN 'method'
                                ELSE 'module'
                            END,
                            name: exp_item.name
                        }}) AS exports
                    """
                    
                    try:
                        result = session.run(comprehensive_query, {"file_path": file_path})
                        record = result.single()
                        
                        # Prepare dependency data
                        dependencies = [dep for dep in record["dependencies"] if dep]
                        dependents = [dep for dep in record["dependents"] if dep]
                        classes = [cls for cls in record["classes"] if cls]
                        functions = [func for func in record["functions"] if func]
                        exports = [exp for exp in record["exports"] if exp.get("name")]
                        
                        # Start building the text representation
                        text_lines = [f"FILE: {file_path}"]
                        
                        # Add components
                        if classes:
                            text_lines.append("\nCLASSES:")
                        for cls in classes:
                                text_lines.append(f"- {cls}")
                        
                        if functions:
                            text_lines.append("\nFUNCTIONS:")
                        for func in functions:
                                text_lines.append(f"- {func}")
                        
                        # Add dependencies
                        if dependencies:
                            text_lines.append("\nDEPENDS ON:")
                        for dep in dependencies:
                                text_lines.append(f"- {dep}")
                        
                        # Add dependents
                        if dependents:
                            text_lines.append("\nDEPENDED ON BY:")
                        for dependent in dependents:
                                text_lines.append(f"- {dependent}")
                        
                        # Add exports
                        if exports:
                            text_lines.append("\nEXPORTS:")
                            for export in exports:
                                text_lines.append(f"- {export['name']} ({export['type']})")
                        
                        # If no relationships found
                        if not (dependencies or dependents or classes or functions or exports):
                            text_lines.append("\nNo dependencies or components found in the knowledge graph.")
                        
                        return "\n".join(text_lines)
                        
                    except Exception as query_error:
                        logger.error(f"Error in comprehensive query: {query_error}")
                        return f"File: {file_path}\nError retrieving dependency information."
                    
                except Exception as inner_e:
                    logger.error(f"Error during Neo4j query: {inner_e}")
                    return f"File: {file_path}\nError querying Neo4j database."
                
        except Exception as e:
            logger.error(f"Error generating dependency text: {e}")
            return fallback_text
    
    def generate_concise_integration_report(self):
        """
        Generate a comprehensive human-oriented documentation for the target file.
        Although historically labelled "concise", this report is now **fully detailed** and
        should explain the file's purpose, architecture role, dependencies, interfaces, and
        implementation highlights with sufficient depth for engineers to understand and work
        with the file effectively.  It deliberately omits the YAML front-matter header so that
        it can be stored as the human-readable `.md` variant without Meta information while the
        coding-tool `.mdc` variant keeps the header.

        Returns:
            str: Comprehensive human-oriented documentation in Markdown format (no header)
        """
        # Generate the dependency text for this file instead of a Mermaid diagram
        dependency_text = self._generate_dependency_text(self.file_path)
        
        # Create system content for generating the human-oriented documentation
        system_content = f"""
You are an expert technical documentation writer.

Your task: produce a **comprehensive, human-readable** Markdown document about the following file.

——————————————————————
High-Level Codebase Description: {self.topic}
Target File Path: {self.file_path}
——————————————————————

The documentation MUST include these sections (use the exact headings):

1. File Purpose and Overview
   • Provide a clear, 2-3 sentence explanation of *why this file exists* and *the primary problem/functionality* it addresses.

2. Architectural Integration
   • Explain *how* the file fits into the overall system architecture.
   • Detail **upstream dependencies** (what this file imports or relies on).
   • Detail **downstream dependents** (who calls or imports this file).
   • Describe key data flows, events, or APIs that connect this file with the rest of the codebase.

3. Interfaces & Public API
   • List exposed classes, functions, methods, or constants that other modules consume.
   • Briefly explain parameter expectations and return values where useful.

4. Internal Implementation Highlights
   • Summarise important algorithms, design patterns, or tricky logic blocks inside the file.
   • Call out performance-critical sections or notable edge-case handling.

5. Dependency Information
   • Include the dependency information provided below verbatim.

6. Configuration & Constants (if any)
   • Describe environment variables, config files, or constants the file reads.

7. Error Handling & Edge Cases
   • Summarise how the file deals with failures or unusual inputs.

8. Testing & Quality Notes
   • Describe any specific tests, fixtures, or coverage expectations for this file.

9. Anti-Patterns to Avoid
   • List file-specific pitfalls that contributors should avoid.

10. Security or Privacy Considerations (if any)

Formatting Requirements:
• Use Markdown headings (##) and lists for readability.
• Keep line length moderate (≤ 120 chars).
• Do NOT include YAML front-matter.

Dependency Information:
{dependency_text}
"""

        # Generate the integration report
        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(
                content="Create a detailed overview of this file that explains how it integrates with the rest of the codebase.")
        ]

        # Invoke the LLM to create the report
        integration_report = self.large_llm.invoke(message_list)
        report_content = integration_report.content
        
        # Generate open questions for human clarification
        open_questions = self._generate_open_questions(self.file_path, report_content)
        
        # Append open questions to the report
        final_report = report_content + "\n\n" + open_questions
        
        return final_report
    
    def _detect_graph_type(self, session):
        """
        Detect whether we're dealing with a Python or JavaScript/TypeScript knowledge graph.
        Uses file-specific language category if available, otherwise falls back to global language type.
        
        Args:
            session: Neo4j session
            
        Returns:
            str: 'python' or 'javascript'
        """
        # Use file-specific language category if available
        if self.language_category:
            if self.language_category == 'javascript':
                return 'javascript'
            elif self.language_category == 'python':
                return 'python'
        
        # Otherwise fall back to global language type
        return get_language_type()

    def _run_interview(self, graph, analyst, thread, max_turns=6):
        """Run a single interview with the specified analyst"""
        # Create initial state for the interview
        initial_state = {
            "analyst": analyst,
            "topic": self.topic,
            "max_num_turns": max_turns,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": []
        }

        # Print start of this interview
        print(f"--Running {analyst.role} Interview with {max_turns} max turns--")

        # Run the interview
        for event in graph.stream(
                initial_state,
                thread,
                stream_mode="values",
        ):
            node_name = next(iter(event.keys()))

        print(f"--Completed {analyst.role} Interview--")

class FileComplexityCalculator:
    """Calculates complexity metrics for files in the codebase using Neo4j data"""
    
    def __init__(self):
        """Initialize the complexity calculator with Neo4j connection"""
        try:
            self.driver = get_neo4j_driver(
                os.environ.get('NEO4J_URI'),
                os.environ.get('NEO4J_USER'),
                os.environ.get('NEO4J_PASSWORD'),
            )
            if self.driver is None:
                raise RuntimeError("Unable to establish Neo4j connection for FileComplexityCalculator")
            self._verify_connection()
        except Exception as e:
            print(f"Failed to initialize Neo4j connection for complexity analysis: {e}")
            self.driver = None
    
    def _verify_connection(self):
        """Verify database connection is working"""
        try:
            with self.driver.session() as session:
                session.run("RETURN 1")
        except Exception as e:
            print(f"Database connection test failed: {e}")
            raise
    
    def calculate_file_complexity(self, file_path: str) -> Dict:
        """
        Calculate complexity metrics for a specific file
        
        Args:
            file_path: The path of the file to analyze
            
        Returns:
            Dictionary with complexity metrics
        """
        if not self.driver:
            return self._fallback_complexity(file_path)
        
        try:
            with self.driver.session() as session:
                # Query Neo4j for file module data
                query = """
                MATCH (m:MODULE {file_path: $file_path})
                OPTIONAL MATCH (m)-[:DEPENDS_ON]->(dep)
                WITH m, count(dep) AS dependencies_count
                OPTIONAL MATCH (dep_on)-[]->(m)
                RETURN m.file_path AS file_path,
                       m.code AS code,
                       dependencies_count,
                       count(dep_on) AS dependents_count
                """
                result = session.run(query, {"file_path": file_path})
                record = result.single()
                
                if not record:
                    return self._fallback_complexity(file_path)
                
                code = record["code"] or ""
                dependencies = record["dependencies_count"] or 0
                dependents = record["dependents_count"] or 0
                
                # Calculate metrics
                metrics = self._calculate_code_metrics(code)
                metrics.update({
                    "dependencies_count": dependencies,
                    "dependents_count": dependents,
                    "dependency_ratio": dependents / max(dependencies, 1)
                })
                
                # Get method complexities
                method_complexities = self._get_method_complexities(session, file_path)
                metrics["method_complexities"] = method_complexities
                
                # Calculate a normalized complexity score (0-100)
                metrics["complexity_score"] = self._calculate_complexity_score(metrics)
                
                return metrics
                
        except Exception as e:
            logger.error(f"Error calculating complexity for {file_path}: {e}")
            return self._fallback_complexity(file_path)
    
    def _get_method_complexities(self, session, file_path):
        """Get cyclomatic complexity for individual methods"""
        try:
            # Query for methods/functions in this file
            query = """
            MATCH (m:MODULE {file_path: $file_path})
            OPTIONAL MATCH (m)-[:CONTAINS]->(func:FUNCTION)
            OPTIONAL MATCH (m)-[:CONTAINS]->(cls:CLASS)-[:HAS_METHOD]->(method:METHOD)
            WITH collect(func) + collect(method) AS code_units
            UNWIND code_units AS unit
            RETURN unit.name AS name, unit.code AS code
            """
            
            results = session.run(query, {"file_path": file_path})
            
            method_complexities = []
            for record in results:
                name = record["name"]
                code = record["code"] or ""
                
                if code:
                    complexity = self._estimate_cyclomatic_complexity(code)
                    method_complexities.append({
                        "name": name,
                        "code_length": len(code.splitlines()),
                        "cyclomatic_complexity": complexity
                    })
            
            return sorted(method_complexities, key=lambda x: x["cyclomatic_complexity"], reverse=True)
            
        except Exception as e:
            print(f"Error getting method complexities: {e}")
            return []
    
    def _estimate_cyclomatic_complexity(self, code):
        """
        Estimate cyclomatic complexity for a code snippet
        Formula: Cyclomatic Complexity = E - N + 2P where:
        - E = number of edges
        - N = number of nodes
        - P = number of connected components (usually 1)
        
        Simplified as: 1 + decision points
        """
        # Count decision points in code
        decision_patterns = [
            r'\bif\b',          # if statements
            r'\belse if\b',     # else if statements
            r'\belif\b',        # Python elif
            r'\bcase\b',        # switch/case
            r'\bcatch\b',       # try/catch
            r'\bwhile\b',       # while loops
            r'\bfor\b',         # for loops
            r'\b&&\b',          # logical AND
            r'\|\|',            # logical OR
            r'\?',              # ternary operator
            r'\band\b',         # Python 'and'
            r'\bor\b'           # Python 'or'
        ]
        
        # Count decisions
        decision_count = 0
        for pattern in decision_patterns:
            matches = re.findall(pattern, code)
            decision_count += len(matches)
        
        # Calculate complexity (1 + decision points)
        return 1 + decision_count
    
    def _calculate_code_metrics(self, code):
        """Calculate various code metrics from source code"""
        if not code:
            return {
                "lines_of_code": 0,
                "empty_lines": 0,
                "comment_lines": 0,
                "avg_line_length": 0,
                "max_line_length": 0,
                "nesting_depth": 0
            }
        
        lines = code.splitlines()
        total_lines = len(lines)
        
        # Count empty lines
        empty_lines = sum(1 for line in lines if not line.strip())
        
        # Count comment lines (simple heuristic)
        comment_lines = sum(1 for line in lines if line.strip().startswith(('#', '//', '/*', '*')))
        
        # Line length metrics
        line_lengths = [len(line) for line in lines if line.strip()]
        avg_line_length = sum(line_lengths) / max(len(line_lengths), 1)
        max_line_length = max(line_lengths) if line_lengths else 0
        
        # Estimate max nesting depth
        max_nesting = self._estimate_max_nesting(code)
        
        return {
            "lines_of_code": total_lines,
            "empty_lines": empty_lines,
            "comment_lines": comment_lines,
            "avg_line_length": avg_line_length,
            "max_line_length": max_line_length,
            "nesting_depth": max_nesting
        }
    
    def _estimate_max_nesting(self, code):
        """Estimate maximum nesting depth in code"""
        lines = code.splitlines()
        max_indent = 0
        current_indent = 0
        
        for line in lines:
            if not line.strip():
                continue
                
            # Count leading spaces/tabs
            indent = len(line) - len(line.lstrip())
            
            # Approximate indent level (assuming 4 spaces per level)
            indent_level = indent // 4
            
            if indent_level > max_indent:
                max_indent = indent_level
        
        return max_indent
    
    def _calculate_complexity_score(self, metrics):
        """Calculate normalized complexity score (0-100) from metrics"""
        scores = []
        
        # Score based on lines of code (more lines = higher complexity)
        loc = metrics["lines_of_code"]
        loc_score = min(100, (loc / 1000) * 100)  # 1000+ lines = max score
        scores.append(loc_score * 0.15)  # 15% weight
        
        # Score based on nesting depth
        nesting = metrics["nesting_depth"]
        nesting_score = min(100, (nesting / 5) * 100)  # 5+ levels = max score
        scores.append(nesting_score * 0.2)  # 20% weight
        
        # Score based on method complexity
        method_scores = [min(100, (m["cyclomatic_complexity"] / 15) * 100) for m in metrics.get("method_complexities", [])]
        avg_method_score = sum(method_scores) / max(len(method_scores), 1)
        scores.append(avg_method_score * 0.4)  # 40% weight
        
        # Score based on dependency complexity
        dependency_score = min(100, (metrics["dependencies_count"] + metrics["dependents_count"]) * 5)
        scores.append(dependency_score * 0.25)  # 25% weight
        
        # Calculate final score
        return sum(scores)
    
    def _fallback_complexity(self, file_path):
        """Return fallback complexity when Neo4j is not available"""
        return {
            "lines_of_code": 0,
            "complexity_score": 50,  # Default medium complexity
            "method_complexities": [],
            "dependencies_count": 0,
            "dependents_count": 0,
            "dependency_ratio": 1.0,
            "error": "Could not calculate complexity: Neo4j connection unavailable"
        }
    
    def relative_file_complexity(self, file_paths):
        """
        Calculate relative complexity of files compared to each other
        
        Args:
            file_paths: List of file paths to compare
            
        Returns:
            Dictionary mapping file paths to their relative complexity rank (1-5)
        """
        # Calculate complexity for each file
        complexities = {}
        for file_path in file_paths:
            metrics = self.calculate_file_complexity(file_path)
            complexities[file_path] = metrics["complexity_score"]
        
        # Rank files by complexity
        sorted_files = sorted(complexities.items(), key=lambda x: x[1])
        
        # Divide into 5 complexity levels
        num_files = len(sorted_files)
        if num_files <= 5:
            # Simple case: each file gets its own rank
            ranks = {file: rank + 1 for rank, (file, _) in enumerate(sorted_files)}
        else:
            # Group files into 5 complexity ranks
            ranks = {}
            for i, (file, _) in enumerate(sorted_files):
                # Calculate rank (1-5) based on position in sorted list
                rank = min(5, max(1, int((i / num_files) * 5) + 1))
                ranks[file] = rank
        
        return ranks
    
    def determine_interview_turns(self, file_path, min_turns=2, max_turns=6):
        """
        Determine number of interview turns based on file complexity
        
        Args:
            file_path: Path to the file
            min_turns: Minimum number of turns
            max_turns: Maximum number of turns
            
        Returns:
            Dictionary with recommended turn counts for each analyst
        """
        # Calculate file complexity
        metrics = self.calculate_file_complexity(file_path)
        complexity_score = metrics["complexity_score"]
        
        # Normalize complexity to 0-1 range
        normalized_complexity = min(1.0, complexity_score / 100)
        
        # Classify complexity into three categories - only truly complex files should get more questions
        # Low complexity: 0-0.6
        # Medium complexity: 0.6-0.8
        # High complexity: 0.8-1.0
        complexity_category = "low"
        if normalized_complexity > 0.8:
            complexity_category = "high"
        elif normalized_complexity > 0.6:
            complexity_category = "medium"
            
        # Calculate turns for each analyst type based on complexity category
        turns = {}
        
        # File Content and Integration Specialist (2-4 questions)
        if complexity_category == "high":
            turns["combined"] = 4  # Maximum questions for high complexity
        elif complexity_category == "medium":
            turns["combined"] = 3  # Medium number for medium complexity
        else:
            turns["combined"] = 2  # Minimum questions for low complexity
            
        # Quality and Testing Engineer (1-2 questions)
        if complexity_category == "high":
            turns["quality_and_testing"] = 2  # Maximum questions for high complexity
        else:
            turns["quality_and_testing"] = 1  # Minimum questions for low/medium complexity
        
        # For backward compatibility, keep file_content and relationship entries
        turns["file_content"] = 1
        turns["relationship"] = turns["combined"] - 1
        
        # Only log full complexity details once and only for critical complexity information
        logger.info(f"File complexity: {self.calculate_file_complexity(file_path)['complexity_score']}/100")
        return turns
    
    def close(self):
        """Close Neo4j connection"""
        if self.driver:
            self.driver.close()