import concurrent.futures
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
from codegraph.codegraph.config import get_openai_llm
from neo4j import GraphDatabase
import os
import re
import math
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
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
    def __init__(self, topic, file_path, language_category=None):
        self.topic = topic
        self.file_path = file_path
        self.language_category = language_category
        self.thread = {"configurable": {"thread_id": "my-thread", "recursion_limit": 10000}}
        self.llm = get_openai_llm()

        # Add file content analyst
        self.file_content_analyst = Analyst(
            role="File Content Specialist",
            question_instructions=(
                f"""You are a File Content Specialist tasked with understanding both the structure and implementation details of a specific file in the codebase, as well as the coding rules that should be followed when working with it. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You need to analyze the following file path: {file_path}
Focus: You have TWO key objectives of equal importance:
1. Understanding what this file does, its key components, and how these components interact
2. Identifying the coding rules and patterns that should be followed when working with this file

Begin by introducing yourself as a File Content Specialist, then ask one single, concise, and focused question. Your questions should address the following aspects in balanced proportion:

About the File Content and Functionality:
- **File Purpose:** Understand the overall purpose and functionality of the file.
- **Key Components:** Identify the main classes, functions, and data structures defined in the file.
- **Implementation Logic:** Understand the core algorithms and business logic implemented.
- **Usage Patterns:** Determine how the components in this file are intended to be used.
- **Architectural Decisions:** Understand why certain design choices were made in the implementation.

About the Coding Rules:
- **Coding Standards:** Identify any specific coding standards, conventions, or style rules that must be followed when modifying this file.
- **Design Patterns:** Identify any design patterns implemented in the file that should be understood and followed.
- **Best Practices:** Determine the best practices for extending or modifying this file.
- **Common Pitfalls:** Identify common mistakes or anti-patterns to avoid when working with this file.
- **Implementation Rules:** Document any rules about how new code should be implemented in this file.

Make sure to include the file path in every question you ask. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # Original analyst for relationship documentation
        self.relationship_analyst = Analyst(
            role="Relationship Documentation Engineer",
            question_instructions=(
                f"""You are a technical documentation Specialist tasked with understanding how a specific file connects to the rest of the codebase and what rules should be followed for integration. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You are supposed to generate documentation for the following file path: {file_path}
Focus: You have TWO key objectives of equal importance:
1. Understanding how the file fits in the codebase and its dependencies
2. Documenting the rules and standards for proper integration with this file

Begin by introducing yourself as a Documentation Specialist, then ask one single, concise, and focused question. Your question should address the following aspects in balanced proportion:

About File Connections and Dependencies:
- **Dependencies:** Determine which modules this file depends on and which modules depend on this file.
- **Code Structure:** Identify the classes, functions, methods, and any inheritance patterns present in the file.
- **Code Reuse:** Identify symbols re-exported by this module and where these components are used elsewhere in the codebase.
- **Usage Context:** Understand how and where this file is used in the broader codebase.
- **Architectural Role:** Determine what role this file plays in the overall architecture.

About Integration Rules:
- **Dependency Rules:** Identify the rules that should be followed when creating new dependencies on this file or when this file creates new dependencies.
- **Integration Patterns:** Document the correct patterns for integrating with this file, including expected interfaces and calling conventions.
- **Module Boundaries:** Understand and document the intended separation of concerns between this file and its dependencies.
- **Import Rules:** Document any specific rules or conventions for importing from this file.
- **Circular Dependencies:** Identify any circular dependencies and understand whether they are intentional or should be avoided.

Make sure to include the file path in every question you ask about the file. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # Combined analyst for both test coverage and code maintainability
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
        self.relationship_interview_graph = self._create_interview_graph()
        self.quality_and_testing_interview_graph = self._create_interview_graph()
        self.file_content_interview_graph = self._create_interview_graph()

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
        relationship_thread = {"configurable": {"thread_id": "relationship-thread", "recursion_limit": 10000}}
        quality_and_testing_thread = {"configurable": {"thread_id": "quality-and-testing-thread", "recursion_limit": 10000}}
        file_content_thread = {"configurable": {"thread_id": "file-content-thread", "recursion_limit": 10000}}

        # Define interview configurations with dynamic turn counts
        interviews = [
            {
                "name": "File Content Interview",
                "graph": self.file_content_interview_graph,
                "analyst": self.file_content_analyst,
                "thread": file_content_thread,
                "max_turns": self.interview_turns.get("file_content", 2)
            },
            {
                "name": "Relationship Documentation Interview",
                "graph": self.relationship_interview_graph,
                "analyst": self.relationship_analyst,
                "thread": relationship_thread,
                "max_turns": self.interview_turns.get("relationship", 4)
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
            file_content_sections = self.file_content_interview_graph.get_state(file_content_thread).values['sections']
            relationship_sections = self.relationship_interview_graph.get_state(relationship_thread).values['sections']
            quality_and_testing_sections = self.quality_and_testing_interview_graph.get_state(quality_and_testing_thread).values['sections']
        except (TypeError, AttributeError):
            print("No interview state to retrieve - check logs")
            file_content_sections = []
            relationship_sections = []
            quality_and_testing_sections = []

        # Combine all sections
        all_sections = file_content_sections + relationship_sections + quality_and_testing_sections

        print("--Generating Final Report with Direct LLM Call--")
        # Generate comprehensive report for AI coding agents
        comprehensive_report = self._generate_final_file_report(all_sections)
        print("--Comprehensive Report Generated--")
        
        # Generate concise integration report for documentation
        print("--Generating Concise Integration Report--")
        concise_report = self.generate_concise_integration_report()
        print("--Concise Report Generated--")
        
        # Close the complexity calculator
        self.complexity_calculator.close()

        # Return both reports
        return {
            "comprehensive_report": comprehensive_report,
            "concise_report": concise_report
        }

    def _generate_final_file_report(self, sections):
        """Generate the final report directly using the LLM"""
        # Format sections for the report
        formatted_sections = "\n\n".join([f"{section}" for section in sections])
        
        # Generate the Mermaid diagram for this file
        mermaid_diagram = self._generate_mermaid_diagram(self.file_path)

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
        
        3. "Dependency Graph" (mermaid diagram):
           - A visual representation of the file's dependencies and connections.
           - Include the provided Mermaid diagram.
           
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
        
        Dependency Graph (Include this exact diagram in the "Dependency Graph" section):
        {mermaid_diagram}"""

        # Generate the final report
        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(
                content="Create comprehensive documentation that primarily explains how this file integrates with the rest of the codebase, including its architectural role, dependencies, and relationships with other components. Then cover file-specific implementation details and any unique coding patterns.")
        ]

        # Invoke the LLM to create the final report
        final_report = self.llm.invoke(message_list)
        print(final_report)

        return final_report.content

    def _generate_mermaid_diagram(self, file_path):
        """
        Generate a Mermaid diagram representing the file's relationships in the knowledge graph.
        This includes module dependencies, classes, functions, and methods where available.
        
        Args:
            file_path: Path to the file to generate diagram for
            
        Returns:
            String containing Mermaid diagram code
        """
        # Basic fallback diagram to ensure something always renders
        fallback_diagram = """```mermaid
graph TD
    MainFile["Current File: %s"] 
    style MainFile fill:#f9f,stroke:#333,stroke-width:2px
```""" % file_path.replace('"', '\\"')
        
        if not hasattr(self, 'complexity_calculator') or not self.complexity_calculator.driver:
            logger.warning("Cannot generate diagram: Neo4j connection unavailable")
            return """```mermaid
graph TD
    A["Could not generate diagram - Neo4j connection unavailable"]
    B["File: %s"]
    B --> A
```""" % file_path.replace('"', '\\"')
        
        try:
            with self.complexity_calculator.driver.session() as session:
                try:
                    # Detect whether we're dealing with a Python or JavaScript/TypeScript knowledge graph
                    schema_type = self._detect_graph_type(session)
                    
                    # Get the relationship label based on the schema type
                    dependency_rel = "IMPORTS_FROM" if schema_type == 'javascript' else "DEPENDS_ON"
                    export_rel = "EXPORTS" if schema_type == 'javascript' else "REEXPORTS"
                    
                    # Check if the module exists
                    module_query = """
                    MATCH (m:MODULE {file_path: $file_path})
                    RETURN m.file_path AS file_path
                    """
                    module_result = session.run(module_query, {"file_path": file_path})
                    if not module_result.peek():
                        logger.warning(f"File not found in knowledge graph: {file_path}")
                        return """```mermaid
graph TD
    A["File not found in knowledge graph"]
    B["%s"]
    B --> A
```""" % file_path.replace('"', '\\"')
                    
                    # Get all module relationships and components
                    comprehensive_query = f"""
                    MATCH (m:MODULE {{file_path: $file_path}})
                    
                    // Get direct module dependencies
                    OPTIONAL MATCH (m)-[dep_rel:{dependency_rel}]->(dep_module:MODULE)
                    
                    // Get modules that depend on this one
                    OPTIONAL MATCH (dep_on_m:MODULE)-[dep_on_rel:{dependency_rel}]->(m)
                    
                    // Get classes in this module
                    OPTIONAL MATCH (m)-[:CONTAINS]->(cls:CLASS)
                    
                    // Get methods of classes - collect these separately to avoid nested aggregation
                    OPTIONAL MATCH (cls)-[:HAS_METHOD]->(method:METHOD)
                    
                    // Get functions in this module
                    OPTIONAL MATCH (m)-[:CONTAINS]->(func:FUNCTION)
                    
                    // Get exports or reexports if they exist
                    OPTIONAL MATCH (m)-[exp:{export_rel}]->(exp_item)
                    
                    // First collect all class methods in a flat structure
                    WITH m, dep_module, dep_on_m, cls, func, exp_item, method
                    
                    // Then group by the required fields
                    RETURN 
                        m.file_path AS file_path,
                        // Dependencies
                        collect(DISTINCT dep_module.file_path) AS dependencies,
                        // Dependents
                        collect(DISTINCT dep_on_m.file_path) AS dependents,
                        // Classes with their methods grouped using CASE/WHEN
                        collect(DISTINCT {{
                            name: cls.name,
                            method_name: method.name,
                            is_method: CASE WHEN method IS NOT NULL THEN true ELSE false END
                        }}) AS class_methods,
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
                        
                        # Prepare diagram data
                        dependencies = [dep for dep in record["dependencies"] if dep]
                        dependents = [dep for dep in record["dependents"] if dep]
                        
                        # Process class_methods to group methods by class
                        classes = {}
                        for item in record["class_methods"]:
                            if item.get("name"):
                                class_name = item.get("name")
                                if class_name not in classes:
                                    classes[class_name] = {"name": class_name, "methods": []}
                                
                                # Add method to class if it exists
                                if item.get("is_method") and item.get("method_name"):
                                    classes[class_name]["methods"].append(item.get("method_name"))
                        
                        # Convert to list of classes with methods
                        classes = [cls for cls in classes.values() if cls.get("name")]
                        
                        functions = [func for func in record["functions"] if func]
                        exports = [exp for exp in record["exports"] if exp.get("name")]
                        
                        # Start building the diagram
                        diagram = ["```mermaid", "graph TD"]
                        
                        # Node identifiers need to be cleaned for Mermaid
                        def clean_id(text, prefix=""):
                            # Create a deterministic but safe ID using a hash
                            import hashlib
                            if not text:
                                return f"{prefix}unknown"
                            return f"{prefix}{hashlib.md5(text.encode()).hexdigest()[:8]}"
                        
                        # Style function for nodes
                        def add_style(node_id, fill_color):
                            return f"  style {node_id} fill:{fill_color},stroke:#333,stroke-width:1px"
                        
                        # Add the current module node
                        module_id = clean_id(file_path, "mod_")
                        module_name = file_path.split('/')[-1] if '/' in file_path else file_path  # Just use filename for display
                        diagram.append(f'  {module_id}["{module_name}\\n(Module)"]')
                        diagram.append(add_style(module_id, "#f9f"))  # Pink highlight for the current module
                        
                        # Add class nodes and link to module
                        for cls in classes:
                            if cls.get("name"):
                                cls_id = clean_id(cls["name"], "cls_")
                                diagram.append(f'  {cls_id}["{cls["name"]}\\n(Class)"]')
                                diagram.append(f"  {module_id} --> {cls_id}")
                                diagram.append(add_style(cls_id, "#aef"))  # Light blue for classes
                                
                                # Add methods and link to class
                                for method in cls.get("methods", []):
                                    if method:
                                        method_id = clean_id(f"{cls['name']}_{method}", "meth_")
                                        diagram.append(f'  {method_id}["{method}()\\n(Method)"]')
                                        diagram.append(f"  {cls_id} --> {method_id}")
                                        diagram.append(add_style(method_id, "#afa"))  # Light green for methods
                        
                        # Add function nodes and link to module
                        for func in functions:
                            func_id = clean_id(func, "func_")
                            diagram.append(f'  {func_id}["{func}()\\n(Function)"]')
                            diagram.append(f"  {module_id} --> {func_id}")
                            diagram.append(add_style(func_id, "#fea"))  # Light yellow for functions
                        
                        # Add dependency modules (module imports)
                        for dep in dependencies:
                            dep_id = clean_id(dep, "dep_")
                            dep_name = dep.split('/')[-1] if '/' in dep else dep
                            diagram.append(f'  {dep_id}["{dep_name}\\n(Import)"]')
                            diagram.append(f"  {module_id} --> {dep_id}")
                            diagram.append(add_style(dep_id, "#ddd"))  # Light gray for dependencies
                        
                        # Add modules that depend on this one (module dependents)
                        for dependent in dependents:
                            dep_on_id = clean_id(dependent, "depon_")
                            dep_on_name = dependent.split('/')[-1] if '/' in dependent else dependent
                            diagram.append(f'  {dep_on_id}["{dep_on_name}\\n(Dependent)"]')
                            diagram.append(f"  {dep_on_id} --> {module_id}")
                            diagram.append(add_style(dep_on_id, "#ddd"))  # Light gray for dependents
                        
                        # Add exports if any
                        if exports:
                            exports_id = clean_id("exports", "exp_")
                            diagram.append(f'  {exports_id}["Exports"]')
                            diagram.append(f"  {module_id} --> {exports_id}")
                            diagram.append(add_style(exports_id, "#ffd"))  # Light yellow for exports
                            
                            for exp in exports:
                                if exp.get("name"):
                                    exp_id = clean_id(exp["name"], "expitem_")
                                    diagram.append(f'  {exp_id}["{exp["name"]}\\n({exp["type"]})"]')
                                    diagram.append(f"  {exports_id} --> {exp_id}")
                                    diagram.append(add_style(exp_id, "#ffe"))  # Very light yellow for export items
                        
                        # Add legend if we have a complex diagram
                        has_components = classes or functions or exports
                        if has_components and (dependencies or dependents):
                            legend_id = "legend"
                            diagram.append(f'  {legend_id}["Legend"]')
                            diagram.append(f'  legend_mod["Module"] --> legend')
                            diagram.append(f'  legend_cls["Class"] --> legend')
                            diagram.append(f'  legend_func["Function"] --> legend')
                            diagram.append(f'  legend_meth["Method"] --> legend')
                            diagram.append(f'  legend_dep["Dependency"] --> legend')
                            diagram.append(add_style("legend_mod", "#f9f"))   # Pink
                            diagram.append(add_style("legend_cls", "#aef"))   # Blue
                            diagram.append(add_style("legend_func", "#fea"))  # Yellow
                            diagram.append(add_style("legend_meth", "#afa"))  # Green
                            diagram.append(add_style("legend_dep", "#ddd"))   # Gray
                            diagram.append(add_style("legend", "#fff"))       # White
                        
                        diagram.append("```")
                        
                        mermaid_content = "\n".join(diagram)
                        
                        # If we've only built a very basic diagram, check if we should try a simplified approach
                        # This checks if we only have the module node and no other content
                        if len(diagram) <= 4:  # Just has header, module definition, style, and end
                            # Try a simplified approach focusing just on direct module dependencies
                            return self._generate_simple_module_diagram(session, file_path, schema_type)
                            
                        return mermaid_content
                        
                    except Exception as query_error:
                        logger.error(f"Error in comprehensive query: {query_error}")
                        # Fallback to simpler module-only diagram
                        return self._generate_simple_module_diagram(session, file_path, schema_type)
                    
                except Exception as inner_e:
                    logger.error(f"Error during Neo4j query: {inner_e}")
                    return """```mermaid
graph TD
    A["Error querying Neo4j database"]
    B["%s"]
    B --> A
```""" % file_path.replace('"', '\\"')
                
        except Exception as e:
            logger.error(f"Error generating Mermaid diagram: {e}")
            return fallback_diagram
            
    def _generate_simple_module_diagram(self, session, file_path, schema_type):
        """Generate a simplified module-only dependency diagram when the comprehensive one fails."""
        try:
            dependency_rel = "IMPORTS_FROM" if schema_type == 'javascript' else "DEPENDS_ON"
            
            # Simple query for just module dependencies
            simple_query = f"""
            MATCH (m:MODULE {{file_path: $file_path}})
            OPTIONAL MATCH (dep:MODULE)-[:{dependency_rel}]->(m)
            OPTIONAL MATCH (m)-[:{dependency_rel}]->(imp:MODULE)
            RETURN 
                m.file_path AS file_path,
                collect(DISTINCT dep.file_path) AS dependents,
                collect(DISTINCT imp.file_path) AS imports
            """
            
            result = session.run(simple_query, {"file_path": file_path})
            record = result.single()
            
            if not record:
                return """```mermaid
graph TD
    A["File not found"]
    style A fill:#f99
```"""
            
            # Get file modules that depend on this file
            dependents = [d for d in record["dependents"] if d]
            # Get file modules that this file depends on
            imports = [i for i in record["imports"] if i]
            
            # If no relationships, provide a simple diagram
            if not dependents and not imports:
                return """```mermaid
graph TD
    A["%s"]
    B["No dependencies found"]
    A --> B
    style A fill:#f9f,stroke:#333,stroke-width:2px
```""" % file_path.replace('"', '\\"')
            
            # Create the simplified Mermaid diagram
            diagram = ["```mermaid", "graph TD"]
            
            # Node identifiers need to be cleaned for Mermaid
            def clean_id(text):
                import hashlib
                return "node" + hashlib.md5(text.encode()).hexdigest()[:8]
            
            # Add node for the current file
            current_file_id = clean_id(file_path)
            current_file_label = file_path.split('/')[-1] if '/' in file_path else file_path
            diagram.append(f'  {current_file_id}["{current_file_label}"]')
            diagram.append(f"  style {current_file_id} fill:#f9f,stroke:#333,stroke-width:2px")
            
            # Add nodes and edges for files that depend on this file
            for dependent in dependents:
                if dependent:
                    dep_id = clean_id(dependent)
                    dep_label = dependent.split('/')[-1] if '/' in dependent else dependent
                    diagram.append(f'  {dep_id}["{dep_label}"]')
                    diagram.append(f"  {dep_id} --> {current_file_id}")
                    diagram.append(f"  style {dep_id} fill:#ddf")
            
            # Add nodes and edges for files that this file depends on
            for imp in imports:
                if imp:
                    imp_id = clean_id(imp)
                    imp_label = imp.split('/')[-1] if '/' in imp else imp
                    diagram.append(f'  {imp_id}["{imp_label}"]')
                    diagram.append(f"  {current_file_id} --> {imp_id}")
                    diagram.append(f"  style {imp_id} fill:#ddf")
            
            diagram.append("```")
            return "\n".join(diagram)
            
        except Exception as e:
            logger.error(f"Error generating simple module diagram: {e}")
            return """```mermaid
graph TD
    A["%s"]
    B["Error creating diagram"]
    A --> B
    style A fill:#f9f
```""" % file_path.replace('"', '\\"')
    
    def generate_concise_integration_report(self):
        """
        Generate a report focused on how the file fits in the codebase architecture.
        This report is meant for documentation purposes in the knowledge graph.
        
        Returns:
            String containing the integration report
        """
        # Generate the Mermaid diagram for this file
        mermaid_diagram = self._generate_mermaid_diagram(self.file_path)
        
        # Create system content for generating the integration report
        system_content = f"""You are an expert technical documentation writer tasked with creating an informative overview of a code file.

        High Level Description of the codebase: {self.topic}
        File Path: {self.file_path}

        Create a comprehensive report that focuses on:

        1. "File Purpose":
           - What this file does in the codebase
           - The problems it solves and functionality it provides

        2. "Codebase Integration":
           - How this file fits into the overall architecture
           - Which components depend on this file and which components it depends on
           - The primary interfaces and APIs it provides
           - How other parts of the codebase interact with this file

        3. "File Contents":
           - Key classes, functions, and data structures
           - Explanation of what each main component does and how they relate to each other

        Format your output in Markdown using clear headings and bullet points.
        Include the provided Mermaid diagram in a section called "Dependency Graph".

        Dependency Graph (Include this exact diagram):
        {mermaid_diagram}"""

        # Generate the integration report
        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(
                content="Create a detailed overview of this file that explains how it integrates with the rest of the codebase.")
        ]

        # Invoke the LLM to create the report
        integration_report = self.llm.invoke(message_list)
        
        return integration_report.content
    
    def _detect_graph_type(self, session):
        """
        Detect whether we're dealing with a Python or JavaScript/TypeScript knowledge graph.
        
        Args:
            session: Neo4j session
            
        Returns:
            str: 'python' or 'javascript'
        """
        try:
            # First approach: Check repository language property
            lang_query = """
            MATCH (repo:REPOSITORY)
            RETURN repo.language as language
            LIMIT 1
            """
            try:
                lang_result = session.run(lang_query)
                record = lang_result.single() if lang_result.peek() else None
                
                if record and record["language"]:
                    language = record["language"].lower()
                    
                    # Map language to graph type
                    js_languages = ["javascript", "typescript", "jsx", "tsx"]
                    if language in js_languages:
                        logger.info(f"Detected JavaScript/TypeScript knowledge graph from repository language: {language}")
                        return 'javascript'
                    elif language == "python":
                        logger.info(f"Detected Python knowledge graph from repository language: {language}")
                        return 'python'
            except Exception as lang_error:
                logger.warning(f"Error checking repository language: {lang_error}, trying fallback detection")
            
            # Fallback: Check relationships
            try:
                js_query = """
                MATCH ()-[r:IMPORTS_FROM]->()
                RETURN count(r) as count
                LIMIT 1
                """
                js_result = session.run(js_query)
                js_count = js_result.single()["count"] if js_result.peek() else 0
                
                py_query = """
                MATCH ()-[r:DEPENDS_ON]->()
                RETURN count(r) as count
                LIMIT 1
                """
                py_result = session.run(py_query)
                py_count = py_result.single()["count"] if py_result.peek() else 0
                
                # Determine schema type
                if js_count > 0 and py_count == 0:
                    logger.info(f"Detected JavaScript/TypeScript knowledge graph from relationship types (IMPORTS_FROM count: {js_count})")
                    return 'javascript'
                else:
                    logger.info(f"Detected Python knowledge graph from relationship types (DEPENDS_ON count: {py_count})")
                    return 'python'
            except Exception as rel_error:
                logger.warning(f"Error checking relationship types: {rel_error}")
                # Default to Python schema as last resort
                return 'python'
                
        except Exception as e:
            logger.error(f"Error detecting schema type: {e}. Defaulting to Python schema.")
            return 'python'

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
            print(f"  Node: {node_name}")

        print(f"--Completed {analyst.role} Interview--")

class FileComplexityCalculator:
    """Calculates complexity metrics for files in the codebase using Neo4j data"""
    
    def __init__(self):
        """Initialize the complexity calculator with Neo4j connection"""
        try:
            self.driver = GraphDatabase.driver(
                os.environ['NEO4J_URI'],
                auth=(os.environ['NEO4J_USER'], os.environ['NEO4J_PASSWORD'])
            )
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
            print(f"Error calculating complexity for {file_path}: {e}")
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
        
        # Calculate turns for each analyst type
        turns = {
            # File content analyst: 2-3 questions based on complexity
            "file_content": min_turns if normalized_complexity < 0.5 else min_turns + 1,
            
            # Relationship analyst: 2-6 questions based on complexity and dependencies
            "relationship": min(max_turns, 
                             int(min_turns + math.ceil(normalized_complexity * (max_turns - min_turns)))),
            
            # Quality and testing analyst: 2-4 questions based on complexity
            "quality_and_testing": min(4, min_turns + int(normalized_complexity * 3))
        }
        
        return turns
    
    def close(self):
        """Close Neo4j connection"""
        if self.driver:
            self.driver.close()