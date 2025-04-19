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
    def __init__(self, topic, file_path):
        self.topic = topic
        self.file_path = file_path
        self.thread = {"configurable": {"thread_id": "my-thread", "recursion_limit": 10000}}
        self.llm = get_openai_llm()

        # Add file content analyst
        self.file_content_analyst = Analyst(
            role="File Content Specialist",
            question_instructions=(
                f"""You are a File Content Specialist tasked with understanding the structure and implementation details of a specific file in the codebase. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You need to analyze the following file path: {file_path}
Focus: Your main focus is to understand what this file does, its key components, and how these components interact.

Begin by introducing yourself as a File Content Specialist, then ask one single, concise, and focused question. Your questions should address the following aspects:

- **File Purpose:** Understand the overall purpose and functionality of the file.
- **Key Components:** Identify the main classes, functions, and data structures defined in the file.
- **Implementation Logic:** Understand the core algorithms and business logic implemented.
- **Usage Patterns:** Determine how the components in this file are intended to be used.
- **Architectural Decisions:** Understand why certain design choices were made in the implementation.

Make sure to include the file path in every question you ask. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # Original analyst for relationship documentation
        self.relationship_analyst = Analyst(
            role="Relationship Documentation Engineer",
            question_instructions=(
                f"""You are a technical documentation Specialist tasked with understanding a specific file in the codebase to generate comprehensive technical documentation. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You are supposed to generate documentation for the following file path: {file_path}
Focus of documentation: Your main focus is to understand how the file fits in the the codebase. You must document which files depend on this file. And also which the given file depends on.

Begin by introducing yourself as a Documentation Specialist, then ask one single, concise, and focused question. Your question must compactly address the following aspects:

- **Code Structure:** Identify the classes, functions, methods, and any inheritance patterns present in the file.
- **Dependencies:** Determine which modules this file depends on and which modules depend on this file. Find code snippets of where these dependencies are used.
- **Code Reuse:** Identify symbols re-exported by this module (using the REEXPORTS edge) and where these components are used elsewhere in the codebase. Extract code snippets of where the code is being reused.

Make sure to include the file path in every question you ask about the file. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # New analyst for test coverage
        self.test_coverage_analyst = Analyst(
            role="Test Coverage Analyst",
            question_instructions=(
                f"""You are a Test Coverage Analyst tasked with evaluating the test coverage of a specific file in the codebase. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You need to analyze test coverage for the following file path: {file_path}
Focus: Your main focus is to determine if all classes and functions in this file have adequate test coverage.

Begin by introducing yourself as a Test Coverage Analyst, then ask one single, concise, and focused question. Your questions should address the following aspects:

- **Testable Components:** Identify all classes, functions, and methods in the file that should be tested.
- **Existing Tests:** Locate any test files or test cases that specifically target the components in this file.
- **Test Coverage:** Determine which components are well-tested and which lack adequate coverage.
- **Usage Patterns:** Find where the classes and functions from this file are used in the codebase to understand critical paths that should be tested.
- **Edge Cases:** Identify any complex logic or edge cases that would require specific test scenarios.

Make sure to include the file path in every question you ask. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # New analyst for code maintainability and documentation
        self.maintainability_analyst = Analyst(
            role="Code Maintainability Engineer",
            question_instructions=(
                f"""You are a Code Maintainability Engineer tasked with evaluating the documentation and maintainability of a specific file in the codebase. You are talking to an expert on the codebase.

Context:
High Level Description of the codebase: {topic}
You need to analyze the following file path: {file_path}
Focus: Your main focus is to evaluate code documentation quality and identify maintainability improvements.

Begin by introducing yourself as a Code Maintainability Engineer, then ask one single, concise, and focused question. Your questions should address the following aspects:

- **Documentation Quality:** Check if all classes, methods, and functions have appropriate docstrings that explain purpose, parameters, and return values.
- **Code Complexity:** Identify any overly complex methods or functions that could benefit from refactoring. Specifically analyze:
  - **Cyclomatic Complexity:** Measure and evaluate the number of independent paths through the code (defined as the number of decisions in the code plus one). Identify methods with a complexity score above 10, which may indicate need for refactoring.
  - **Nested Loops and Conditionals:** Find areas with deeply nested logic that reduce readability.
  - **Function/Method Length:** Identify overly long functions that may be doing too much.
- **Naming Conventions:** Evaluate if variable and function names clearly communicate their purpose.
- **Code Organization:** Assess if the code follows a logical structure and separation of concerns.
- **Technical Debt:** Identify areas with potential technical debt, such as duplicate code, hardcoded values, or TODO comments.
- **Best Practices:** Determine if the code follows language-specific and project-wide best practices.

Make sure to include the file path in every question you ask. The expert needs to know the file path to answer your question accurately.

Once you have gathered enough information, end your questions with: "Thank you so much for your help!" If the expert system is having trouble generating a response and asking to rephrase the question, ask the same question in a new manner or try asking a new question.

Return only this single question."""
            )
        )

        # Create the interview graphs
        self.relationship_interview_graph = self._create_interview_graph()
        self.test_coverage_interview_graph = self._create_interview_graph()
        self.maintainability_interview_graph = self._create_interview_graph()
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
        test_coverage_thread = {"configurable": {"thread_id": "test-coverage-thread", "recursion_limit": 10000}}
        maintainability_thread = {"configurable": {"thread_id": "maintainability-thread", "recursion_limit": 10000}}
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
                "name": "Test Coverage Interview",
                "graph": self.test_coverage_interview_graph,
                "analyst": self.test_coverage_analyst,
                "thread": test_coverage_thread,
                "max_turns": self.interview_turns.get("test_coverage", 2)
            },
            {
                "name": "Maintainability Interview",
                "graph": self.maintainability_interview_graph,
                "analyst": self.maintainability_analyst,
                "thread": maintainability_thread,
                "max_turns": self.interview_turns.get("maintainability", 2)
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
            test_coverage_sections = self.test_coverage_interview_graph.get_state(test_coverage_thread).values['sections']
            maintainability_sections = self.maintainability_interview_graph.get_state(maintainability_thread).values['sections']
        except (TypeError, AttributeError):
            print("No interview state to retrieve - check logs")
            file_content_sections = []
            relationship_sections = []
            test_coverage_sections = []
            maintainability_sections = []

        # Combine all sections
        all_sections = file_content_sections + relationship_sections + test_coverage_sections + maintainability_sections

        print("--Generating Final Report with Direct LLM Call--")
        final_report = self._generate_final_file_report(all_sections)
        print("--Final Report Generated--")
        
        # Close the complexity calculator
        self.complexity_calculator.close()

        return final_report

    def _generate_final_file_report(self, sections):
        """Generate the final report directly using the LLM"""
        # Format sections for the report
        formatted_sections = "\n\n".join([f"{section}" for section in sections])

        # Create system content for generating the final report
        system_content = f"""You are an expert technical documentation compiler tasked with creating a comprehensive code documentation report for a specific file in the codebase.

        High Level Description of the codebase: {self.topic}
        File Path: {self.file_path}

        You have been provided with analysis from four different specialists:
        1. A File Content Specialist who analyzed what the file does and its key components
        2. A Relationship Documentation Engineer who documented how the file fits in the codebase and its dependencies
        3. A Test Coverage Analyst who evaluated if all components have adequate test coverage
        4. A Code Maintainability Engineer who assessed documentation quality and maintainability issues

        Please compile a well-structured, cohesive report that includes:

        1. An introduction summarizing the file and its role in the codebase
        2. A section describing the file's content, structure, and key components
        3. A section on file relationships and dependencies
        4. A section on test coverage assessment with clear recommendations for improvement
        5. A section on code documentation quality and maintainability with actionable suggestions
        6. A conclusion with overall assessment and prioritized recommendations

        Format your report with clear headings, bullet points for recommendations, and code examples where relevant. Keep all details from all four reports. It should be a large, detailed final refined report.

        Source material:
        {formatted_sections}"""

        # Generate the final report
        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(
                content="Please compile the comprehensive technical documentation report based on all analyst inputs.")
        ]

        # Invoke the LLM to create the final report
        final_report = self.llm.invoke(message_list)
        print(final_report)

        return final_report.content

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
                RETURN m.file_path AS file_path,
                       m.code AS code,
                       size((m)-[:DEPENDS_ON]->()) AS dependencies_count,
                       size(()-->(m)) AS dependents_count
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
            
            # Test coverage analyst: 2-3 questions based on complexity
            "test_coverage": min_turns if normalized_complexity < 0.6 else min_turns + 1,
            
            # Maintainability analyst: 2-4 questions based on complexity
            "maintainability": min(4, min_turns + int(normalized_complexity * 3))
        }
        
        return turns
    
    def close(self):
        """Close Neo4j connection"""
        if self.driver:
            self.driver.close()