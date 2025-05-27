import concurrent.futures
import os
import logging
from typing import List, Annotated, Optional, Dict
from pydantic import BaseModel, Field
import operator
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from langgraph.graph import MessagesState
from langchain_core.messages import merge_message_runs
from codegraph.chatbot.src.bot.reflection_bot import get_bot
from codegraph.codegraph.config import get_openai_llm, get_llm, get_provider_llm
import time
from datetime import datetime

# Import new enhancement modules
from .prd_complexity_analyzer import analyze_prd_complexity

# Set up logger
logger = logging.getLogger(__name__)


class Analyst(BaseModel):
    role: str = Field(description="Role of the analyst in the context of the PRD.")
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
    complexity_context: Optional[dict] = None  # Project complexity analysis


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
        self.builder.add_node("answer_question", self._generate_answer_with_reflection)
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
        """Node to generate questions for PRD gathering"""
        analyst = state["analyst"]
        messages = state["messages"]
        complexity_context = state.get("complexity_context", {})

        # Format the system message using analyst's question instructions
        system_content = analyst.question_instructions
        
        # Add complexity context to guide questions
        if complexity_context.get("focus_areas"):
            system_content += f"\n\nFocus especially on these areas identified as important for this project: {', '.join(complexity_context['focus_areas'])}"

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

            # Validate response and ensure it's suitable for PRD gathering
            if not question or not question.content or question.content.strip() == "":
                # Generate a default question appropriate for the analyst's role
                default_question = f"What are the main goals and objectives for the {state['topic']} project?"
                return {"messages": [AIMessage(content=default_question)]}

            print(f"Generated PRD Question: {question.content}")
            return {"messages": [question]}

        except Exception as e:
            print(f"Error in question generation: {e}")
            # Generate a fallback question
            fallback_question = f"Can you provide more details about the {state['topic']} requirements?"
            return {"messages": [AIMessage(content=fallback_question)]}

    def _generate_answer_with_reflection(self, state: InterviewState):
        """Use reflection bot to search codebase for relevant context"""
        reflection_bot = get_bot()
        
        try:
            nl_query = state["messages"][-1].content
            if not nl_query:
                return {
                    "messages": [AIMessage(content="I need a valid query to search. Could you please provide one?")]}

            print(f"Processing query for PRD context: {nl_query}")
            
            # Add context about looking for PRD-related information
            complexity_context = state.get("complexity_context", {})
            focus_areas = complexity_context.get("focus_areas", [])
            
            enhanced_query = f"{nl_query} Focus on existing code patterns, architecture decisions, and implementation examples that could inform the product requirements."
            
            # Add focus area context if available
            if focus_areas:
                enhanced_query += f" Pay special attention to: {', '.join(focus_areas)}."
            
            # Call reflection bot to search the codebase
            answer = reflection_bot.analyze(query=enhanced_query)

            # Ensure we have an AIMessage
            if not isinstance(answer, AIMessage):
                answer = AIMessage(content=str(answer))

            print(f"Answer: {answer.content[:200]}...")
            return {"messages": [answer]}

        except Exception as e:
            print(f"Error in codebase query: {e}")
            return {"messages": [
                AIMessage(content="I'll help you with that requirement. Let me provide insights based on general best practices.")]}

    def _save_interview(self, state: InterviewState):
        """Save interviews"""
        messages = state["messages"]
        interview = merge_message_runs(messages)
        print(f"Interview saved for {state['analyst'].role}")
        return {"interview": interview}

    def _write_section(self, state: InterviewState):
        """Write a section based on the interview"""
        interview = state["interview"]
        analyst = state["analyst"]

        # Create appropriate system content based on analyst role
        if "Product Manager" in analyst.role:
            section_focus = """
Your section should identify 5-10 major implementation tasks/components with the following structure for EACH:

**Task Name**: [Clear, descriptive name]
- **Purpose**: What this task accomplishes
- **Core Requirements**: 4-6 specific functional requirements  
- **User Experience Requirements**: Key UX/UI needs for this task
- **Dependencies**: Other tasks or systems this depends on
- **Success Criteria**: 5-8 specific, measurable criteria
- **Integration Points**: Systems/modules this must work with
- **Risk Factors**: Potential challenges or uncertainties

Also include overall UX considerations:
- **User Workflows**: End-to-end user journeys
- **Interaction Patterns**: Consistent UI/UX patterns to follow
- **Accessibility Requirements**: WCAG compliance needs
- **User Feedback**: Error messages, status indicators, confirmations
- **Usability Metrics**: Task completion times, error rates
"""
        elif "Technical Architect" in analyst.role:
            section_focus = """
For each major task/component identified, provide:

**[Task Name] - Technical Requirements**:
- **Performance Benchmarks**: Specific metrics (response time, throughput, etc.)
- **Resource Constraints**: Memory, CPU, storage limits
- **Error Scenarios**: Specific error cases to handle
- **Testing Strategy**: Types of tests needed and key scenarios
- **Technical Risks**: Implementation challenges
- **Definition of Done**: Technical completion criteria
- **Complexity**: Low/Medium/High with justification

Also include implementation strategy:
**Task Dependencies and Sequencing**:
- **Critical Path**: Tasks that must be done sequentially
- **Parallel Opportunities**: Tasks that can be done simultaneously
- **Blocking Dependencies**: Task A blocks Tasks B, C, D
- **Implementation Order**: Optimal sequence with reasoning

**Risk Analysis and Resource Planning**:
- High-risk tasks and mitigation strategies
- Resource allocation and skill requirements
- Early validation points and fallback plans
- Shared resources and potential conflicts
"""

        system_content = f"""You are a technical writer creating a PRD section from the perspective of a {analyst.role}.

Based on the interview transcript, create a structured section that will contribute to comprehensive implementation tasks.

{section_focus}

Guidelines:
1. Extract specific details from the interview - don't invent information
2. Be extremely specific with numbers, metrics, and criteria
3. Structure information for easy conversion to implementation tasks
4. Focus on requirements and constraints, not implementation details
5. Use consistent formatting and clear hierarchies

Interview Transcript:
{interview}

Write a comprehensive section that provides everything needed to create detailed, actionable implementation tasks.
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
        ).with_config(run_name="Conduct PRD Interviews")


class PRDGeneratorWorkflow:
    def __init__(self, project_name, project_description, target_audience="AI coding tools", provider=None):
        """
        Initialize the PRD generator workflow.
        
        Args:
            project_name: Name of the project/feature
            project_description: High-level description of what needs to be built
            target_audience: Who will use this PRD (default: AI coding tools)
            provider: LLM provider to use
        """
        self.project_name = project_name
        self.project_description = project_description
        self.target_audience = target_audience
        self.thread = {"configurable": {"thread_id": "prd-thread", "recursion_limit": 10000}}
        
        # Analyze project complexity
        print("Analyzing project complexity...")
        self.complexity_analysis = analyze_prd_complexity(project_name, project_description)
        complexity_level = self.complexity_analysis["summary"]["complexity_level"]
        print(f"Project complexity: {complexity_level} (score: {self.complexity_analysis['summary']['complexity_score']})")
        print(f"Focus areas: {', '.join(self.complexity_analysis['context']['focus_areas'])}")
        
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

        # Define analyst personas for PRD generation
        self.product_analyst = Analyst(
            role="Product Manager and UX Requirements Analyst", 
            question_instructions=(
                f"""You are a Product Manager and UX specialist tasked with understanding the requirements, user needs, and user experience for a new feature. You are interviewing someone who has deep knowledge about the codebase and existing systems.

Project: {project_name}
Description: {project_description}

Your objectives:
1. Understand the core functionality and user value
2. Break down the project into logical implementation phases
3. Define measurable acceptance criteria for each component
4. Identify user experience and interaction requirements
5. Establish integration dependencies and risks

Begin by introducing yourself as a Product Manager and UX specialist, then ask one single, focused question. Your questions should gather:

**Functional Decomposition:**
- What are the 5-10 major components/tasks needed to build this?
- How do these tasks depend on each other?
- What's the logical order of implementation?
- Which tasks could be done in parallel?

**Detailed Requirements per Component:**
- What specific functionality does each component provide?
- What are the inputs and outputs for each component?
- What validation and error handling is needed?
- What are the performance requirements for each part?

**User Experience Requirements:**
- What are the key user interactions and workflows?
- How should users navigate through this feature?
- What feedback should users receive at each step?
- What are the accessibility requirements?
- Are there existing UI patterns we should follow?
- How should this maintain consistency with the product?
- What error prevention and recovery is needed?
- How should we communicate system status to users?

**Measurable Success Criteria:**
- What are 5-8 specific, testable criteria for each major component?
- How do we measure performance (specific metrics)?
- What edge cases must each component handle?
- What would constitute a failure for each component?
- What are the usability metrics (task completion time, error rates)?

**Integration Requirements:**
- Which existing modules does each component interact with?
- What are the data flow patterns between components?
- Are there existing patterns we must follow for each component?
- What external services/APIs does each component need?
- How does this integrate with existing UI components?

Focus on decomposing the project into well-defined, testable components with clear boundaries and excellent user experience.

Once you have gathered enough information, end with: "Thank you so much for your help!"

Return only a single question."""
            )
        )

        self.technical_analyst = Analyst(
            role="Technical Architect and Implementation Strategist",
            question_instructions=(
                f"""You are a Technical Architect and Implementation Strategist focused on creating detailed technical guidance and optimal implementation strategy for the project. You are interviewing someone with deep knowledge of the system architecture and codebase.

Project: {project_name}
Description: {project_description}

Your objectives:
1. Define technical requirements for each major task/component
2. Map dependencies and optimal implementation sequence
3. Identify specific testing strategies for each component
4. Determine complexity, priority, and resource needs
5. Establish clear "Definition of Done" and risk mitigation

Begin by introducing yourself as a Technical Architect and Implementation Strategist, then ask one single, focused question. Your questions should explore:

**Task-Specific Technical Requirements:**
- For each major component/task identified, what are the specific technical requirements?
- What are the performance benchmarks each component must meet?
- What error scenarios must each component handle?
- What are the resource constraints (memory, CPU, network) for each component?

**Task Dependencies and Implementation Strategy:**
- What are the hard dependencies between identified tasks?
- Which tasks can be developed in parallel without conflicts?
- What's the critical path through the implementation?
- What are the clear inputs and outputs for each task?
- How do tasks communicate or share data?
- Are there any shared resources that could cause conflicts?

**Testing Strategy per Component:**
- What types of tests are needed for each component (unit, integration, performance)?
- What are the critical test scenarios for each component?
- What performance benchmarks should we test against?
- How do we validate error handling for each component?
- What tools or frameworks are best suited for testing each component?

**Risk Analysis and Complexity:**
- Which tasks are the most technically complex and why?
- What are the technical risks for each component?
- Which tasks have the highest risk of delays?
- What are the backup plans if a critical task is blocked?
- What technical spikes or POCs might be needed?
- How much effort (in relative terms) does each task require?

**Definition of Done and Resource Planning:**
- What specific technical criteria must be met for each task?
- What documentation is required for each component?
- Which tasks require specialized knowledge or skills?
- Can multiple developers work on different tasks simultaneously?
- How do we ensure each component is production-ready?

Focus on creating actionable technical requirements with optimal implementation sequencing and risk mitigation.

Once you have gathered enough information, end with: "Thank you so much for your help!"

Return only a single question."""
            )
        )



        # Create the interview graphs
        self.product_interview_graph = self._create_interview_graph()
        self.technical_interview_graph = self._create_interview_graph()

    def _create_interview_graph(self):
        """Create an interview graph"""
        interview_builder = InterviewGraphBuilder()
        return interview_builder.compile()

    def run(self):
        """Run the PRD workflow with all analysts in parallel"""
        # Create separate threads for each interview
        product_thread = {"configurable": {"thread_id": "product-thread", "recursion_limit": 10000}}
        technical_thread = {"configurable": {"thread_id": "technical-thread", "recursion_limit": 10000}}

        # Define interview configurations with dynamic turn counts based on complexity
        recommended_turns = self.complexity_analysis["strategy"]["turn_counts"]
        
        interviews = [
            {
                "name": "Product and UX Requirements Interview",
                "graph": self.product_interview_graph,
                "analyst": self.product_analyst,
                "thread": product_thread,
                "max_turns": recommended_turns.get("product", 6),
                "complexity_context": self.complexity_analysis["context"]
            },
            {
                "name": "Technical Architecture and Implementation Interview",
                "graph": self.technical_interview_graph,
                "analyst": self.technical_analyst,
                "thread": technical_thread,
                "max_turns": recommended_turns.get("technical", 6),
                "complexity_context": self.complexity_analysis["context"]
            }
        ]
        
        print(f"Interview turns: Product={recommended_turns.get('product', 6)}, Technical={recommended_turns.get('technical', 6)}")

        # Run interviews in parallel
        print("--Starting All PRD Interviews in Parallel--")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            # Submit each interview to the executor
            future_to_interview = {
                executor.submit(
                    self._run_interview,
                    interview["graph"],
                    interview["analyst"],
                    interview["thread"],
                    interview["max_turns"],
                    interview.get("complexity_context")
                ): interview
                for interview in interviews
            }

            # Wait for all to complete
            concurrent.futures.wait(future_to_interview.keys())

            print("--All PRD Interviews Completed--")

        # Collect sections from each interview
        try:
            product_sections = self.product_interview_graph.get_state(product_thread).values['sections']
            technical_sections = self.technical_interview_graph.get_state(technical_thread).values['sections']
        except (TypeError, AttributeError):
            print("No interview state to retrieve - check logs")
            product_sections = []
            technical_sections = []

        # Combine all sections
        all_sections = product_sections + technical_sections

        print("--Generating Final PRD--")
        # Generate comprehensive PRD for AI coding tools
        comprehensive_prd = self._generate_final_prd(all_sections)
        print("--PRD Generated Successfully--")

        return {
            "prd": comprehensive_prd,
            "filename": f"prd_{self.project_name.lower().replace(' ', '_')}.mdc"
        }

    def _generate_final_prd(self, sections):
        """Generate the final PRD document in MDC format"""
        # Format sections for the report
        formatted_sections = "\n\n".join([f"{section}" for section in sections])
        
        # Get current date
        current_date = datetime.now().strftime("%Y-%m-%d")
        
        # Create system content for generating the final PRD
        system_content = f"""You are an expert product requirements writer creating PRDs specifically for AI coding assistants.

Your task is to synthesize interview data into a comprehensive PRD with extremely detailed implementation tasks.

Project: {self.project_name}
Description: {self.project_description}

You have interview data from:
1. Product Manager and UX Requirements Analyst - functional requirements, success criteria, and user experience requirements
2. Technical Architect and Implementation Strategist - technical requirements, testing strategies, dependencies, and execution order

CRITICAL INSTRUCTIONS FOR TASK GENERATION:

1. **Extract and Merge Task Information**: 
   - Identify all tasks mentioned across interviews
   - Merge related information from different analysts
   - Use the implementation strategist's ordering suggestions
   - Combine acceptance criteria from product and technical interviews

2. **Task Structure Requirements**:
   - Generate 6-10 major implementation tasks
   - Each task MUST have ALL sections listed below
   - Use specific numbers from interviews (don't invent metrics)
   - Tasks should be 300-500 words each
   - Total task section should be 3000-5000 words

3. **Required Task Template** (use for EVERY task):

## Task [Number]: [Descriptive Task Title]

**Objective**: [2-3 sentences explaining what this task accomplishes and its value]

**Context**: [3-4 sentences explaining why this task is needed, how it fits in the overall system, and what problem it solves]

**Requirements**:
- [5-8 specific functional requirements extracted from interviews]
- [Include performance requirements with specific metrics]
- [Include error handling requirements]
- [Include any constraints mentioned]

**Dependencies**:
- **Prerequisite Tasks**: [List task numbers and why they must complete first]
- **External Dependencies**: [Services, APIs, or resources needed]
- **Shared Resources**: [Any resources that might cause conflicts]
- **Knowledge Requirements**: [Specific expertise needed]

**Integration Points**:
- [List each system/module this integrates with]
- [Specify the integration method/protocol]
- [Define data formats and contracts]
- [Include error handling for integrations]

**Acceptance Criteria**: [8-12 specific, measurable criteria]
- [ ] [Specific functional requirement met]
- [ ] [Performance metric achieved - include number]
- [ ] [Error scenario handled properly]
- [ ] [Integration working correctly]
- [ ] [Edge case handled]
- [ ] [Security requirement met]
- [ ] [Data validation working]
- [ ] [User feedback provided]
- [ ] [Monitoring in place]
- [ ] [Documentation complete]

**Testing Considerations**:
- **Unit Tests**: [Specific scenarios to test]
- **Integration Tests**: [Cross-system test scenarios]
- **Performance Tests**: [Specific benchmarks to validate]
- **Security Tests**: [Security scenarios to verify]
- **Edge Case Tests**: [Unusual scenarios to test]
- **Error Tests**: [Failure scenarios to validate]

**Definition of Done**:
- All acceptance criteria verified
- Test coverage > [specific percentage from interviews]
- Performance benchmarks met: [list specific metrics]
- Code review completed with [specific criteria]
- Documentation includes [specific items]
- Deployed to [environment] successfully
- Monitoring shows [specific metrics]

**Estimated Complexity**: [Low/Medium/High based on technical interview]
**Priority**: [P0/P1/P2 based on dependencies]

4. **PRD Structure**:

# 1. EXECUTIVE SUMMARY
[3-5 sentences only - brief and high-level]

# 2. REQUIREMENTS OVERVIEW
[Brief bullets summarizing key requirements - 200 words max]

# 3. USER STORIES
[2-4 stories with acceptance criteria - 300 words max]

# 4. TECHNICAL REQUIREMENTS
[Brief technical constraints - 200 words max]

# 5. IMPLEMENTATION TASKS
[THIS SECTION MUST BE 60-70% of the PRD]
[Include ALL tasks with FULL template structure]
[Order tasks based on implementation strategist's recommendations]

# 6. OVERALL ACCEPTANCE CRITERIA
[Brief checklist - 100 words max]

# 7. RISKS AND CONSIDERATIONS
[Key risks from interviews - 200 words max]

# 8. OPEN QUESTIONS
[Unresolved questions from interviews]

Source material from interviews:
{formatted_sections}

REMEMBER: The quality of this PRD depends on:
1. Extracting specific details from interviews (don't invent data)
2. Making tasks comprehensive and self-contained
3. Including all template sections for every task
4. Providing specific, measurable criteria
5. Maintaining task independence where possible"""

        # Generate the final PRD
        message_list = [
            SystemMessage(content=system_content),
            HumanMessage(
                content="Create a requirements-focused PRD that defines what needs to be built without prescribing implementation details. Focus on clear requirements, acceptance criteria, and integration points while giving the AI coding tool flexibility in how to implement the solution.")
        ]

        # Use the large LLM for comprehensive PRD generation
        final_prd = self.large_llm.invoke(message_list)
        prd_content = final_prd.content
        
        # Create a brief description for the MDC header
        description_prompt = f"""Create a concise one-line description of the PRD for '{self.project_name}'. 
        Keep it under 100 characters and make it informative for AI tools."""
        
        description_message = [
            SystemMessage(content=description_prompt),
            HumanMessage(content=f"Describe the PRD for '{self.project_name}' in one short sentence.")
        ]
        
        description_response = self.large_llm.invoke(description_message)
        prd_description = description_response.content.strip().strip('"').strip("'")[:100]
        
        # Create the MDC header with metadata
        mdc_header = f"""---
description: {prd_description}
project: {self.project_name}
type: product-requirements-document
generated_date: {current_date}
target_audience: {self.target_audience}
requirements_focused: true
alwaysAttach: true
---

"""
        
        # Prepend the header to the PRD
        final_prd_with_header = mdc_header + prd_content
        
        # Add a footer with metadata and usage notes
        footer = f"""

---

## Document Metadata

- **Generated Date**: {current_date}
- **Project Name**: {self.project_name}
- **Target Audience**: {self.target_audience}
- **Document Type**: Product Requirements Document (PRD)
- **Format**: MDC (Markdown with Code)

### Usage Notes for AI Coding Tools

This PRD defines **what** needs to be built but intentionally does not prescribe **how** to build it. You have flexibility in:
- Choosing implementation patterns
- Designing the architecture
- Selecting specific technologies (within constraints)
- Organizing code structure
- Writing tests

Focus on meeting the requirements and acceptance criteria while following existing codebase patterns.

This PRD was generated through automated interviews and codebase analysis to ensure requirements align with existing systems.
"""
        
        return final_prd_with_header + footer

    def _run_interview(self, graph, analyst, thread, max_turns=5, complexity_context=None):
        """Run a single interview with the specified analyst"""
        # Create initial state for the interview
        initial_state = {
            "analyst": analyst,
            "topic": self.project_name,
            "max_num_turns": max_turns,
            "messages": [],
            "references": {},
            "context": [],
            "interview": "",
            "sections": [],
            "complexity_context": complexity_context or {}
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


# Convenience function for easy usage
def generate_prd(project_name: str, project_description: str, provider: Optional[str] = None) -> Dict[str, str]:
    """
    Generate a Product Requirements Document for a project.
    
    Args:
        project_name: Name of the project/feature
        project_description: Description of what needs to be built
        provider: Optional LLM provider to use
        
    Returns:
        Dictionary with 'prd' content and 'filename'
    """
    workflow = PRDGeneratorWorkflow(
        project_name=project_name,
        project_description=project_description,
        provider=provider
    )
    return workflow.run() 