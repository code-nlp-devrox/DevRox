from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field
from codegraph.codegraph.text_to_cypher import text_to_cypher, get_generator


@dataclass
class AnalysisResult:
    """Container for analysis results"""
    answer: str
    code_snippets: List[str]
    related_files: List[str]
    implementation_steps: Optional[List[str]] = None
    missing_context: Optional[str] = None


class ReflectionBot:
    def __init__(self, model_name: str = "claude-3-5-sonnet-20240620"):
        """Initialize reflection bot with improved capabilities"""
        self.llm = ChatAnthropic(
            model=model_name,
            temperature=0,
            max_tokens=4000
        )
        self.kg_querier = get_generator()

    def analyze(self, query: str, context: Optional[List[Dict]] = None) -> str:
        """Enhanced analysis with multi-step reflection"""
        try:
            # Initial analysis
            initial_response = self._initial_analysis(query, context)

            # Self-reflection and improvement
            reflection = self._reflect_on_response(query, initial_response)

            # Gather additional context if needed
            if reflection.missing_context:
                additional_context = self._gather_additional_context(
                    query,
                    reflection.missing_context
                )

                # Final response incorporating all information
                return self._generate_final_response(
                    query,
                    initial_response,
                    reflection,
                    additional_context
                )

            return initial_response.answer

        except Exception as e:
            print(f"Error during analysis: {str(e)}")
            return "I encountered an error analyzing your query. Could you try rephrasing it?"

    def _initial_analysis(self, query: str, context: Optional[List[Dict]]) -> AnalysisResult:
        """Perform initial analysis with multiple KG queries"""
        # Generate multiple query variations
        kg_queries = self._generate_query_variations(query)

        all_results = []
        code_snippets = set()
        related_files = set()

        # Execute each query variation
        for kg_query in kg_queries:
            try:
                result = text_to_cypher({"query": kg_query})
                if isinstance(result, AIMessage):
                    all_results.append(result.content)
                    # Extract code snippets and files
                    self._extract_code_and_files(
                        result.content,
                        code_snippets,
                        related_files
                    )
            except Exception as e:
                print(f"Query error: {e}")
                continue

        # Generate initial response
        system_prompt = self._create_analysis_prompt(query, all_results)
        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ])

        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ])

        # Handle potential list responses from Claude
        content = response.content
        if isinstance(content, list):
            content = ' '.join(str(item) for item in content)

        return AnalysisResult(
            answer=content,
            code_snippets=list(code_snippets),
            related_files=list(related_files)
        )

    def _generate_query_variations(self, query: str) -> List[str]:
        """Generate variations of the knowledge graph query"""
        prompt = f"""Generate 3-4 different Cypher query variations to gather comprehensive information about: {query}

        Consider:
        1. Direct implementation details
        2. Related modules and dependencies
        3. Usage patterns and examples
        4. Module descriptions and documentation

        Format: Return only the list of questions, one per line."""

        response = self.llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=query)
        ])

        return [q.strip() for q in response.content.split('\n') if q.strip()]

    def _reflect_on_response(self, query: str, initial: AnalysisResult) -> AnalysisResult:
        """Reflect on initial response and identify improvements"""
        reflection_prompt = f"""Analyze this response for completeness and areas of improvement:

        Original Query: {query}
        Initial Response: {initial.answer}
        Code Snippets Found: {len(initial.code_snippets)}
        Related Files: {len(initial.related_files)}

        Identify:
        1. Missing technical details
        2. Unclear implementation steps
        3. Missing context or relationships
        4. Additional information needed

        If this is a feature implementation request, ensure we have:
        - Complete architecture understanding
        - Required dependencies
        - Implementation steps
        - Integration points
        - Testing considerations"""

        reflection = self.llm.invoke([
            SystemMessage(content=reflection_prompt),
            HumanMessage(content="What's missing from this analysis?")
        ])

        return AnalysisResult(
            answer=initial.answer,
            code_snippets=initial.code_snippets,
            related_files=initial.related_files,
            missing_context=reflection.content
        )

    def _gather_additional_context(self, query: str, missing_context: str) -> Dict[str, Any]:
        """Gather additional context based on reflection"""
        # Generate focused queries for missing information
        focused_queries = self._generate_focused_queries(query, missing_context)

        additional_results = {}

        for aspect, focused_query in focused_queries.items():
            try:
                result = text_to_cypher({"query": focused_query})
                if isinstance(result, AIMessage):
                    additional_results[aspect] = result.content
            except Exception as e:
                print(f"Error gathering additional context: {e}")
                continue

        return additional_results

    def _generate_focused_queries(self, query: str, missing_context: str) -> Dict[str, str]:
        """Generate focused queries for missing information"""
        prompt = f"""Based on the missing context:
        {missing_context}

        Generate specific queries to fill these gaps. Consider:
        1. Implementation details
        2. Dependencies and relationships
        3. Similar patterns in the codebase
        4. Integration points

        Return focused questions that will help complete our understanding."""

        response = self.llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content="What specific queries will help fill these gaps?")
        ])

        # Parse response into aspect-query pairs
        queries = {}
        for line in response.content.split('\n'):
            if ':' in line:
                aspect, query = line.split(':', 1)
                queries[aspect.strip()] = query.strip()

        return queries

    def _generate_final_response(
            self,
            query: str,
            initial: AnalysisResult,
            reflection: AnalysisResult,
            additional_context: Dict[str, Any]
    ) -> str:
        """Generate final, comprehensive response"""
        synthesis_prompt = f"""Synthesize a comprehensive response using all available information:

        Original Query: {query}
        Initial Analysis: {initial.answer}
        Code Examples Found: {len(initial.code_snippets)}
        Related Files: {initial.related_files}

        Additional Context:
        {additional_context}

        Requirements:
        1. Clear, technical explanation
        2. Specific code references
        3. Implementation steps (if applicable)
        4. Integration guidance
        5. Best practices and considerations"""

        final_response = self.llm.invoke([
            SystemMessage(content=synthesis_prompt),
            HumanMessage(content="Provide a complete response.")
        ])

        return final_response.content

    def _create_analysis_prompt(self, query: str, results: List[str]) -> str:
        """Create detailed analysis prompt"""
        return f"""You are an expert code analyst and technical architect.

        Analyze this query about the codebase: {query}

        Knowledge Graph Results:
        {results}

        Your task:
        1. Provide detailed technical analysis
        2. Include specific code references
        3. Explain relationships between components
        4. If this is a feature request:
           - Break down implementation steps
           - Identify integration points
           - List required changes
           - Suggest testing approach
        5. Reference existing patterns and best practices

        Focus on practical, implementable guidance."""


    def _extract_code_and_files(self, content: str, code_snippets: set, related_files: set):
        """Extract code snippets and file paths from query results"""
        try:
            # If content is a string representation of a dict or list
            if isinstance(content, str):
                # Look for code snippets (usually indented or between backticks)
                lines = content.split('\n')
                code_block = []
                in_code_block = False

                for line in lines:
                    # Check for code block markers
                    if line.strip().startswith('```') or line.strip().endswith('```'):
                        if in_code_block and code_block:
                            code_snippets.add('\n'.join(code_block))
                            code_block = []
                        in_code_block = not in_code_block
                        continue

                    # Inside a code block
                    if in_code_block:
                        code_block.append(line)

                    # Look for file paths
                    if any(ext in line for ext in ['.py', '.js', '.ts', '.java', '.cpp', '.h']):
                        # Extract potential file paths
                        parts = line.split()
                        for part in parts:
                            if any(part.endswith(ext) for ext in ['.py', '.js', '.ts', '.java', '.cpp', '.h']):
                                related_files.add(part.strip(',"\'[]()'))

                    # Look for code-like content (indented lines)
                    if line.startswith('    ') and not line.strip().startswith('#'):
                        code_block.append(line)
                    elif code_block:
                        code_snippets.add('\n'.join(code_block))
                        code_block = []

                # Add any remaining code block
                if code_block:
                    code_snippets.add('\n'.join(code_block))

        except Exception as e:
            print(f"Error extracting code and files: {e}")


    def _parse_implementation_steps(self, content: str) -> List[str]:
        """Parse implementation steps from content"""
        steps = []
        current_step = []

        lines = content.split('\n')
        for line in lines:
            # Look for numbered steps or bullet points
            if (line.strip().startswith(('1.', '2.', '3.', '-', '*')) and
                    len(line.strip()) > 2):
                if current_step:
                    steps.append(' '.join(current_step))
                    current_step = []
                current_step.append(line.strip().lstrip('1234567890.-* '))
            elif current_step and line.strip():
                current_step.append(line.strip())

        # Add last step
        if current_step:
            steps.append(' '.join(current_step))

        return steps


    def _extract_module_descriptions(self, files: List[str]) -> Dict[str, str]:
        """Extract module descriptions from files"""
        descriptions = {}

        for file in files:
            try:
                # Query for module description
                description_query = {
                    "query": f"What is the purpose and main functionality of {file}?"
                }
                result = text_to_cypher(description_query)

                if isinstance(result, AIMessage):
                    descriptions[file] = result.content

            except Exception as e:
                print(f"Error getting description for {file}: {e}")

        return descriptions


    def _evaluate_response_quality(self, response: str, context: Dict[str, Any]) -> bool:
        """Evaluate if response is complete enough"""
        required_elements = [
            'code references',
            'implementation steps' if 'feature' in context.get('query_type', '') else None,
            'integration points' if 'feature' in context.get('query_type', '') else None,
            'examples',
            'considerations'
        ]

        # Remove None elements
        required_elements = [e for e in required_elements if e]

        # Check for presence of required elements
        missing_elements = []
        for element in required_elements:
            if element.lower() not in response.lower():
                missing_elements.append(element)

        return len(missing_elements) == 0


    def _format_code_snippet(self, snippet: str) -> str:
        """Format code snippet for display"""
        if not snippet.startswith('```'):
            snippet = f'```python\n{snippet}\n```'
        return snippet


    def _format_implementation_plan(self, steps: List[str]) -> str:
        """Format implementation plan"""
        if not steps:
            return ""

        plan = "Implementation Plan:\n\n"
        for i, step in enumerate(steps, 1):
            plan += f"{i}. {step}\n"

        return plan


# Global bot instance
_bot = None


def get_bot() -> ReflectionBot:
    """Get or create bot instance"""
    global _bot
    if _bot is None:
        _bot = ReflectionBot()
    return _bot