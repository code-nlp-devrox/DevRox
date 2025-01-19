from typing import Optional, Dict, List
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from codegraph.codegraph.text_to_cypher import text_to_cypher
from ..config import ANTHROPIC_API_KEY

class ReflectionBot:
    def __init__(self, model_name: str = "claude-3-5-sonnet-20240620"):
        """Initialize reflection bot"""
        self.llm = ChatAnthropic(
            model=model_name,
            temperature=0,
            api_key=ANTHROPIC_API_KEY
        )

    def analyze(self, query: str, context: Optional[List[Dict]] = None) -> str:
        """
        Analyze codebase query using reflection

        Args:
            query: User's question
            context: Optional conversation history

        Returns:
            Bot's response
        """
        # Initial analysis
        system_prompt = self._create_system_prompt(context)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]

        # Get initial thoughts
        initial_thoughts = self.llm.invoke(messages).content

        # Query knowledge graph
        kg_info = text_to_cypher({"query": query})

        # Generate final response with knowledge graph context
        final_prompt = f"""Based on the initial analysis:
        {initial_thoughts}
        
        And the knowledge graph information:
        {kg_info}
        
        Provide a detailed response that:
        1. Addresses the query comprehensively
        2. Includes specific code references where relevant
        3. Provides implementation steps if needed
        4. Suggests best practices and considerations
        """

        final_response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=final_prompt)
        ]).content

        return final_response

    def _create_system_prompt(self, context: Optional[List[Dict]] = None) -> str:
        """Create system prompt with context"""
        base_prompt = """You are an expert code analyst and technical architect. 
        Your task is to analyze codebases and provide detailed technical insights.
        Focus on:
        1. Technical accuracy and implementation details
        2. Code structure and relationships
        3. Best practices and patterns
        4. Practical implementation steps
        
        Always ground your responses in the actual codebase structure."""

        if context:
            context_str = "\n".join([
                f"{msg['role']}: {msg['content']}"
                for msg in context[-3:]  # Last 3 messages for context
            ])
            base_prompt += f"\n\nConversation context:\n{context_str}"

        return base_prompt

# Global bot instance
_bot = None

def get_bot() -> ReflectionBot:
    """Get or create bot instance"""
    global _bot
    if _bot is None:
        _bot = ReflectionBot()
    return _bot