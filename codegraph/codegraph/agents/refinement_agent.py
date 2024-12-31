from ..utils.logger import logger
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

class RefinementAgent:
    """
    The RefinementAgent refines the question if initial results are insufficient.
    It uses an LLM to understand what went wrong and produce a more specific or clearer query.
    """

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)

    def refine_query(self, question, error_message):
        """
        Uses the LLM to refine the query or instructions based on the provided prompt and context.
        Prompt might include info on previous attempts or empty results.
        """
        logger.info("RefinementAgent refining the query.")
        system_message = (
            "You are an AI assistant that helps refine Cypher queries for a code knowledge graph. "
            "Given the prompt, improve the query to produce more relevant results."
        )

        try:
            response = self.llm.invoke([SystemMessage(content=system_message)])
            content = response.content
            logger.info(f"RefinementAgent returned refined query: {content}")
            return content
        except Exception as e:
            logger.error(f"Refinement agent failed: {e}")
            # Fallback logic if LLM call fails
            return prompt + " (Try a simpler approach)"
