from ..utils.logger import logger
import os
import openai

openai.api_key = os.getenv("OPENAI_API_KEY")

class RefinementAgent:
    """
    The RefinementAgent refines the question if initial results are insufficient.
    It uses an LLM to understand what went wrong and produce a more specific or clearer query.
    """

    def __init__(self, model="gpt-4"):
        self.model = model

    def refine_query(self, prompt, context):
        """
        Uses the LLM to refine the query or instructions based on the provided prompt and context.
        Prompt might include info on previous attempts or empty results.
        """
        logger.info("RefinementAgent refining the query.")
        system_message = (
            "You are an AI assistant that helps refine Cypher queries for a code knowledge graph. "
            "Given the prompt, improve the query or question to produce more relevant results."
        )

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]

        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                max_tokens=300,
            )
            refined_query = response["choices"][0]["message"]["content"].strip()
            logger.info(f"RefinementAgent returned refined query: {refined_query}")
            return refined_query
        except Exception as e:
            logger.error(f"Refinement agent failed: {e}")
            # Fallback logic if LLM call fails
            return prompt + " (Try a simpler approach)"
