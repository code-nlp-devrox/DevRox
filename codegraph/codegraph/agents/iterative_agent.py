import time
from typing import Any, Dict, List, Optional, Callable
from .primary_agent import PrimaryAgent
from .refinement_agent import RefinementAgent
from ..utils.logger import logger
from ..config import retrieval_error_str

class IterativePipeline:
    """
    An iterative pipeline to refine queries if initial results are insufficient.

    The sufficiency_callback uses the context and the results to determine if
    what was retrieved matches the user's request and the graph structure.

    Steps:
    1. Use the PrimaryAgent to answer a question.
    2. If results are not sufficient (per sufficiency_callback), use RefinementAgent.
    3. Repeat until results are sufficient or max_iterations reached.
    """

    def __init__(self,
                 question: str,
                 max_iterations: int = 1,
                 initial_backoff: float = 1.0,
                 max_backoff: float = 8.0):
        self.primary_agent = PrimaryAgent(question)
        self.refinement_agent = RefinementAgent()
        self.max_iterations = max_iterations
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff

    def solve(self, question: str) -> List[Dict[str, Any]]:

        logger.info(f"IterativePipeline: Starting to solve question: '{question}'")
        attempt = 0
        backoff = self.initial_backoff
        result = None

        while attempt < self.max_iterations:
            attempt += 1
            logger.info(f"Attempt {attempt}/{self.max_iterations} for question: '{question}'")

            try:
                result = self.primary_agent.answer_question
            except Exception as e:
                logger.error(f"Error on attempt {attempt}: {e}", exc_info=True)
                backoff = min(backoff * 2, self.max_backoff)
                time.sleep(backoff)
                result = self._refine_question_on_error(question, str(e))

        if result is None:
            logger.error(f"Failed to produce sufficient results after {self.max_iterations} attempts.")
            return retrieval_error_str
        return result

    def _refine_question_on_error(self, question: str, error_message: str, context: Dict[str, Any]) -> str:
        prompt = (
            f"An error occurred: '{error_message}'. "
            f"Original question: '{question}'\n"
            "Please simplify or modify the question to avoid errors and produce the correct, relevant graph results."
        )
        return self.refinement_agent.refine_query(prompt, context)
