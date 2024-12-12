import time
from ..utils.logger import logger
from typing import Any, Dict, List, Optional

class IterativePipeline:
    """
    A production-oriented iterative pipeline to refine queries if initial results are insufficient.
    This pipeline:
    1. Uses the PrimaryAgent to attempt to answer a question.
    2. If results are insufficient, it uses the RefinementAgent to improve the query.
    3. Retries until sufficient results are found or max_iterations is reached.
    """

    def __init__(self,
                 primary_agent,
                 refinement_agent,
                 max_iterations: int = 3,
                 initial_backoff: float = 1.0,
                 max_backoff: float = 8.0):
        self.primary_agent = primary_agent
        self.refinement_agent = refinement_agent
        self.max_iterations = max_iterations
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff

    def solve(self, question: str, context: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if context is None:
            context = {}

        logger.info(f"IterativePipeline: Starting to solve question: '{question}'")
        attempt = 0
        backoff = self.initial_backoff
        current_question = question
        last_result = []

        while attempt < self.max_iterations:
            attempt += 1
            logger.info(f"Attempt {attempt}/{self.max_iterations} for question: '{current_question}'")

            try:
                result = self.primary_agent.answer_question(current_question)
                if self._is_sufficient(result, context):
                    logger.info(f"Sufficient results found on attempt {attempt}.")
                    return result

                logger.warning(f"Insufficient results on attempt {attempt}, seeking refinement.")
                current_question = self._refine_question(current_question, result, context)

                time.sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)
                last_result = result

            except Exception as e:
                logger.error(f"Error on attempt {attempt}: {e}", exc_info=True)
                current_question = self._refine_question_on_error(current_question, str(e), context)
                time.sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)

        logger.error(f"Failed to produce sufficient results after {self.max_iterations} attempts.")
        return last_result if last_result else []

    def _is_sufficient(self, result: List[Dict[str, Any]], context: Dict[str, Any]) -> bool:
        # Simple heuristic: any non-empty result set is considered sufficient.
        return len(result) > 0

    def _refine_question(self, question: str, last_result: List[Dict[str, Any]], context: Dict[str, Any]) -> str:
        prompt = (
            "The previous query did not yield sufficient results.\n"
            f"Original question: '{question}'\n"
            f"Last results: {last_result}\n"
            "Please refine or clarify the question or query to get more relevant results."
        )
        return self.refinement_agent.refine_query(prompt, context)

    def _refine_question_on_error(self, question: str, error_message: str, context: Dict[str, Any]) -> str:
        prompt = (
            f"An error occurred: '{error_message}'. "
            "Please simplify or modify the query to avoid errors."
        )
        return self.refinement_agent.refine_query(prompt, context)
