import time
from typing import Any, Dict, List, Optional, Callable
from ..utils.logger import logger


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
                 primary_agent,
                 refinement_agent,
                 max_iterations: int = 1,
                 initial_backoff: float = 1.0,
                 max_backoff: float = 8.0,
                 sufficiency_callback: Optional[Callable[[List[Dict[str, Any]], Dict[str, Any]], bool]] = None):
        self.primary_agent = primary_agent
        self.refinement_agent = refinement_agent
        self.max_iterations = max_iterations
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.sufficiency_callback = sufficiency_callback or self.default_sufficiency_callback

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

                if self.sufficiency_callback(result, context):
                    logger.info(f"Sufficient results found on attempt {attempt}: {result}")
                    return result

                logger.warning(f"Insufficient results on attempt {attempt}, seeking refinement.")
                current_question = self._refine_question(current_question, result, context)

                time.sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)
                last_result = result

            except Exception as e:
                logger.error(f"Error on attempt {attempt}: {e}", exc_info=True)
                current_question = self._refine_question_on_error(question, str(e), context)
                time.sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)

        logger.error(f"Failed to produce sufficient results after {self.max_iterations} attempts.")
        return last_result if last_result else []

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
            f"Original question: '{question}'\n"
            "Please simplify or modify the question to avoid errors and produce the correct, relevant graph results."
        )
        return self.refinement_agent.refine_query(prompt, context)

    def default_sufficiency_callback(self, result: List[Dict[str, Any]], context: Dict[str, Any]) -> bool:
        """
        A default callback that tries to be more meaningfully aligned with the graph structure and context.
        For example, if context specifies an expected label and file_path, verify them.
        If context doesn't specify these, just check if result is non-empty.
        """
        if not result:
            return False

        expected_label = context.get("expected_label")
        expected_file_path = context.get("expected_file_path")

        # If we have expected constraints, verify each record meets them
        for record in result:
            # The record structure depends on how primary_agent returns data.
            # Suppose primary_agent returns something like: [{"name": ..., "label": "CLASS", "file_path": "..."}]
            # We check if "label" and "file_path" match expectations.

            label = record.get("label")
            fp = record.get("file_path")

            if expected_label and label != expected_label:
                return False
            if expected_file_path and fp != expected_file_path:
                return False

        # If all records match expectations, results are sufficient
        return True
