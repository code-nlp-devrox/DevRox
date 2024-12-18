from .translation_agent import translate_query
from ..utils.logger import logger

class PrimaryAgent:
    def __init__(self, conn):
        self.conn = conn

    def answer_question(self, question):
        logger.info(f"PrimaryAgent received question: {question}")
        cypher = translate_query(question)
        result = self.conn.execute(cypher)
        return result

