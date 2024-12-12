from ..utils.logger import logger


class PrimaryAgent:
    def __init__(self, conn, translation_agent):
        self.conn = conn
        self.translation_agent = translation_agent

    def answer_question(self, question):
        logger.info(f"PrimaryAgent received question: {question}")
        cypher = self.translation_agent.translate_query(question)

        # Now conn.execute returns a list of records directly
        records = self.conn.execute(cypher)
        logger.debug(f"PrimaryAgent returned {len(records)} records.")
        return records

