from ..utils.logger import logger

def execute_query(conn, query):
    result = conn.execute(query)
    records = [record.data() for record in result]
    logger.debug(f"Query returned {len(records)} records.")
    return records
