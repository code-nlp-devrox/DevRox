import logging
import os

# Use os.getenv to get the log level from environment variables with a default value
log_level = os.getenv("LOG_LEVEL", "INFO")

logger = logging.getLogger("codegraph")
logger.setLevel(log_level.upper())

ch = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)
