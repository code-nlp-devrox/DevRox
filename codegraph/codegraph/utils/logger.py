import logging
from ..config import LOG_LEVEL

logger = logging.getLogger("codegraph")
logger.setLevel(LOG_LEVEL.upper())

ch = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)
