from ..models.edges import create_inherits_edge
from ..utils.logger import logger

_inheritance_map = {}

def store_inheritance_info(inherit_map):
    """Store inheritance relationships collected during shallow indexing for later resolution."""
    global _inheritance_map
    _inheritance_map = inherit_map

def complete_cross_file_relationships(conn):
    """Resolve cross-file relationships like INHERITS."""
    for child, parents in _inheritance_map.items():
        for p in parents:
            create_inherits_edge(conn, child, p)
    logger.info("Deep indexing completed: inheritance edges resolved.")
