from ..models.edges import (
    create_inherits_edge, create_imports_edge, create_calls_edge
)
from ..utils.logger import logger

_inheritance_map = {}
_calls_map = {}
_uses_map = {}
_unresolved_internal_imports = {}

def store_shallow_relationships(inherit_map, calls_map, uses_map, unresolved_imports_map):
    global _inheritance_map, _calls_map, _uses_map, _unresolved_internal_imports
    _inheritance_map = inherit_map
    _calls_map = calls_map
    _uses_map = uses_map
    _unresolved_internal_imports = unresolved_imports_map

def complete_cross_file_relationships(conn):
    """
    Phase 2: create cross-file edges for INHERITS, IMPORTS, CALLS, etc.
    """
    # 1) Class inheritance
    for child_class, parent_list in _inheritance_map.items():
        for parent_class in parent_list:
            create_inherits_edge(conn, child_class, parent_class)

    # 2) Imports
    # unresolved_internal_imports: { "importer_module": [ { "imported_module":..., "external":bool }, ...], ... }
    for importer_module, import_list in _unresolved_internal_imports.items():
        for imp in import_list:
            imported_module = imp["imported_module"]
            imported_symbol = imp.get("symbol")
            external = imp.get("external", False)
            if external:
                # => (MODULE)-[:IMPORTS]->(LIBRARY)
                create_imports_edge(conn,
                                    importer_module,
                                    imported_module,
                                    imported_symbol=imported_symbol,
                                    is_internal=False)
            else:
                # => (MODULE)-[:IMPORTS]->(MODULE)
                create_imports_edge(conn,
                                    importer_module,
                                    imported_module,
                                    imported_symbol=imported_symbol,
                                    is_internal=True)

    # 3) Cross-file calls
    # calls_map: { "funcOrMethodName": [list_of_calleeNames], ... }
    for caller_name, callees in _calls_map.items():
        for callee_name in callees:
            # If callee is in a different file or not recognized, we handle here
            # e.g. create_calls_edge
            create_calls_edge(conn, caller_name, callee_name)

    logger.info("Deep indexing completed: cross-file edges resolved.")
