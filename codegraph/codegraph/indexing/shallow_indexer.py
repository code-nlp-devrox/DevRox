import os
from .deep_indexer import store_inheritance_info
from ..python_parser.python_ast_parser import PythonASTParser
from ..models.nodes import (
    create_module_node, create_class_node, create_method_node,
    create_function_node, create_field_node, create_global_var_node
)
from ..models.edges import create_contains_edge, create_has_method_edge, create_has_field_edge
from ..utils.logger import logger

def shallow_index_codebase(conn, codebase_path, code_storage):
    """Perform the first shallow indexing pass over the entire codebase."""
    parser = PythonASTParser(code_storage)

    # Temporary storage for inheritance relationships to be resolved in phase 2
    inheritance_map = {}

    for root, dirs, files in os.walk(codebase_path):
        for f in files:
            if f.endswith(".py"):
                fp = os.path.join(root, f)
                symbols = parser.parse_file(fp)

                # Create module node
                create_module_node(conn, symbols["module"], fp)

                for c in symbols["classes"]:
                    create_class_node(conn, c["name"], fp, c["code_ref"])
                    create_contains_edge(conn, symbols["module"], "MODULE", c["name"], "CLASS")
                    if c["inheritance"]:
                        inheritance_map[c["name"]] = c["inheritance"]

                    for m in c["methods"]:
                        create_method_node(conn, m["name"], c["name"], fp, m["signature"], m["code_ref"])
                        create_has_method_edge(conn, c["name"], m["name"])

                    for fld in c["fields"]:
                        create_field_node(conn, fld, c["name"], fp)
                        create_has_field_edge(conn, c["name"], fld)

                for func in symbols["functions"]:
                    create_function_node(conn, func["name"], fp, func["signature"], func["code_ref"])
                    create_contains_edge(conn, symbols["module"], "MODULE", func["name"], "FUNCTION")

                for gv in symbols["globals"]:
                    create_global_var_node(conn, gv["name"], fp)
                    create_contains_edge(conn, symbols["module"], "MODULE", gv["name"], "GLOBAL_VARIABLE")

    # Store inheritance info for phase 2
    store_inheritance_info(inheritance_map)
    logger.info("Shallow indexing completed.")
