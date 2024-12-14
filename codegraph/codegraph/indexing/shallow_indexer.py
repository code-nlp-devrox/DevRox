import os
from ..python_parser.python_ast_parser import PythonASTParser
from ..models.nodes import (
    create_module_node, create_class_node, create_method_node,
    create_function_node, create_field_node, create_global_var_node,
    create_note_node
)
from ..models.edges import (
    create_contains_edge, create_has_method_edge, create_has_field_edge,
    create_has_note_edge, create_calls_edge
)
from ..utils.logger import logger
from ..indexing.deep_indexer import store_inheritance_info


def shallow_index_codebase(conn, codebase_path, code_storage):
    parser = PythonASTParser(code_storage)
    inheritance_map = {}

    for root, dirs, files in os.walk(codebase_path):
        for f in files:
            if f.endswith(".py"):
                fp = os.path.join(root, f)
                symbols = parser.parse_file(fp)

                # MODULE node
                create_module_node(conn, symbols["module"], fp)

                # Module-level notes
                for note_data in symbols["notes"]:
                    note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                    create_has_note_edge(conn, symbols["module"], "MODULE", note_uuid)

                # CLASSES
                for c in symbols["classes"]:
                    create_class_node(conn, c["name"], fp, c["code_ref"])
                    create_contains_edge(conn, symbols["module"], "MODULE", c["name"], "CLASS")

                    # Notes for the class
                    for note_data in c["notes"]:
                        note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                        create_has_note_edge(conn, c["name"], "CLASS", note_uuid)

                    # Inheritance map
                    if c["inheritance"]:
                        inheritance_map[c["name"]] = c["inheritance"]

                    # Methods
                    for m in c["methods"]:
                        create_method_node(conn, m["name"], c["name"], fp, m["signature"], m["code_ref"])
                        create_has_method_edge(conn, c["name"], m["name"])

                        # Notes for methods
                        for note_data in m["notes"]:
                            note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                            create_has_note_edge(conn, m["name"], "METHOD", note_uuid)

                        # Calls for methods
                        for callee in m["calls"]:
                            create_calls_edge(conn, m["name"], callee)

                    # Fields
                    for fld in c["fields"]:
                        create_field_node(conn, fld, c["name"], fp)
                        create_has_field_edge(conn, c["name"], fld)

                # FUNCTIONS at module level
                for func in symbols["functions"]:
                    create_function_node(conn, func["name"], fp, func["signature"], func["code_ref"])
                    create_contains_edge(conn, symbols["module"], "MODULE", func["name"], "FUNCTION")

                    for note_data in func["notes"]:
                        note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                        create_has_note_edge(conn, func["name"], "FUNCTION", note_uuid)

                    # Calls for functions
                    for callee in func["calls"]:
                        create_calls_edge(conn, func["name"], callee)

                # GLOBAL VARIABLES
                for gv in symbols["globals"]:
                    create_global_var_node(conn, gv["name"], fp)
                    create_contains_edge(conn, symbols["module"], "MODULE", gv["name"], "GLOBAL_VARIABLE")

    # Store inheritance info for phase 2
    store_inheritance_info(inheritance_map)
    logger.info("Shallow indexing completed.")

