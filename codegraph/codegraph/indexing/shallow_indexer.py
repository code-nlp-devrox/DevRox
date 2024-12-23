import os
from ..python_parser.python_ast_parser import PythonASTParser
from ..models.nodes import (
    create_module_node, create_class_node, create_method_node,
    create_function_node, create_global_var_node, create_note_node, create_import_node
)
from ..models.edges import (
    create_contains_edge, create_has_method_edge, create_has_note_edge, create_calls_edge, create_imports_edge
)
from ..utils.logger import logger
from ..indexing.deep_indexer import store_inheritance_info

def shallow_index_codebase(conn, codebase_path, code_storage):
    parser = PythonASTParser(code_storage)
    inheritance_map = {}

    for root, dirs, files in os.walk(codebase_path):
        for py_file in files:
            if py_file.endswith(".py"):
                # Build the full path
                fp = os.path.join(root, py_file)

                # Now open `fp`
                with open(fp, "r", encoding="utf-8") as f_obj:
                    source_code = f_obj.read()

                # Use parser on this file
                symbols = parser.parse_file(fp)

                # Create the MODULE node with its code
                module_name = symbols["module"]
                create_module_node(conn, module_name, fp, source_code)

                # Associate notes at module level
                for note_data in symbols["notes"]:
                    note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                    create_has_note_edge(conn, module_name, "MODULE", note_uuid)

                # Add imports for the module
                imports = symbols.get("imports", [])
                for imp in imports:
                    create_import_node(conn, imp)
                    create_imports_edge(conn, module_name, imp)

                # CLASSES
                for c in symbols["classes"]:
                    create_class_node(conn, c["name"], fp, c["code_ref"])
                    create_contains_edge(conn, module_name, "MODULE", c["name"], "CLASS")

                    # Class notes
                    for note_data in c["notes"]:
                        note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                        create_has_note_edge(conn, c["name"], "CLASS", note_uuid)

                    # Inheritance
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

                # FUNCTIONS at module level
                for func in symbols["functions"]:
                    create_function_node(conn, func["name"], fp, func["signature"], func["code_ref"])
                    create_contains_edge(conn, module_name, "MODULE", func["name"], "FUNCTION")

                    for note_data in func["notes"]:
                        note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                        create_has_note_edge(conn, func["name"], "FUNCTION", note_uuid)

                    # Calls for functions
                    for callee in func["calls"]:
                        create_calls_edge(conn, func["name"], callee)

                # GLOBAL VARIABLES
                for gv in symbols["globals"]:
                    create_global_var_node(conn, gv["name"], fp)
                    create_contains_edge(conn, module_name, "MODULE", gv["name"], "GLOBAL_VARIABLE")

    # Store inheritance info for phase 2
    store_inheritance_info(inheritance_map)
    logger.info("Shallow indexing completed.")
