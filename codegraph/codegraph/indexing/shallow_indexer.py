import os
from ..python_parser.python_ast_parser import PythonASTParser
from ..models.nodes import (
    create_module_node, create_class_node, create_method_node,
    create_function_node, create_global_var_node, create_note_node, create_import_node
)
from ..models.edges import (
    create_contains_edge, create_has_method_edge, create_has_note_edge,
    create_calls_edge, create_imports_edge, create_uses_edge
)
from ..utils.logger import logger
from ..indexing.deep_indexer import store_inheritance_info

def shallow_index_codebase(conn, codebase_path, code_storage):
    parser = PythonASTParser(code_storage)
    inheritance_map = {}

    for root, dirs, files in os.walk(codebase_path):
        for file_name in files:
            if file_name.endswith(".py"):
                fp = os.path.join(root, file_name)

                # Read entire module source
                with open(fp, "r", encoding="utf-8") as f_obj:
                    entire_source = f_obj.read()

                # Parse this file
                symbols = parser.parse_file(fp)

                # Create MODULE node storing entire file code
                module_name = symbols["module"]
                create_module_node(conn, module_name, fp, entire_source)

                # Attach any notes at module level
                for note_data in symbols.get("notes", []):
                    note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                    create_has_note_edge(conn, module_name, "MODULE", note_uuid)

                # Add imports for the module
                imports = symbols.get("imports", [])
                for imp in imports:
                    create_import_node(conn, imp)
                    create_imports_edge(conn, module_name, imp)

                # Classes
                for c in symbols.get("classes", []):
                    class_code = c.get("code", "")
                    create_class_node(conn, c["name"], fp, class_code)
                    create_contains_edge(conn, module_name, "MODULE", c["name"], "CLASS")

                    # Class-level notes
                    for note_data in c.get("notes", []):
                        note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                        create_has_note_edge(conn, c["name"], "CLASS", note_uuid)

                    # Inheritance
                    if c.get("inheritance"):
                        inheritance_map[c["name"]] = c["inheritance"]

                    # Methods
                    for m in c.get("methods", []):
                        method_code = m.get("code", "")
                        create_method_node(conn, m["name"], c["name"], fp, m["signature"], method_code)
                        create_has_method_edge(conn, c["name"], m["name"])

                        # Notes for methods
                        for note_data in m.get("notes", []):
                            note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                            create_has_note_edge(conn, m["name"], "METHOD", note_uuid)

                        # Calls
                        for callee in m.get("calls", []):
                            create_calls_edge(conn, m["name"], callee)

                        # Optional: references (USES)
                        for used in m.get("uses", []):
                            create_uses_edge(conn, "METHOD", m["name"], used["label"], used["name"])

                # Functions
                for func in symbols.get("functions", []):
                    func_code = func.get("code", "")
                    create_function_node(conn, func["name"], fp, func["signature"], func_code)
                    create_contains_edge(conn, module_name, "MODULE", func["name"], "FUNCTION")

                    # Function notes
                    for note_data in func.get("notes", []):
                        note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                        create_has_note_edge(conn, func["name"], "FUNCTION", note_uuid)

                    # Calls
                    for callee in func.get("calls", []):
                        create_calls_edge(conn, func["name"], callee)

                    # references (USES)
                    for used in func.get("uses", []):
                        create_uses_edge(conn, "FUNCTION", func["name"], used["label"], used["name"])

                # Global variables
                for gv in symbols.get("globals", []):
                    # If you store a snippet for the variable definition, pass it here as code=gv.get("code","").
                    create_global_var_node(conn, gv["name"], fp)
                    create_contains_edge(conn, module_name, "MODULE", gv["name"], "GLOBAL_VARIABLE")

    # Store inheritance relationships for phase 2
    store_inheritance_info(inheritance_map)
    logger.info("Shallow indexing completed.")
