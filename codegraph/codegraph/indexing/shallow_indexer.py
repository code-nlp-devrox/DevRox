import os
from ..python_parser.ast_parser import parse_file_ast
from ..models.nodes import (
    create_module_node, create_class_node, create_function_node,
    create_global_var_node, create_note_node, create_library_node,
    create_method_node
)
from ..models.edges import (
    create_contains_edge, create_has_note_edge, create_has_method_edge,
    create_calls_edge
)
from ..utils.logger import logger
from ..indexing.deep_indexer import store_shallow_relationships

def file_path_to_module_name(file_path):
    base_name = os.path.basename(file_path)
    if base_name.endswith(".py"):
        base_name = base_name[:-3]
    return base_name

def check_if_internal(import_name, all_module_names):
    # substring check
    for mod_name in all_module_names:
        if mod_name in import_name:
            return True
    return False

def shallow_index_codebase(conn, codebase_path):
    inheritance_map = {}
    calls_map = {}
    uses_map = {}
    unresolved_internal_imports = {}

    discovered_module_names = set()
    for root, dirs, files in os.walk(codebase_path):
        for file_name in files:
            if file_name.endswith(".py"):
                fp = os.path.join(root, file_name)
                mod_name = file_path_to_module_name(fp)
                discovered_module_names.add(mod_name)

    for root, dirs, files in os.walk(codebase_path):
        for file_name in files:
            if file_name.endswith(".py"):
                fp = os.path.join(root, file_name)
                try:
                    symbols = parse_file_ast(fp)
                except Exception as e:
                    logger.error(f"Failed to parse {fp}: {e}")
                    continue

                module_name = file_path_to_module_name(fp)
                symbols["module"] = module_name

                with open(fp, "r", encoding="utf-8") as fr:
                    entire_source = fr.read()

                # Create MODULE node
                create_module_node(conn, module_name, fp, entire_source)

                # If there's any module-level docstrings in symbols["notes"], attach them
                for note_data in symbols.get("notes", []):
                    note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                    create_has_note_edge(conn, module_name, "MODULE", note_uuid)

                # Handle imports
                for imp in symbols.get("imports", []):
                    lib_name = imp["name"]
                    imported_symbol = imp.get("symbol")
                    alias = imp.get("alias")
                    import_type = imp.get("type")
                    is_from_import = imp.get("is_from", False)

                    is_internal = check_if_internal(lib_name, discovered_module_names)
                    if is_internal:
                        unresolved_internal_imports.setdefault(module_name, []).append({
                            "imported_module": lib_name,
                            "symbol": imported_symbol,
                            "alias": alias,
                            "import_type": import_type,
                            "is_from_import": is_from_import,
                            "external": False
                        })
                    else:
                        # external => library node
                        create_library_node(conn, lib_name, import_type=import_type,
                                            alias=alias, is_from_import=is_from_import)
                        unresolved_internal_imports.setdefault(module_name, []).append({
                            "imported_module": lib_name,
                            "symbol": imported_symbol,
                            "alias": alias,
                            "import_type": import_type,
                            "is_from_import": is_from_import,
                            "external": True
                        })

                # Classes and their methods
                for cls in symbols.get("classes", []):
                    cls_name = cls["name"]
                    cls_code = cls["code"]
                    base_list = cls.get("inheritance", [])

                    # (MODULE)-[:CONTAINS]->(CLASS)
                    create_class_node(conn, cls_name, fp, module_name, cls_code)
                    create_contains_edge(conn, module_name, "MODULE", cls_name, "CLASS")

                    # notes => docstring
                    for note_data in cls.get("notes", []):
                        note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                        create_has_note_edge(conn, cls_name, "CLASS", note_uuid)

                    # store inheritance
                    if base_list:
                        inheritance_map[cls_name] = base_list

                    # handle methods
                    if "methods" in cls:
                        for meth_info in cls["methods"]:
                            m_name = meth_info["name"]
                            m_code = meth_info["code"]
                            calls = meth_info.get("calls", [])
                            docstring_m = meth_info.get("notes", [])
                            signature_m = meth_info.get("signature", f"{m_name}()")

                            # create a METHOD node
                            create_method_node(conn, m_name, cls_name, fp, signature_m, m_code)
                            # (CLASS)-[:HAS_METHOD]->(METHOD)
                            create_has_method_edge(conn, cls_name, m_name)

                            # optionally also do (MODULE)-[:CONTAINS]->(METHOD) if you want
                            create_contains_edge(conn, module_name, "MODULE", m_name, "METHOD")

                            # docstring on the method
                            for nd in docstring_m:
                                note_uuid = create_note_node(conn, nd["text"], nd["kind"])
                                # (METHOD)-[:HAS_NOTE]->(NOTE)
                                create_has_note_edge(conn, m_name, "METHOD", note_uuid)

                            # calls => local or cross-file references
                            if calls:
                                # If the callee is in same file, create the CALLS edge now
                                # For cross-file, store for deep pass. We'll do a naive local approach:
                                for callee_name in calls:
                                    # if callee is in the same file as a function or method:
                                    # do immediate edge
                                    # otherwise store for deep pass
                                    # We'll do immediate if we see it in the same file's "functions" or methods
                                    same_file_methods = [x["name"] for x in cls.get("methods", [])]
                                    same_file_funcs = [x["name"] for x in symbols.get("functions", [])]

                                    if callee_name in same_file_methods or callee_name in same_file_funcs:
                                        # local call
                                        create_calls_edge(conn, m_name, callee_name)
                                    else:
                                        # store for cross-file resolution
                                        calls_map.setdefault(m_name, []).append(callee_name)

                # top-level functions
                for func in symbols.get("functions", []):
                    func_name = func["name"]
                    func_code = func["code"]
                    signature = func.get("signature", f"{func_name}()")
                    calls = func.get("calls", [])

                    create_function_node(conn, func_name, fp, module_name, signature, func_code)
                    create_contains_edge(conn, module_name, "MODULE", func_name, "FUNCTION")

                    for note_data in func.get("notes", []):
                        note_uuid = create_note_node(conn, note_data["text"], note_data["kind"])
                        create_has_note_edge(conn, func_name, "FUNCTION", note_uuid)

                    # handle calls
                    if calls:
                        for callee_name in calls:
                            # check if same-file
                            # same file function names
                            same_file_funcs = [f["name"] for f in symbols["functions"]]
                            # or methods in any class
                            same_file_methods = []
                            for c_ in symbols["classes"]:
                                for m_ in c_.get("methods", []):
                                    same_file_methods.append(m_["name"])

                            if callee_name in same_file_funcs or callee_name in same_file_methods:
                                # local call => create edge
                                create_calls_edge(conn, func_name, callee_name)
                            else:
                                # cross-file => store for deep pass
                                calls_map.setdefault(func_name, []).append(callee_name)

                # Globals
                for gv in symbols.get("globals", []):
                    gv_name = gv["name"]
                    gv_code = gv.get("code", "")
                    create_global_var_node(conn, gv_name, fp, module_name, gv_code)
                    create_contains_edge(conn, module_name, "MODULE", gv_name, "GLOBAL_VARIABLE")

    # final store for deep pass
    store_shallow_relationships(inheritance_map, calls_map, uses_map, unresolved_internal_imports)
    logger.info("Shallow indexing completed.")
