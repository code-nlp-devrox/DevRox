def create_contains_edge(conn, container_name, container_label, contained_name, contained_label):
    """
    (MODULE)-[:CONTAINS]->(CLASS|FUNCTION|METHOD|GLOBAL_VARIABLE)
    """
    query = f"""
    MATCH (cnt:{container_label} {{name: $container_name}})
    MATCH (ctd:{contained_label} {{name: $contained_name}})
    MERGE (cnt)-[:CONTAINS]->(ctd)
    """
    conn.execute(query, {"container_name": container_name, "contained_name": contained_name})


def create_inherits_edge(conn, child_class_name, parent_class_name):
    """
    (CLASS)-[:INHERITS]->(CLASS)
    """
    query = """
    MATCH (child:CLASS {name: $child_name})
    MATCH (parent:CLASS {name: $parent_name})
    MERGE (child)-[:INHERITS]->(parent)
    """
    conn.execute(query, {"child_name": child_class_name, "parent_name": parent_class_name})


def create_has_method_edge(conn, class_name, method_name):
    """
    (CLASS)-[:HAS_METHOD]->(METHOD)
    """
    query = """
    MATCH (c:CLASS {name: $class_name})
    MATCH (m:METHOD {name: $method_name, class: $class_name})
    MERGE (c)-[:HAS_METHOD]->(m)
    """
    conn.execute(query, {"class_name": class_name, "method_name": method_name})


def create_calls_edge(conn, caller_name, callee_name):
    """
    (FUNCTION|METHOD)-[:CALLS]->(FUNCTION|METHOD)
    """
    query = """
    MATCH (caller)
    WHERE (caller:FUNCTION OR caller:METHOD) AND caller.name = $caller_name
    MATCH (callee)
    WHERE (callee:FUNCTION OR callee:METHOD) AND callee.name = $callee_name
    MERGE (caller)-[:CALLS]->(callee)
    """
    conn.execute(query, {"caller_name": caller_name, "callee_name": callee_name})


def create_has_note_edge(conn, symbol_name, symbol_label, note_uuid):
    """
    (ANY node)-[:HAS_NOTE]->(NOTE)
    """
    query = f"""
    MATCH (s:{symbol_label} {{name: $symbol_name}})
    MATCH (n:NOTE {{uuid: $uuid}})
    MERGE (s)-[:HAS_NOTE]->(n)
    """
    conn.execute(query, {"symbol_name": symbol_name, "uuid": note_uuid})


def create_imports_edge(conn, module_name, imported_name, imported_symbol=None, is_internal=False):
    """
    Creates an IMPORTS edge from one MODULE to either another MODULE (if is_internal=True)
    or to a LIBRARY (if is_internal=False).
    """
    if is_internal:
        # (MODULE)-[:IMPORTS]->(MODULE)
        if imported_symbol:
            query = """
            MATCH (m:MODULE {name: $module_name})
            MATCH (m2:MODULE {name: $imported_name})
            MERGE (m)-[:IMPORTS {symbol: $symbol}]->(m2)
            """
            params = {
                "module_name": module_name,
                "imported_name": imported_name,
                "symbol": imported_symbol
            }
        else:
            query = """
            MATCH (m:MODULE {name: $module_name})
            MATCH (m2:MODULE {name: $imported_name})
            MERGE (m)-[:IMPORTS]->(m2)
            """
            params = {
                "module_name": module_name,
                "imported_name": imported_name
            }
    else:
        # (MODULE)-[:IMPORTS]->(LIBRARY)
        if imported_symbol:
            query = """
            MATCH (m:MODULE {name: $module_name})
            MATCH (lib:LIBRARY {name: $library_name})
            MERGE (m)-[:IMPORTS {symbol: $symbol}]->(lib)
            """
            params = {
                "module_name": module_name,
                "library_name": imported_name,
                "symbol": imported_symbol
            }
        else:
            query = """
            MATCH (m:MODULE {name: $module_name})
            MATCH (lib:LIBRARY {name: $library_name})
            MERGE (m)-[:IMPORTS]->(lib)
            """
            params = {
                "module_name": module_name,
                "library_name": imported_name
            }

    conn.execute(query, params)


def create_uses_edge(conn, user_label, user_name, used_label, used_name):
    """
    (FUNCTION|METHOD) -[:USES]-> (CLASS|METHOD|FUNCTION|GLOBAL_VARIABLE)
    """
    query = f"""
    MATCH (u:{user_label} {{name: $user_name}})
    MATCH (v:{used_label} {{name: $used_name}})
    MERGE (u)-[:USES]->(v)
    """
    conn.execute(query, {"user_name": user_name, "used_name": used_name})
