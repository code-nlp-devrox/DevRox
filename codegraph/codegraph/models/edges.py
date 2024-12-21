def create_contains_edge(conn, container_name, container_label, contained_name, contained_label):
    query = f"""
    MATCH (cnt:{container_label} {{name: $container_name}})
    MATCH (ctd:{contained_label} {{name: $contained_name}})
    MERGE (cnt)-[:CONTAINS]->(ctd)
    """
    conn.execute(query, {"container_name": container_name, "contained_name": contained_name})

def create_inherits_edge(conn, child_class_name, parent_class_name):
    query = """
    MATCH (child:CLASS {name: $child_name})
    MATCH (parent:CLASS {name: $parent_name})
    MERGE (child)-[:INHERITS]->(parent)
    """
    conn.execute(query, {"child_name": child_class_name, "parent_name": parent_class_name})

def create_has_method_edge(conn, class_name, method_name):
    query = """
    MATCH (c:CLASS {name: $class_name}), (m:METHOD {name: $method_name, class:$class_name})
    MERGE (c)-[:HAS_METHOD]->(m)
    """
    conn.execute(query, {"class_name": class_name, "method_name": method_name})

def create_calls_edge(conn, caller_name, callee_name):
    query = """
    MATCH (caller:FUNCTION {name: $caller_name}), (callee:FUNCTION {name: $callee_name})
    MERGE (caller)-[:CALLS]->(callee)
    """
    conn.execute(query, {"caller_name": caller_name, "callee_name": callee_name})

def create_has_note_edge(conn, symbol_name, symbol_label, note_uuid):
    query = f"""
    MATCH (s:{symbol_label} {{name: $symbol_name}})
    MATCH (n:NOTE {{uuid: $uuid}})
    MERGE (s)-[:HAS_NOTE]->(n)
    """
    conn.execute(query, {"symbol_name": symbol_name, "uuid": note_uuid})

def create_imports_edge(conn, module_name, package_name):
    """
    Create an IMPORTS edge from MODULE to PACKAGE.
    """
    query = """
    MATCH (m:MODULE {name:$module_name})
    MATCH (p:PACKAGE {name:$package_name})
    MERGE (m)-[:IMPORTS]->(p)
    """
    conn.execute(query, {"module_name": module_name, "package_name": package_name})
