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

def create_has_field_edge(conn, class_name, field_name):
    query = """
    MATCH (c:CLASS {name: $class_name}), (f:FIELD {name: $field_name, class:$class_name})
    MERGE (c)-[:HAS_FIELD]->(f)
    """
    conn.execute(query, {"class_name": class_name, "field_name": field_name})

def create_uses_edge(conn, user_label, user_name, used_label, used_name):
    query = f"""
    MATCH (u:{user_label} {{name:$user_name}})
    MATCH (v:{used_label} {{name:$used_name}})
    MERGE (u)-[:USES]->(v)
    """
    conn.execute(query, {"user_name": user_name, "used_name": used_name})

def create_calls_edge(conn, caller_name, callee_name):
    query = """
    MATCH (caller:FUNCTION {name: $caller_name}), (callee:FUNCTION {name: $callee_name})
    MERGE (caller)-[:CALLS]->(callee)
    """
    conn.execute(query, {"caller_name": caller_name, "callee_name": callee_name})

def create_tests_edge(conn, test_name, tested_name):
    query = """
    MATCH (test:FUNCTION {name: $test_name}), (target:FUNCTION {name: $tested_name})
    MERGE (test)-[:TESTS]->(target)
    """
    conn.execute(query, {"test_name": test_name, "tested_name": tested_name})

def create_has_note_edge(conn, symbol_name, symbol_label, note_uuid):
    """
    Link a NOTE to a symbol node using the uuid property.
    """
    query = f"""
    MATCH (s:{symbol_label} {{name: $symbol_name}})
    MATCH (n:NOTE {{uuid: $uuid}})
    MERGE (s)-[:HAS_NOTE]->(n)
    """
    conn.execute(query, {"symbol_name": symbol_name, "uuid": note_uuid})
