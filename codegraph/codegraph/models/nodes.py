import uuid

def create_note_node(conn, text, kind):
    note_uuid = str(uuid.uuid4())
    query = """
    CREATE (n:NOTE {uuid: $uuid, text: $text, kind: $kind})
    RETURN n.uuid AS note_uuid
    """
    result = conn.execute(query, {"uuid": note_uuid, "text": text, "kind": kind})
    return result[0]["note_uuid"]

def create_module_node(conn, name, file_path, code_ref):
    """
    Create a MODULE node. We now also store `code_ref` which could be the code snippet or a reference to it.
    """
    query = """
    MERGE (m:MODULE {name: $name})
    ON CREATE SET m.file_path = $file_path, m.code_ref = $code_ref
    """
    conn.execute(query, {"name": name, "file_path": file_path, "code_ref": code_ref})

def create_class_node(conn, name, file_path, code_ref):
    query = """
    MERGE (c:CLASS {name: $name})
    ON CREATE SET c.file_path = $file_path, c.code_ref = $code_ref
    """
    conn.execute(query, {"name": name, "file_path": file_path, "code_ref": code_ref})

def create_method_node(conn, name, class_name, file_path, signature, code_ref):
    query = """
    MERGE (meth:METHOD {name: $name, class: $class_name})
    ON CREATE SET meth.file_path = $file_path, meth.signature = $signature, meth.code_ref = $code_ref
    """
    conn.execute(query, {
        "name": name,
        "class_name": class_name,
        "file_path": file_path,
        "signature": signature,
        "code_ref": code_ref
    })

def create_function_node(conn, name, file_path, signature, code_ref):
    query = """
    MERGE (f:FUNCTION {name: $name})
    ON CREATE SET f.file_path = $file_path, f.signature = $signature, f.code_ref = $code_ref
    """
    conn.execute(query, {
        "name": name,
        "file_path": file_path,
        "signature": signature,
        "code_ref": code_ref
    })

def create_global_var_node(conn, name, file_path):
    query = """
    MERGE (gv:GLOBAL_VARIABLE {name: $name})
    ON CREATE SET gv.file_path = $file_path
    """
    conn.execute(query, {"name": name, "file_path": file_path})

def create_import_node(conn, package_name):
    """
    Create a PACKAGE node representing an imported package.
    """
    query = """
    MERGE (p:PACKAGE {name: $package_name})
    """
    conn.execute(query, {"package_name": package_name})
