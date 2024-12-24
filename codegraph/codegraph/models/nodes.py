import uuid

def create_note_node(conn, text, kind):
    """
    Creates a NOTE node with a unique uuid.
    """
    note_uuid = str(uuid.uuid4())
    query = """
    CREATE (n:NOTE {uuid: $uuid, text: $text, kind: $kind})
    RETURN n.uuid AS note_uuid
    """
    result = conn.execute(query, {"uuid": note_uuid, "text": text, "kind": kind})
    return result[0]["note_uuid"]

def create_module_node(conn, name, file_path, code):
    """
    Create a MODULE node. Storing the entire module's code in the `code` property.
    """
    query = """
    MERGE (m:MODULE {name: $name})
    ON CREATE SET m.file_path = $file_path, m.code = $code
    """
    conn.execute(query, {
        "name": name,
        "file_path": file_path,
        "code": code
    })

def create_class_node(conn, name, file_path, code):
    """
    Create a CLASS node and store the entire code snippet for that class.
    """
    query = """
    MERGE (c:CLASS {name: $name})
    ON CREATE SET c.file_path = $file_path, c.code = $code
    """
    conn.execute(query, {
        "name": name,
        "file_path": file_path,
        "code": code
    })

def create_method_node(conn, name, class_name, file_path, signature, code):
    """
    Create a METHOD node, including the entire method code snippet.
    """
    query = """
    MERGE (meth:METHOD {name: $name, class: $class_name})
    ON CREATE SET meth.file_path = $file_path, meth.signature = $signature, meth.code = $code
    """
    conn.execute(query, {
        "name": name,
        "class_name": class_name,
        "file_path": file_path,
        "signature": signature,
        "code": code
    })

def create_function_node(conn, name, file_path, signature, code):
    """
    Create a FUNCTION node with the entire function code.
    """
    query = """
    MERGE (f:FUNCTION {name: $name})
    ON CREATE SET f.file_path = $file_path, f.signature = $signature, f.code = $code
    """
    conn.execute(query, {
        "name": name,
        "file_path": file_path,
        "signature": signature,
        "code": code
    })

def create_global_var_node(conn, name, file_path, code=None):
    """
    Create a GLOBAL_VARIABLE node. Optionally store its snippet in `code` if available.
    """
    query = """
    MERGE (gv:GLOBAL_VARIABLE {name: $name})
    ON CREATE SET gv.file_path = $file_path
    """ + (", gv.code = $code" if code else "")

    params = {"name": name, "file_path": file_path}
    if code:
        params["code"] = code

    conn.execute(query, params)

def create_import_node(conn, package_name):
    """
    Create a PACKAGE node for an imported library or package.
    """
    query = """
    MERGE (p:PACKAGE {name: $package_name})
    """
    conn.execute(query, {"package_name": package_name})
