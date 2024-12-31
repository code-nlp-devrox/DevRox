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
    ON CREATE SET m.file_path = $file_path,
                  m.code = $code
    """
    conn.execute(query, {
        "name": name,
        "file_path": file_path,
        "code": code
    })


def create_class_node(conn, class_name, file_path, module_name, code):
    """
    Create a CLASS node with a declared_in property referencing the module.
    """
    query = """
    MERGE (c:CLASS {name: $class_name, declared_in: $module_name})
    ON CREATE SET c.file_path = $file_path,
                  c.code = $code
    """
    conn.execute(query, {
        "class_name": class_name,
        "file_path": file_path,
        "module_name": module_name,
        "code": code
    })


def create_method_node(conn, method_name, class_name, file_path, signature, code):
    """
    Create a METHOD node, including the entire method code snippet.
    The 'class_name' property is used to associate method with its class.
    """
    query = """
    MERGE (meth:METHOD {name: $method_name, class: $class_name})
    ON CREATE SET meth.file_path = $file_path,
                  meth.signature = $signature,
                  meth.code = $code
    """
    conn.execute(query, {
        "method_name": method_name,
        "class_name": class_name,
        "file_path": file_path,
        "signature": signature,
        "code": code
    })


def create_function_node(conn, func_name, file_path, module_name, signature, code):
    """
    Create a FUNCTION node with the entire function code,
    plus a 'declared_in' property referencing the module.
    """
    query = """
    MERGE (f:FUNCTION {name: $func_name, declared_in: $module_name})
    ON CREATE SET f.file_path = $file_path,
                  f.signature = $signature,
                  f.code = $code
    """
    conn.execute(query, {
        "func_name": func_name,
        "file_path": file_path,
        "module_name": module_name,
        "signature": signature,
        "code": code
    })


def create_global_var_node(conn, var_name, file_path, module_name, code=None):
    """
    Create a GLOBAL_VARIABLE node with declared_in referencing the module.
    Optionally store code snippet if available.
    """
    query = """
    MERGE (gv:GLOBAL_VARIABLE {name: $var_name, declared_in: $module_name})
    ON CREATE SET gv.file_path = $file_path
    """ + (", gv.code = $code" if code else "")

    params = {
        "var_name": var_name,
        "module_name": module_name,
        "file_path": file_path
    }
    if code:
        params["code"] = code

    conn.execute(query, params)


def create_library_node(conn, library_name, import_type="direct", alias=None, is_from_import=False):
    """
    Create a LIBRARY node for an external library or package.
    """
    query = """
    MERGE (lib:LIBRARY {name: $library_name})
    ON CREATE SET lib.import_type = $import_type,
                  lib.alias = $alias,
                  lib.is_from_import = $is_from_import
    """
    conn.execute(query, {
        "library_name": library_name,
        "import_type": import_type,
        "alias": alias,
        "is_from_import": is_from_import
    })
