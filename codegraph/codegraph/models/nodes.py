from ..utils.logger import logger

def create_module_node(conn, name, file_path):
    query = """
    MERGE (m:MODULE {name: $name})
    ON CREATE SET m.file_path = $file_path
    """
    conn.execute(query, {"name": name, "file_path": file_path})
    logger.debug(f"Created/merged MODULE node: {name}")

def create_class_node(conn, name, file_path, code_ref):
    query = """
    MERGE (c:CLASS {name: $name})
    ON CREATE SET c.file_path = $file_path, c.code_ref = $code_ref
    """
    conn.execute(query, {"name": name, "file_path": file_path, "code_ref": code_ref})
    logger.debug(f"Created/merged CLASS node: {name}")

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
    logger.debug(f"Created/merged METHOD node: {name} in class {class_name}")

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
    logger.debug(f"Created/merged FUNCTION node: {name}")

def create_field_node(conn, name, class_name, file_path):
    query = """
    MERGE (fld:FIELD {name: $name, class: $class_name})
    ON CREATE SET fld.file_path = $file_path
    """
    conn.execute(query, {"name": name, "class_name": class_name, "file_path": file_path})
    logger.debug(f"Created/merged FIELD node: {name} in class {class_name}")

def create_global_var_node(conn, name, file_path):
    query = """
    MERGE (gv:GLOBAL_VARIABLE {name: $name})
    ON CREATE SET gv.file_path = $file_path
    """
    conn.execute(query, {"name": name, "file_path": file_path})
    logger.debug(f"Created/merged GLOBAL_VARIABLE node: {name}")
