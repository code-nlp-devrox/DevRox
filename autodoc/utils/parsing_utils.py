import ast

def parse_python_file(file_path):
    with open(file_path, 'r') as file:
        source = file.read()
    tree = ast.parse(source, filename=file_path)
    code_elements = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            code_elements.append({'type': 'class', 'name': node.name, 'lineno': node.lineno})
        elif isinstance(node, ast.FunctionDef):
            code_elements.append({'type': 'function', 'name': node.name, 'lineno': node.lineno})
    return code_elements
