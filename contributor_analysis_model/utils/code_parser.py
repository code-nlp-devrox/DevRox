# utils/code_parser.py

import os
import ast
import networkx as nx

def parse_codebase(repo_path):
    """
    Parse the codebase and build ASTs for each Python file.
    """
    code_elements = {}
    for root, _, files in os.walk(repo_path):
        for file in files:
            if file.endswith('.py'):
                filepath = os.path.join(root, file)
                with open(filepath, 'r', encoding='utf-8') as f:
                    try:
                        code = f.read()
                        tree = ast.parse(code)
                        code_elements[filepath] = tree
                    except SyntaxError:
                        continue
    return code_elements

def build_code_graph(code_elements):
    """
    Build a code graph including functions, classes, methods, and their relationships.
    """
    graph = nx.DiGraph()
    for filepath, tree in code_elements.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                class_name = f"{filepath}:{node.name}"
                graph.add_node(class_name, type='Class')
                # Add methods
                for body_item in node.body:
                    if isinstance(body_item, ast.FunctionDef):
                        method_name = f"{class_name}.{body_item.name}"
                        graph.add_node(method_name, type='Method')
                        graph.add_edge(class_name, method_name)
                        # Add method calls
                        for child in ast.walk(body_item):
                            if isinstance(child, ast.Call):
                                called_name = get_full_name(child.func)
                                if called_name:
                                    graph.add_edge(method_name, called_name)
            elif isinstance(node, ast.FunctionDef):
                func_name = f"{filepath}:{node.name}"
                graph.add_node(func_name, type='Function')
                # Add function calls
                for child in ast.walk(node):
                    if isinstance(child, ast.Call):
                        called_name = get_full_name(child.func)
                        if called_name:
                            graph.add_edge(func_name, called_name)
    return graph

def get_full_name(node):
    """
    Helper function to get the full name of a called function or method.
    """
    if isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Attribute):
        value = get_full_name(node.value)
        if value:
            return f"{value}.{node.attr}"
    return None

def get_file_structure(repo_path):
    """
    Get the file system structure of the repository.
    """
    file_structure = {}
    for root, dirs, files in os.walk(repo_path):
        rel_root = os.path.relpath(root, repo_path)
        file_structure[rel_root] = files
    return file_structure
