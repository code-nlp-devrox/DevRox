import os
import logging
import ast
import networkx as nx

def generate_dependency_graphs(repo_dir, languages):
    dependency_graphs = {}
    for language in languages:
        if language == 'Python':
            graph = generate_python_dependency_graph(repo_dir)
            dependency_graphs['Python'] = graph
        elif language == 'Java':
            graph = generate_java_dependency_graph(repo_dir)
            dependency_graphs['Java'] = graph
        # Add other languages as needed
    logging.info("Dependency graphs generated.")
    return dependency_graphs

def generate_python_dependency_graph(repo_dir):
    graph = nx.DiGraph()
    py_files = []
    module_name_map = {}

    # Map file paths to module names
    for root, _, files in os.walk(repo_dir):
        for file in files:
            if file.endswith('.py'):
                full_path = os.path.join(root, file)
                # Generate a module name by replacing slashes with dots and removing the .py extension
                relative_path = os.path.relpath(full_path, repo_dir)
                module_name = relative_path.replace(os.sep, '.')[:-3]  # Remove '.py'
                module_name_map[module_name] = relative_path
                py_files.append((full_path, module_name))

    for py_file, module_name in py_files:
        try:
            imports = find_imports_in_file(py_file)
            node_name = module_name_map[module_name]
            for imp in imports:
                # Check if the import is part of the project
                if imp in module_name_map:
                    imp_node_name = module_name_map[imp]
                    graph.add_edge(node_name, imp_node_name)
                else:
                    # External module; you can choose to include or exclude these
                    pass  # Skip external modules
        except Exception as e:
            logging.warning(f"Error processing {py_file}: {e}")

    return graph

def find_imports_in_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        node = ast.parse(f.read(), file_path)
    imports = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Import):
            for alias in child.names:
                imports.add(alias.name)
        elif isinstance(child, ast.ImportFrom):
            module = child.module
            if module:
                imports.add(module)
    return imports

def generate_java_dependency_graph(repo_dir):
    # Placeholder for Java dependency graph generation
    graph = {}
    return graph

# Implement similar functions for other languages as needed
