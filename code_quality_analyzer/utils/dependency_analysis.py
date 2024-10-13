# utils/dependency_analysis.py

import os
import logging
from pathlib import Path
import subprocess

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
    try:
        import snakefood
    except ImportError:
        subprocess.check_call(['pip', 'install', 'snakefood'])
        import snakefood

    from snakefood.importfinder import ImportFinder
    import networkx as nx

    graph = nx.DiGraph()
    finder = ImportFinder()

    for root, _, files in os.walk(repo_dir):
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                try:
                    imports = finder.find_imports(file_path)
                    for imp in imports:
                        graph.add_edge(file_path, imp)
                except Exception as e:
                    logging.warning(f"Error processing {file_path}: {e}")
    # Save graph to file if needed
    return graph

def generate_java_dependency_graph(repo_dir):
    # Placeholder for Java dependency graph generation
    # Implement using tools like jdeps or custom parsing
    graph = {}
    return graph

# Implement similar functions for other languages
