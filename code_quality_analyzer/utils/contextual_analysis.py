import logging
import os

def contextualize_code_chunks(code_chunks, dependency_graphs):
    contextualized_chunks = []
    for chunk in code_chunks:
        file_path = chunk['file_path']
        language = chunk['language']
        # Get the dependency graph for the language
        graph = dependency_graphs.get(language, None)
        context = ""
        if graph:
            # Extract context from the dependency graph
            context = extract_context_from_graph(file_path, graph)
        chunk['context'] = context
        contextualized_chunks.append(chunk)
    logging.info("Code chunks contextualized.")
    return contextualized_chunks

def extract_context_from_graph(file_path, graph):
    node_name = os.path.relpath(file_path)
    context_info = ""
    if node_name in graph:
        dependencies = list(graph.successors(node_name))
        dependents = list(graph.predecessors(node_name))
        context_info = f"Dependencies: {dependencies}\nDependents: {dependents}"
    else:
        context_info = "No dependencies found."
    return context_info
