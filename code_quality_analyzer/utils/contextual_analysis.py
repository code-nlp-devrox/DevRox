import logging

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
    # Implement logic to extract relevant context for the file from the graph
    # For example, find immediate dependencies and dependents
    context_info = ""
    if file_path in graph:
        dependencies = list(graph.successors(file_path))
        dependents = list(graph.predecessors(file_path))
        context_info = f"Dependencies: {dependencies}\nDependents: {dependents}"
    return context_info
