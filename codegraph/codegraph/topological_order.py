from collections import defaultdict, deque
from neo4j import GraphDatabase

def layered_topological_order(driver):
    """
    Generates layers of modules that can be processed in parallel.
    Each layer is a list of (file_path, node_id) for modules whose
    dependencies have already been documented.

    Yields successive layers until all modules are processed.
    """

    with driver.session() as session:
        # 1) Fetch all modules (id, file_path)
        query_modules = """
        MATCH (m:MODULE)
        RETURN id(m) AS node_id, m.file_path AS file_path
        """
        modules = session.run(query_modules).values()  # list of [node_id, file_path]

        # 2) Build adjacency (for removing edges) and in-degree counters
        #    We'll store: neighbors[node_id] = list of modules that depend on node_id
        #    in_degree[ node_id ] = count of how many modules it depends on
        query_edges = """
        MATCH (m1:MODULE)-[:DEPENDS_ON]->(m2:MODULE)
        RETURN id(m1) AS from_id, id(m2) AS to_id
        """
        edges = session.run(query_edges).values()  # list of [from_id, to_id]

    neighbors = defaultdict(list)
    in_degree = defaultdict(int)

    # Initialize in_degree to 0 for all modules
    for node_id, file_path in modules:
        in_degree[node_id] = 0

    # Fill adjacency and in_degree
    for from_id, to_id in edges:
        neighbors[to_id].append(from_id)  # to_id -> list of from_ids that depend on it
        in_degree[from_id] += 1          # from_id depends on to_id

    # Convert modules list to a dictionary for easy lookup
    nodeid_to_path = {n: fp for (n, fp) in modules}

    # 3) Queue for modules that are ready to process (in-degree = 0)
    #    We'll form each "layer" from these available nodes.
    ready_queue = deque([n for n, deg in in_degree.items() if deg == 0])

    # 4) Build layers
    while ready_queue:
        # Everything currently in the ready_queue forms the "next layer"
        layer_size = len(ready_queue)
        layer = []
        for _ in range(layer_size):
            node_id = ready_queue.popleft()
            file_path = nodeid_to_path[node_id]
            layer.append((file_path, node_id))

        # Yield this entire layer for parallel processing
        yield layer

        # After the layer is processed, "remove" these nodes from the graph,
        # decreasing the in-degree of nodes that depend on them
        for file_path, node_id in layer:
            # For each neighbor that depends on node_id
            for dep in neighbors[node_id]:
                in_degree[dep] -= 1
                if in_degree[dep] == 0:
                    ready_queue.append(dep)
