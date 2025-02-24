from collections import defaultdict, deque
from typing import Dict, List, Tuple, Set
from collections import defaultdict


class FileRelevanceScorer:
    def __init__(self, driver, min_score_threshold=0.1):
        """
        Initialize the file relevance scorer.

        Args:
            driver: Neo4j driver instance
            min_score_threshold: Minimum score (0-1) for a file to be considered relevant
        """
        self.driver = driver
        self.min_score_threshold = min_score_threshold

    def compute_file_scores(self) -> Dict[str, float]:
        """
        Compute relevance scores for all files in the codebase.
        Returns a dictionary mapping file paths to their relevance scores (0-1).
        """
        # Collect all metrics
        dependency_scores = self._compute_dependency_scores()
        complexity_scores = self._compute_complexity_scores()
        usage_scores = self._compute_usage_scores()

        # Combine scores with weights
        combined_scores = {}
        for file_path in dependency_scores:
            combined_scores[file_path] = (
                    0.4 * dependency_scores.get(file_path, 0) +  # Dependency structure weight
                    0.3 * complexity_scores.get(file_path, 0) +  # Code complexity weight
                    0.3 * usage_scores.get(file_path, 0)  # Usage/connectivity weight
            )

        return combined_scores

    def _compute_dependency_scores(self) -> Dict[str, float]:
        """Calculate scores based on module dependency structure."""
        with self.driver.session() as session:
            # Get dependency relationships
            query = """
            MATCH (m:MODULE)
            OPTIONAL MATCH (m)-[:DEPENDS_ON]->(dep:MODULE)
            OPTIONAL MATCH (other:MODULE)-[:DEPENDS_ON]->(m)
            WITH m.file_path AS file_path,
                 COUNT(DISTINCT dep) AS num_dependencies,
                 COUNT(DISTINCT other) AS num_dependents
            RETURN file_path, num_dependencies, num_dependents
            """
            result = session.run(query)

            # Calculate dependency scores
            scores = {}
            max_deps = 1  # To avoid division by zero
            max_dependents = 1

            # First pass to get maximums
            dependencies = []
            for record in result:
                dependencies.append((
                    record["file_path"],
                    record["num_dependencies"],
                    record["num_dependents"]
                ))
                max_deps = max(max_deps, record["num_dependencies"])
                max_dependents = max(max_dependents, record["num_dependents"])

            # Second pass to calculate normalized scores
            for file_path, num_deps, num_dependents in dependencies:
                # Files with many dependents are likely more important
                dependent_score = num_dependents / max_dependents
                # Files with few dependencies might be more core to the codebase
                dependency_score = 1 - (num_deps / max_deps)
                # Combine scores with weight towards having dependents
                scores[file_path] = (0.7 * dependent_score + 0.3 * dependency_score)

            return scores

    def _compute_complexity_scores(self) -> Dict[str, float]:
        """Calculate scores based on code complexity and size."""
        with self.driver.session() as session:
            query = """
            MATCH (m:MODULE)
            OPTIONAL MATCH (m)-[:CONTAINS]->(c:CLASS)
            OPTIONAL MATCH (m)-[:CONTAINS]->(f:FUNCTION)
            WITH m.file_path AS file_path,
                 m.code AS code,
                 COUNT(DISTINCT c) AS num_classes,
                 COUNT(DISTINCT f) AS num_functions
            RETURN file_path, code, num_classes, num_functions
            """
            result = session.run(query)

            scores = {}
            max_size = 1
            max_symbols = 1

            # First pass for maximums
            files = []
            for record in result:
                code = record["code"] or ""
                num_lines = len(code.splitlines())
                num_symbols = record["num_classes"] + record["num_functions"]

                files.append((
                    record["file_path"],
                    num_lines,
                    num_symbols
                ))

                max_size = max(max_size, num_lines)
                max_symbols = max(max_symbols, num_symbols)

            # Second pass for scoring
            for file_path, num_lines, num_symbols in files:
                # Normalize metrics
                size_score = num_lines / max_size
                symbol_score = num_symbols / max_symbols

                # Combine metrics with diminishing returns for very large files
                size_factor = min(size_score, 0.7)  # Cap size importance
                scores[file_path] = (0.4 * size_factor + 0.6 * symbol_score)

            return scores

    def _compute_usage_scores(self) -> Dict[str, float]:
        """Calculate scores based on symbol usage and re-exports."""
        with self.driver.session() as session:
            query = """
            MATCH (m:MODULE)
            OPTIONAL MATCH (m)-[:REEXPORTS]->(s)
            OPTIONAL MATCH (m)-[:CONTAINS]->(sym)
            WHERE sym:CLASS OR sym:FUNCTION OR sym:METHOD
            WITH m.file_path AS file_path,
                 COUNT(DISTINCT s) AS num_reexports,
                 COUNT(DISTINCT sym) AS num_symbols
            RETURN file_path, num_reexports, num_symbols
            """
            result = session.run(query)

            scores = {}
            max_reexports = 1
            max_symbols = 1

            # First pass for maximums
            files = []
            for record in result:
                files.append((
                    record["file_path"],
                    record["num_reexports"],
                    record["num_symbols"]
                ))
                max_reexports = max(max_reexports, record["num_reexports"])
                max_symbols = max(max_symbols, record["num_symbols"])

            # Second pass for scoring
            for file_path, num_reexports, num_symbols in files:
                reexport_score = num_reexports / max_reexports
                symbol_score = num_symbols / max_symbols

                # Files that both define and re-export symbols are likely important
                scores[file_path] = (0.5 * reexport_score + 0.5 * symbol_score)

            return scores

    def filter_topological_layers(self, layers: List[List[Tuple[str, int]]]) -> List[List[Tuple[str, int]]]:
        """
        Filter out less relevant files from the topological layers.

        Args:
            layers: List of layers, where each layer is a list of (file_path, node_id) tuples

        Returns:
            Filtered list of layers with less relevant files removed
        """
        scores = self.compute_file_scores()

        filtered_layers = []
        for layer in layers:
            filtered_layer = [
                (file_path, node_id)
                for file_path, node_id in layer
                if scores.get(file_path, 0) >= self.min_score_threshold
            ]
            if filtered_layer:  # Only keep non-empty layers
                filtered_layers.append(filtered_layer)

        return filtered_layers


def get_filtered_topological_order(driver, min_score_threshold=0.4):
    """
    Get filtered topological order of files, removing less relevant ones.

    Args:
        driver: Neo4j driver instance
        min_score_threshold: Minimum relevance score (0-1) to keep a file

    Returns:
        Generator of filtered layers
    """
    scorer = FileRelevanceScorer(driver, min_score_threshold)

    # Get all layers first (we need to see everything to compute proper scores)
    all_layers = list(layered_topological_order(driver))

    # Filter layers based on relevance scores
    filtered_layers = scorer.filter_topological_layers(all_layers)

    # Yield filtered layers
    for layer in filtered_layers:
        yield layer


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
