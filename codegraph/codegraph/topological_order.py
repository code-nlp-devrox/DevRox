from collections import defaultdict, deque
from typing import Dict, List, Tuple
from dotenv import load_dotenv

class FileRelevanceScorer:
    def __init__(self, driver):
        """
        Initialize the file relevance scorer.

        Args:
            driver: Neo4j driver instance
        """
        self.driver = driver

    def compute_file_scores(self) -> Dict[str, float]:
        """
        Compute relevance scores for all files in the codebase.
        Returns a dictionary mapping file paths to their relevance scores (0-1).
        """
        dependency_scores = self._compute_dependency_scores()
        line_scores = self._compute_line_scores()
        usage_scores = self._compute_usage_scores()

        combined_scores = {}
        # Combine over the union of file paths across all metrics
        all_files = set(list(dependency_scores.keys()) +
                        list(line_scores.keys()) +
                        list(usage_scores.keys()))
        for file_path in all_files:
            combined_scores[file_path] = (
                0.4 * dependency_scores.get(file_path, 0) +
                0.3 * line_scores.get(file_path, 0) +
                0.3 * usage_scores.get(file_path, 0)
            )
        return combined_scores

    def _compute_dependency_scores(self) -> Dict[str, float]:
        """Calculate normalized dependency scores based on module dependency structure."""
        with self.driver.session() as session:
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

            # First pass: collect raw values and find maximums.
            raw_scores = {}
            max_dependents = 0
            max_dependencies = 0
            for record in result:
                file_path = record["file_path"]
                num_deps = record["num_dependencies"]
                num_dependents = record["num_dependents"]
                raw_scores[file_path] = (num_dependents, num_deps)
                max_dependents = max(max_dependents, num_dependents)
                max_dependencies = max(max_dependencies, num_deps)

            # Prevent division by zero.
            if max_dependents == 0:
                max_dependents = 1
            if max_dependencies == 0:
                max_dependencies = 1

            # Second pass: normalize and combine the two metrics.
            normalized_scores = {}
            for file_path, (num_dependents, num_deps) in raw_scores.items():
                norm_dependents = num_dependents / max_dependents
                # Invert the dependency count so that fewer dependencies (core files) yield a higher score.
                norm_inv_dependencies = (max_dependencies - num_deps) / max_dependencies
                # Weight the two aspects: 70% for dependents, 30% for inverse dependencies.
                normalized_scores[file_path] = 0.7 * norm_dependents + 0.3 * norm_inv_dependencies

            return normalized_scores

    def _compute_line_scores(self) -> Dict[str, float]:
        """Calculate normalized scores based solely on the number of lines of code."""
        with self.driver.session() as session:
            query = """
            MATCH (m:MODULE)
            RETURN m.file_path AS file_path, m.code AS code
            """
            result = session.run(query)

            raw_scores = {}
            max_lines = 0
            for record in result:
                file_path = record["file_path"]
                code = record["code"] or ""
                num_lines = len(code.splitlines())
                raw_scores[file_path] = num_lines
                max_lines = max(max_lines, num_lines)

            if max_lines == 0:
                max_lines = 1

            normalized_scores = {}
            for file_path, num_lines in raw_scores.items():
                normalized_scores[file_path] = num_lines / max_lines
            return normalized_scores

    def _compute_usage_scores(self) -> Dict[str, float]:
        """Calculate normalized scores based on symbol usage and re-exports."""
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

            raw_scores = {}
            max_reexports = 0
            max_symbols = 0
            for record in result:
                file_path = record["file_path"]
                num_reexports = record["num_reexports"]
                num_symbols = record["num_symbols"]
                raw_scores[file_path] = (num_reexports, num_symbols)
                max_reexports = max(max_reexports, num_reexports)
                max_symbols = max(max_symbols, num_symbols)

            if max_reexports == 0:
                max_reexports = 1
            if max_symbols == 0:
                max_symbols = 1

            normalized_scores = {}
            for file_path, (num_reexports, num_symbols) in raw_scores.items():
                norm_reexports = num_reexports / max_reexports
                norm_symbols = num_symbols / max_symbols
                normalized_scores[file_path] = 0.5 * norm_reexports + 0.5 * norm_symbols

            return normalized_scores

    def filter_topological_layers(self, layers: List[List[Tuple[str, int]]]) -> List[List[Tuple[str, int]]]:
        """
        Filter out less relevant files from the topological layers.

        Args:
            layers: List of layers, where each layer is a list of (file_path, node_id) tuples

        Returns:
            Filtered list of layers with less relevant and empty files removed.
            The threshold is set dynamically to the average score of all files.
        """
        scores = self.compute_file_scores()
        # Retrieve line scores to check for non-empty files.
        line_scores = self._compute_line_scores()
        # Dynamically compute the threshold as the average score of all files
        threshold = sum(scores.values()) / len(scores) if scores else 0

        filtered_layers = []
        for layer in layers:
            filtered_layer = [
                (file_path, node_id)
                for file_path, node_id in layer
                # Include only files meeting the score threshold and that are non-empty.
                if scores.get(file_path, 0) >= threshold and line_scores.get(file_path, 0) > 0
            ]
            if filtered_layer:
                filtered_layers.append(filtered_layer)
        return filtered_layers


def get_filtered_topological_order(driver):
    """
    Get filtered topological order of files, removing less relevant and empty files.

    Args:
        driver: Neo4j driver instance

    Returns:
        Generator of filtered layers
    """
    scorer = FileRelevanceScorer(driver)
    all_layers = list(layered_topological_order(driver))
    filtered_layers = scorer.filter_topological_layers(all_layers)
    for layer in filtered_layers:
        yield layer


def layered_topological_order(driver):
    """
    Generates layers of modules that can be processed in parallel.
    Each layer is a list of (file_path, node_id) for modules whose
    dependencies have already been documented.

    Yields successive layers until all modules are processed.
    """
    load_dotenv()
    with driver.session() as session:
        query_modules = """
        MATCH (m:MODULE)
        RETURN id(m) AS node_id, m.file_path AS file_path
        """
        modules = session.run(query_modules).values()
        query_edges = """
        MATCH (m1:MODULE)-[:DEPENDS_ON]->(m2:MODULE)
        RETURN id(m1) AS from_id, id(m2) AS to_id
        """
        edges = session.run(query_edges).values()

    neighbors = defaultdict(list)
    in_degree = defaultdict(int)
    for node_id, file_path in modules:
        in_degree[node_id] = 0
    for from_id, to_id in edges:
        neighbors[to_id].append(from_id)
        in_degree[from_id] += 1

    nodeid_to_path = {n: fp for (n, fp) in modules}
    ready_queue = deque([n for n, deg in in_degree.items() if deg == 0])
    while ready_queue:
        layer_size = len(ready_queue)
        layer = []
        for _ in range(layer_size):
            node_id = ready_queue.popleft()
            file_path = nodeid_to_path[node_id]
            layer.append((file_path, node_id))
        yield layer
        for file_path, node_id in layer:
            for dep in neighbors[node_id]:
                in_degree[dep] -= 1
                if in_degree[dep] == 0:
                    ready_queue.append(dep)
