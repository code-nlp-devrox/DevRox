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
        Returns a dictionary mapping file paths to their overall relevance scores (0-1).
        """
        # Use a single session for multiple scoring queries
        with self.driver.session() as session:
            dependency_scores = self._compute_dependency_scores(session)
            line_scores = self._compute_line_scores(session)
            usage_scores = self._compute_usage_scores(session)
            pagerank_scores = self._compute_pagerank_scores(session)

        # Combine into a final “importance” score with new weighting
        combined_scores = {}
        # Union of all file paths from all metrics
        all_files = set(dependency_scores) | set(line_scores) | set(usage_scores) | set(pagerank_scores)

        for file_path in all_files:
            dep_val = dependency_scores.get(file_path, 0)
            line_val = line_scores.get(file_path, 0)
            usage_val = usage_scores.get(file_path, 0)
            pr_val = pagerank_scores.get(file_path, 0)

            # Example weighting:
            #   30% dependency, 40% usage, 20% PageRank, 10% lines
            combined = (0.3 * dep_val) + \
                       (0.4 * usage_val) + \
                       (0.2 * pr_val) + \
                       (0.1 * line_val)
            combined_scores[file_path] = combined

        # Normalize combined scores to [0..1] for convenience
        # (Optional but often nice for consistent scale)
        max_score = max(combined_scores.values()) if combined_scores else 1
        for file_path in combined_scores:
            combined_scores[file_path] = combined_scores[file_path] / max_score

        return combined_scores

    def _compute_dependency_scores(self, session) -> Dict[str, float]:
        """
        Calculate normalized dependency scores based on:
          - Number of dependents (direct modules that depend on this file)
          - Number of dependencies (inverted, because fewer direct imports can mean a core module)
        """
        query = """
        MATCH (m:MODULE)
        OPTIONAL MATCH (m)-[:DEPENDS_ON]->(dep:MODULE)
        WITH m, collect(DISTINCT dep) AS deps
        OPTIONAL MATCH (other:MODULE)-[:DEPENDS_ON]->(m)
        WITH m, deps, collect(DISTINCT other) AS dependents
        RETURN m.file_path AS file_path,
               size(deps) AS num_dependencies,
               size(dependents) AS num_dependents
        """
        records = session.run(query)

        raw_scores = {}
        max_deps = 0
        max_dependents = 0

        for r in records:
            file_path = r["file_path"]
            num_dependencies = r["num_dependencies"]
            num_dependents = r["num_dependents"]
            raw_scores[file_path] = (num_dependents, num_dependencies)
            max_deps = max(max_deps, num_dependencies)
            max_dependents = max(max_dependents, num_dependents)

        # Avoid division by zero
        max_deps = max(max_deps, 1)
        max_dependents = max(max_dependents, 1)

        normalized_scores = {}
        for file_path, (dep_count, depencies_count) in raw_scores.items():
            norm_dependents = dep_count / max_dependents
            # Invert the dependency count so fewer direct imports => higher score
            norm_inv_dependencies = (max_deps - depencies_count) / max_deps
            # Weight them (70% dependents, 30% inverse-dependencies)
            final_val = 0.7 * norm_dependents + 0.3 * norm_inv_dependencies
            normalized_scores[file_path] = final_val

        return normalized_scores

    def _compute_line_scores(self, session) -> Dict[str, float]:
        """
        Calculate normalized scores based on total lines of code.
        """
        query = """
        MATCH (m:MODULE)
        RETURN m.file_path AS file_path, m.code AS code
        """
        records = session.run(query)

        raw_scores = {}
        max_lines = 0

        for r in records:
            file_path = r["file_path"]
            code_str = r["code"] or ""
            num_lines = len(code_str.splitlines())
            raw_scores[file_path] = num_lines
            max_lines = max(max_lines, num_lines)

        max_lines = max(max_lines, 1)
        normalized = {fp: (val / max_lines) for fp, val in raw_scores.items()}
        return normalized

    def _compute_usage_scores(self, session) -> Dict[str, float]:
        """
        Calculate usage scores based on:
          - Number of re-exports
          - Number of symbols
          - Number of modules that actually reference these symbols (USES_SYMBOL).
        """
        query = """
        MATCH (m:MODULE)
        OPTIONAL MATCH (m)-[:REEXPORTS]->(s)
        WITH m, collect(DISTINCT s) AS reexported
        OPTIONAL MATCH (m)-[:CONTAINS]->(sym)
        WITH m, reexported, collect(DISTINCT sym) AS symbols
        OPTIONAL MATCH (sym)<-[:USES_SYMBOL]-(other:MODULE)
        WITH m, reexported, symbols, collect(DISTINCT other) AS referencingModules
        RETURN m.file_path AS file_path,
               size(reexported) AS num_reexports,
               size(symbols) AS num_symbols,
               size(referencingModules) AS reference_count
        """
        records = session.run(query)

        raw_scores = {}
        max_reexports = 0
        max_symbols = 0
        max_ref_count = 0

        for r in records:
            file_path = r["file_path"]
            num_reexports = r["num_reexports"]
            num_symbols = r["num_symbols"]
            ref_count = r["reference_count"]
            raw_scores[file_path] = (num_reexports, num_symbols, ref_count)

            max_reexports = max(max_reexports, num_reexports)
            max_symbols = max(max_symbols, num_symbols)
            max_ref_count = max(max_ref_count, ref_count)

        # Avoid zero denominators
        max_reexports = max(max_reexports, 1)
        max_symbols = max(max_symbols, 1)
        max_ref_count = max(max_ref_count, 1)

        normalized_scores = {}
        for file_path, (rxp, syms, refs) in raw_scores.items():
            norm_rxp = rxp / max_reexports
            norm_syms = syms / max_symbols
            norm_refs = refs / max_ref_count

            # Example weighting:
            #   20% re-exports, 30% symbol count, 50% references
            usage_val = 0.2 * norm_rxp + 0.3 * norm_syms + 0.5 * norm_refs
            normalized_scores[file_path] = usage_val

        return normalized_scores

    def _compute_pagerank_scores(self, session) -> Dict[str, float]:
        """
        Use Neo4j GDS PageRank to measure centrality in the dependency graph.
        Then normalize scores to [0..1].
        """
        # 1. Create or update an in-memory graph for GDS
        #    If the graph name already exists, you might want to drop it first.
        session.run("CALL gds.graph.drop('moduleGraph', false)")

        session.run("""
        CALL gds.graph.project(
            'moduleGraph',
            'MODULE',
            {
                DEPENDS_ON: {
                    type: 'DEPENDS_ON',
                    orientation: 'NATURAL'
                }
            }
        )
        """)

        # 2. Run PageRank on the projected graph
        result = session.run("""
        CALL gds.pageRank.stream('moduleGraph')
        YIELD nodeId, score
        RETURN gds.util.asNode(nodeId).file_path AS file_path, score
        """)

        # 3. Collect results
        pr_scores = {}
        max_score = 0
        for record in result:
            fp = record["file_path"]
            sc = record["score"]
            pr_scores[fp] = sc
            max_score = max(max_score, sc)

        # Avoid dividing by zero
        max_score = max(max_score, 1)

        # 4. Normalize and drop the graph
        normalized = {}
        for file_path, val in pr_scores.items():
            normalized[file_path] = val / max_score

        session.run("CALL gds.graph.drop('moduleGraph')")

        return normalized

    def filter_topological_layers(self, layers: List[List[Tuple[str, int]]]) -> List[List[Tuple[str, int]]]:
        """
        Filter out less relevant files from the topological layers using dynamic thresholding
        and also skip empty files.
        """
        scores = self.compute_file_scores()
        # Dynamic threshold as average
        threshold = sum(scores.values()) / len(scores) if scores else 0

        # We can quickly re-run line scores if you want to exclude empty files
        # Or reuse them from compute_file_scores if you store them, as shown previously
        with self.driver.session() as session:
            line_scores = self._compute_line_scores(session)

        filtered_layers = []
        for layer in layers:
            filtered_layer = [
                (file_path, node_id)
                for file_path, node_id in layer
                # Only keep above threshold AND non-empty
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
    dependencies have already been resolved.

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

