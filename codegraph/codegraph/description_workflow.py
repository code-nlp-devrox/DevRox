import logging
from collections import defaultdict, deque
import os

logger = logging.getLogger("description_workflow")

class TopologicalDescriptionWorkflow:
    def __init__(self, conn, description_agent, repo_description=""):
        self.conn = conn
        self.description_agent = description_agent
        self.repo_description = repo_description
        # Store short_descriptions in memory after describing nodes
        # Keyed by node_key: short_desc
        self.descriptions_map = {}

    def retrieve_code_snippet(self, code_ref):
        if not code_ref:
            return "No code snippet available."
        try:
            filepath, line_range = code_ref.split(":")
            start_line_str, end_line_str = line_range.split("-")
            start_line = int(start_line_str)
            end_line = int(end_line_str)

            if not os.path.isfile(filepath):
                logger.error(f"File not found: {filepath}")
                return "No snippet: file not found."

            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()

            if start_line < 1 or end_line > len(lines):
                logger.error(f"Invalid snippet range {start_line}-{end_line} in {filepath}")
                return "No snippet: invalid range."

            snippet = lines[start_line-1:end_line]
            return "".join(snippet).strip()
        except Exception as e:
            logger.error(f"Error retrieving snippet: {e}")
            return "No snippet: error occurred."

    def load_all_nodes(self):
        # Include docstring if it may exist, if it doesn't exist on all nodes, it's fine
        # They will just return null.
        query = """
        MATCH (n)
        RETURN labels(n) AS labels,
               n.name AS name,
               n.file_path AS file_path,
               n.class AS class_name,
               n.code_ref AS code_ref,
               n.docstring AS docstring
        """
        return self.conn.execute(query)

    def determine_node_type(self, labels):
        if "FUNCTION" in labels:
            return "FUNCTION"
        if "METHOD" in labels:
            return "METHOD"
        if "CLASS" in labels:
            return "CLASS"
        if "MODULE" in labels:
            return "MODULE"
        return None

    def node_key(self, node):
        ntype = self.determine_node_type(node["labels"])
        name = node.get("name")
        file_path = node.get("file_path", None)
        class_name = node.get("class_name", None)

        if ntype == "MODULE":
            return (ntype, name)
        elif ntype == "CLASS":
            return (ntype, name, file_path)
        elif ntype == "METHOD":
            return (ntype, name, class_name, file_path)
        elif ntype == "FUNCTION":
            return (ntype, name, file_path)
        else:
            return None

    def build_dependency_graph(self, all_nodes):
        node_map = {}
        for n in all_nodes:
            k = self.node_key(n)
            if k:
                node_map[k] = n

        graph = defaultdict(set)
        reverse_graph = defaultdict(set)

        dep_query = """
        MATCH (n)
        OPTIONAL MATCH (n)-[:CALLS]->(c)
        WITH n, collect(c) AS called
        UNWIND called AS cc
        WITH n, collect({
            labels: labels(cc),
            name: cc.name,
            file_path: cc.file_path,
            class_name: cc.class,
            code_ref: cc.code_ref,
            docstring: cc.docstring
        }) AS calledNodes
        RETURN {
          labels: labels(n),
          name: n.name,
          file_path: n.file_path,
          class_name: n.class,
          code_ref: n.code_ref,
          docstring: n.docstring
        } AS n, calledNodes AS called
        """

        deps = self.conn.execute(dep_query)

        index_map = {}
        for k,v in node_map.items():
            ntype = self.determine_node_type(v["labels"])
            name = v.get("name")
            file_path = v.get("file_path", None)
            class_name = v.get("class_name", None)
            index_map[(name, file_path, class_name, ntype)] = k

        for r in deps:
            n_props = r["n"]
            node_type = self.determine_node_type(n_props["labels"])
            name = n_props.get("name")
            file_path = n_props.get("file_path", None)
            class_name = n_props.get("class_name", None)

            source_key = index_map.get((name, file_path, class_name, node_type))
            if not source_key:
                continue

            for c in r["called"]:
                c_type = self.determine_node_type(c["labels"])
                cname = c.get("name")
                cfile_path = c.get("file_path", None)
                cclass_name = c.get("class_name", None)
                c_key = index_map.get((cname, cfile_path, cclass_name, c_type))
                if c_key:
                    graph[source_key].add(c_key)
                    reverse_graph[c_key].add(source_key)

        return node_map, graph, reverse_graph

    def build_prompt_for_node(self, node_data, node_type, node_k, graph):
        # node_k is the node's key; we can use this to find dependencies
        prompt = f"Repository Overview: {self.repo_description}\n\n"
        prompt += f"Entity Type: {node_type}\n"
        prompt += f"Name: {node_data.get('name','')}\n"
        if node_data.get('file_path'):
            prompt += f"File Path: {node_data['file_path']}\n"
        if node_data.get('class_name'):
            prompt += f"Class Name: {node_data['class_name']}\n"
        if node_data.get('docstring'):
            prompt += f"Docstring: {node_data['docstring']}\n"
        if node_data.get('code_ref'):
            snippet = self.retrieve_code_snippet(node_data['code_ref'])
            prompt += f"Code snippet:\n{snippet}\n"

        # Include short_description of dependencies
        deps = graph[node_k]
        if deps:
            prompt += "\nDependencies (short summaries):\n"
            for d in deps:
                dep_short = self.descriptions_map.get(d, "No short description yet.")
                # Include dependency name:
                # We have node_map in describe_all_nodes; let's store node_map globally or pass it:
                # We'll store node_map in self.node_map after building graph.
                dep_node = self.node_map[d]
                dep_name = dep_node.get("name","unknown")
                prompt += f"- {dep_name}: {dep_short}\n"

        prompt += (
            "\nReturn JSON: {\"short_description\":\"...\",\"long_description\":\"...\"}\n"
            "short_description: a brief summary.\n"
            "long_description: a detailed markdown doc.\n"
        )
        return prompt

    def update_node_description(self, node_type, node_data, short_desc, long_desc, node_k):
        params = {"short_description": short_desc, "description": long_desc}
        if node_type == "MODULE":
            query = """
            MATCH (n:MODULE {name:$name})
            SET n.short_description = $short_description, n.description = $description
            """
            params["name"] = node_data["name"]
        elif node_type == "CLASS":
            query = """
            MATCH (n:CLASS {name:$name, file_path:$file_path})
            SET n.short_description = $short_description, n.description = $description
            """
            params["name"] = node_data["name"]
            params["file_path"] = node_data.get("file_path")
        elif node_type == "METHOD":
            query = """
            MATCH (n:METHOD {name:$name, class:$class_name, file_path:$file_path})
            SET n.short_description = $short_description, n.description = $description
            """
            params["name"] = node_data["name"]
            params["class_name"] = node_data.get("class_name")
            params["file_path"] = node_data.get("file_path")
        elif node_type == "FUNCTION":
            query = """
            MATCH (n:FUNCTION {name:$name, file_path:$file_path})
            SET n.short_description = $short_description, n.description = $description
            """
            params["name"] = node_data["name"]
            params["file_path"] = node_data.get("file_path")
        else:
            logger.warning(f"No logic for {node_type}")
            return
        self.conn.execute(query, params)
        # Also store short_desc in self.descriptions_map
        self.descriptions_map[node_k] = short_desc

    def find_topological_order_with_cycle_breaking(self, node_map, graph, reverse_graph):
        in_degree = {k:0 for k in node_map}
        for k,deps in graph.items():
            for d in deps:
                in_degree[d] = in_degree.get(d,0)+1

        queue = deque([n for n in node_map if in_degree[n] == 0])
        described = set()
        topo_order = []

        def describe_node(k):
            if k in described:
                return
            v = node_map[k]
            node_type = self.determine_node_type(v["labels"])
            prompt = self.build_prompt_for_node(v, node_type, k, graph)
            short_desc, long_desc = self.description_agent.generate_descriptions(prompt)
            self.update_node_description(node_type, v, short_desc, long_desc, k)
            described.add(k)

        while len(described)<len(node_map):
            if queue:
                nk = queue.popleft()
                describe_node(nk)
                topo_order.append(nk)
                for dep in reverse_graph[nk]:
                    in_degree[dep]-=1
                    if in_degree[dep]==0 and dep not in described:
                        queue.append(dep)
            else:
                # cycle
                remaining = [x for x in node_map if x not in described]
                if not remaining:
                    break
                cyc_node = remaining[0]
                describe_node(cyc_node)
                topo_order.append(cyc_node)
                for dep in reverse_graph[cyc_node]:
                    in_degree[dep]-=1
                    if in_degree[dep]==0 and dep not in described:
                        queue.append(dep)

        return topo_order

    def describe_all_nodes(self):
        all_nodes = self.load_all_nodes()
        self.node_map, graph, reverse_graph = self.build_dependency_graph(all_nodes)
        self.find_topological_order_with_cycle_breaking(self.node_map, graph, reverse_graph)
        logger.info("All nodes described in a bottom-up manner.")
