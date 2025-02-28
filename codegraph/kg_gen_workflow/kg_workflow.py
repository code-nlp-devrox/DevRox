from dotenv import load_dotenv
import sys
import ast
import os
from pathlib import Path
from typing import Dict, Set, Optional, List
from neo4j import GraphDatabase
import uuid
from dataclasses import dataclass
from collections import defaultdict
import json


@dataclass
class ImportInfo:
    module_path: str
    symbols: List[str]
    is_relative: bool
    level: int = 0


@dataclass
class Symbol:
    name: str
    kind: str  # CLASS, FUNCTION, METHOD
    file_path: str
    node_id: str
    scope: Optional[str] = None  # For methods, this would be the class name


class ParentNodeVisitor(ast.NodeVisitor):
    """AST visitor that adds parent references to all nodes."""

    def visit(self, node):
        for child in ast.iter_child_nodes(node):
            child.parent = node
        return super().visit(node)


class CodebaseIndexer:
    def __init__(self, uri: str = "bolt://localhost:7687",
                 user: str = "neo4j",
                 password: str = "password",
                 project_root: Optional[str] = None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.project_root = Path(project_root if project_root else os.getcwd())

        # Phase 1 tracking
        self.symbol_table: Dict[str, Symbol] = {}  # Fully qualified name -> Symbol
        self.import_table: Dict[str, List[ImportInfo]] = defaultdict(list)  # file_path -> [ImportInfo]
        self.reexport_table: Dict[str, Set[str]] = defaultdict(set)  # module -> reexported symbols


    def get_module_name(self, file_path: str) -> str:
        """Convert file path to module name."""
        rel_path = Path(file_path).relative_to(self.project_root)
        return str(rel_path.with_suffix('')).replace(os.sep, '.')

    def resolve_relative_import(self, import_info: ImportInfo, current_module: str) -> str:
        """Resolve relative import to absolute import path."""
        if not import_info.is_relative:
            return import_info.module_path

        parts = current_module.split('.')
        if import_info.level > len(parts):
            raise ValueError(f"Invalid relative import in {current_module}")

        if import_info.level > 1:
            base = '.'.join(parts[:-import_info.level + 1])
        else:
            base = '.'.join(parts)

        return f"{base}.{import_info.module_path}" if import_info.module_path else base

    def get_function_signature(self, node: ast.FunctionDef) -> str:
        """Extract function signature."""
        args = node.args
        params = []

        # Add positional args
        params.extend(arg.arg for arg in args.args)

        # Add *args if present
        if args.vararg:
            params.append(f"*{args.vararg.arg}")

        # Add keyword args
        if args.kwonlyargs:
            if not args.vararg:
                params.append("*")
            params.extend(arg.arg for arg in args.kwonlyargs)

        # Add **kwargs if present
        if args.kwarg:
            params.append(f"**{args.kwarg.arg}")

        return f"({', '.join(params)})"

    def _create_node(self, label: str, properties: Dict, parent_match: Optional[str] = None,
                     relationship: Optional[str] = None) -> str:
        """Generic node creation with optional relationship to parent."""
        node_id = str(uuid.uuid4())
        properties['id'] = node_id

        if parent_match and relationship:
            query = f"""
            {parent_match}
            CREATE (n:{label} $props)
            CREATE {relationship}
            RETURN n.id
            """
        else:
            query = f"""
            CREATE (n:{label} $props)
            RETURN n.id
            """

        with self.driver.session() as session:
            session.run(query, {'props': properties})

        return node_id

    def phase1_shallow_index(self, file_path: str) -> None:
        """Phase 1: Create nodes and basic relationships."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source = f.read()

            tree = ast.parse(source)
            transformer = ParentNodeVisitor()
            transformer.visit(tree)

            # Create module node
            module_name = self.get_module_name(file_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': file_path,
                'code': source
            })

            # Track in symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=file_path,
                node_id=module_id
            )

            # First pass: collect class definitions
            class_defs = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    class_defs[id(node)] = node

            # Process nodes
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    # Track imports and potential reexports
                    import_info = ImportInfo(
                        module_path=node.module if node.module else "",
                        symbols=[n.name for n in node.names],
                        is_relative=node.level > 0,
                        level=node.level
                    )
                    self.import_table[file_path].append(import_info)

                    if node.module:
                        for alias in node.names:
                            symbol_name = alias.asname if alias.asname else alias.name
                            self.reexport_table[module_name].add(symbol_name)

                elif isinstance(node, ast.ClassDef):
                    class_id = self._create_node(
                        'CLASS',
                        {
                            'name': node.name,
                            'file_path': file_path,
                            'code': ast.get_source_segment(source, node)
                        },
                        f"MATCH (m:MODULE {{id: '{module_id}'}})",
                        "(m)-[:CONTAINS]->(n)"
                    )

                    # Add to symbol table
                    self.symbol_table[f"{module_name}.{node.name}"] = Symbol(
                        name=node.name,
                        kind="CLASS",
                        file_path=file_path,
                        node_id=class_id
                    )

                    # Process methods
                    for child in node.body:
                        if isinstance(child, ast.FunctionDef):
                            self._create_node(
                                'METHOD',
                                {
                                    'name': child.name,
                                    'file_path': file_path,
                                    'code': ast.get_source_segment(source, child),
                                    'signature': self.get_function_signature(child),
                                    'class_id': class_id
                                },
                                f"MATCH (c:CLASS {{id: '{class_id}'}})",
                                "(c)-[:HAS_METHOD]->(n)"
                            )

                elif isinstance(node, ast.FunctionDef):
                    # Check if this is a standalone function
                    parent = node
                    while hasattr(parent, 'parent'):
                        parent = parent.parent
                        if id(parent) in class_defs:
                            break
                    else:
                        # Standalone function
                        function_id = self._create_node(
                            'FUNCTION',
                            {
                                'name': node.name,
                                'file_path': file_path,
                                'code': ast.get_source_segment(source, node),
                                'signature': self.get_function_signature(node)
                            },
                            f"MATCH (m:MODULE {{id: '{module_id}'}})",
                            "(m)-[:CONTAINS]->(n)"
                        )

                        # Add to symbol table
                        self.symbol_table[f"{module_name}.{node.name}"] = Symbol(
                            name=node.name,
                            kind="FUNCTION",
                            file_path=file_path,
                            node_id=function_id
                        )

        except Exception as e:
            print(f"Error processing file {file_path}: {str(e)}")

    def phase2_complete_edges(self):
        """Phase 2: Create REEXPORTS edges and DEPENDS_ON edges (only direct containments)."""
        print("Starting Phase 2: Creating REEXPORTS and DEPENDS_ON edges...")

        with self.driver.session() as session:
            for module, reexports in self.reexport_table.items():
                module_symbol = self.symbol_table.get(module)
                if not module_symbol:
                    continue

                for reexport in reexports:
                    # 1) Create or merge the (m:MODULE)-[:REEXPORTS]->(s) relationship
                    reexport_query = """
                    MATCH (m:MODULE { id: $module_id })
                    MATCH (s)
                    WHERE s.name = $symbol_name 
                          AND (s:CLASS OR s:FUNCTION OR s:METHOD)
                    MERGE (m)-[:REEXPORTS]->(s)
                    """
                    session.run(reexport_query, {
                        'module_id': module_symbol.node_id,
                        'symbol_name': reexport
                    })

                    # 2) Create (m)-[:DEPENDS_ON]->(ownerModule)
                    #    Only if the symbol is a CLASS or FUNCTION **directly** contained by a module.
                    depends_on_query = """
                    MATCH (m:MODULE { id: $module_id })
                    MATCH (s)
                    WHERE s.name = $symbol_name 
                      AND (s:CLASS OR s:FUNCTION)
                    MATCH (ownerModule:MODULE)-[:CONTAINS]->(s)
                    WHERE ownerModule.id <> m.id
                    MERGE (m)-[:DEPENDS_ON]->(ownerModule)
                    """
                    session.run(depends_on_query, {
                        'module_id': module_symbol.node_id,
                        'symbol_name': reexport
                    })

    def extract_ipynb_code(self, file_path: str) -> str:
        """Extracts and concatenates code cells from a .ipynb file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            notebook = json.load(f)
        code_cells = []
        for cell in notebook.get('cells', []):
            if cell.get('cell_type') == 'code':
                code_cells.append("".join(cell.get('source', [])))
        return "\n".join(code_cells)

    def phase1_shallow_index_non_py(self, file_path: str) -> None:
        """Handle non-Python files by reading content and adding them as a MODULE node.

        For .ipynb files, extract the Python code cells.
        """
        try:
            ext = Path(file_path).suffix.lower()
            content = ""
            documentation = ""
            if ext == '.ipynb':
                # For notebooks, extract the Python code from code cells.
                content = self.extract_ipynb_code(file_path)
                # Optionally, you can store the full notebook JSON as documentation.
                with open(file_path, 'r', encoding='utf-8') as f:
                    documentation = f.read()
            else:
                # For other file types, simply read the full content.
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

            module_name = self.get_module_name(file_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': file_path,
                'code': content,
                'documentation': documentation  # Additional property as per your schema
            })

            # Add to symbol table for possible cross-referencing later
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=file_path,
                node_id=module_id
            )

        except Exception as e:
            print(f"Error processing non-Python file {file_path}: {str(e)}")

    def create_knowledge_graph(self, directory_path: str):
        """Create the complete knowledge graph from all files in the codebase."""
        print("Starting Phase 1: Shallow Indexing...")
        for root, _, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                ext = Path(file).suffix.lower()
                if ext == '.py':
                    self.phase1_shallow_index(file_path)
                else:
                    self.phase1_shallow_index_non_py(file_path)

        print("Starting Phase 2: Creating REEXPORTS edges...")
        self.phase2_complete_edges()
        print("Knowledge graph creation completed!")

    def close(self):
        """Close the Neo4j driver."""
        self.driver.close()


def main():
    load_dotenv()

    # Get configuration
    default_repo_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    codebase_path = sys.argv[1] if len(sys.argv) > 1 else default_repo_path

    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_pass = os.getenv("NEO4J_PASSWORD")

    # Clear existing graph
    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    driver.close()

    # Create new graph
    indexer = CodebaseIndexer(
        uri=neo4j_uri,
        user=neo4j_user,
        password=neo4j_pass,
        project_root=codebase_path
    )

    try:
        indexer.create_knowledge_graph(codebase_path)
    finally:
        indexer.close()


if __name__ == "__main__":
    main()