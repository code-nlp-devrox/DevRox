import os
import ast
import json
import logging
import tempfile
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Set, Optional, List
from collections import defaultdict
from dataclasses import dataclass

from github import Github
from git import Repo
from neo4j import GraphDatabase

# Configure logging for AWS Lambda
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Lambda has a 512MB /tmp directory that we can use for temporary storage
TEMP_DIR = "/tmp"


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
            logger.error(f"Error processing file {file_path}: {str(e)}")

    def phase2_complete_edges(self):
        """Phase 2: Create REEXPORTS edges and DEPENDS_ON edges (only direct containments)."""
        logger.info("Starting Phase 2: Creating REEXPORTS and DEPENDS_ON edges...")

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
            logger.error(f"Error processing non-Python file {file_path}: {str(e)}")

    def create_knowledge_graph(self, directory_path: str):
        """Create the complete knowledge graph from all files in the codebase."""
        logger.info("Starting Phase 1: Shallow Indexing...")
        for root, _, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                ext = Path(file).suffix.lower()
                if ext == '.py':
                    self.phase1_shallow_index(file_path)
                else:
                    self.phase1_shallow_index_non_py(file_path)

        logger.info("Starting Phase 2: Creating REEXPORTS edges...")
        self.phase2_complete_edges()
        logger.info("Knowledge graph creation completed!")

    def close(self):
        """Close the Neo4j driver."""
        self.driver.close()


class GitHubRepoProcessor:
    """Lambda-optimized processor for GitHub repositories."""

    def __init__(self, github_repo: str, github_token: str,
                 neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 branch: str = "main"):
        self.github_repo = github_repo
        self.github_token = github_token
        self.branch = branch
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.temp_dir = None
        self.indexer = None

    def clone_repo(self):
        """Clone the GitHub repository to Lambda's /tmp directory."""
        # In Lambda, we always use /tmp
        self.temp_dir = tempfile.mkdtemp(dir=TEMP_DIR)
        logger.info(f"Cloning repository {self.github_repo} to {self.temp_dir}...")

        try:
            # Initialize GitHub client with retry logic
            retry_count = 0
            max_retries = 3

            while retry_count < max_retries:
                try:
                    g = Github(self.github_token)
                    repo = g.get_repo(self.github_repo)
                    break
                except Exception as e:
                    retry_count += 1
                    if retry_count >= max_retries:
                        raise
                    wait_time = 2 ** retry_count  # Exponential backoff
                    logger.warning(f"GitHub API error: {e}. Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)

            # Clone repository with depth=1 to minimize size (important for Lambda's limited storage)
            clone_url = f"https://{self.github_token}@github.com/{self.github_repo}.git"

            # Configure git to use shallow clone to save space and time
            git_options = ['--depth=1']
            if self.branch:
                git_options.extend(['--branch', self.branch, '--single-branch'])

            Repo.clone_from(clone_url, self.temp_dir, multi_options=git_options)

            # Check disk usage (important for Lambda's 512MB /tmp limit)
            total_size = 0
            for path, dirs, files in os.walk(self.temp_dir):
                for f in files:
                    fp = os.path.join(path, f)
                    total_size += os.path.getsize(fp)

            logger.info(f"Repository cloned. Total size: {total_size / (1024 * 1024):.2f} MB")

            if total_size > 400 * 1024 * 1024:  # 400 MB
                logger.warning("Repository is large! May approach Lambda's /tmp storage limit.")

            return self.temp_dir

        except Exception as e:
            logger.error(f"Error cloning repository: {str(e)}")
            # Clean up if we failed partway
            if self.temp_dir and os.path.exists(self.temp_dir):
                shutil.rmtree(self.temp_dir)
            raise

    def process(self):
        """Process the GitHub repository and create a knowledge graph."""
        start_time = time.time()
        logger.info(f"Starting knowledge graph generation for {self.github_repo}")

        try:
            # Clone the repository
            local_path = self.clone_repo()
            clone_time = time.time()
            logger.info(f"Repository cloned in {clone_time - start_time:.2f} seconds")

            # Initialize the codebase indexer with the local path
            self.indexer = CodebaseIndexer(
                uri=self.neo4j_uri,
                user=self.neo4j_user,
                password=self.neo4j_password,
                project_root=local_path
            )

            # Create the knowledge graph with timing
            logger.info("Starting knowledge graph creation...")
            self.indexer.create_knowledge_graph(local_path)

            # Add repository metadata to the graph
            self._add_repo_metadata()

            end_time = time.time()
            logger.info(f"Knowledge graph created successfully in {end_time - start_time:.2f} seconds")
            logger.info(f"Total symbols indexed: {len(self.indexer.symbol_table)}")

            return {
                "success": True,
                "repository": self.github_repo,
                "symbols_indexed": len(self.indexer.symbol_table),
                "execution_time_seconds": end_time - start_time
            }

        except Exception as e:
            logger.error(f"Error processing repository: {str(e)}", exc_info=True)
            return {
                "success": False,
                "repository": self.github_repo,
                "error": str(e)
            }

        finally:
            # Clean up
            if self.indexer:
                try:
                    self.indexer.close()
                except Exception as e:
                    logger.error(f"Error closing Neo4j connection: {e}")

            if self.temp_dir and os.path.exists(self.temp_dir):
                try:
                    logger.info(f"Cleaning up temporary directory {self.temp_dir}...")
                    shutil.rmtree(self.temp_dir)
                except Exception as e:
                    logger.error(f"Error cleaning up temp directory: {e}")

    def _add_repo_metadata(self):
        """Add repository metadata to the graph."""
        try:
            # Connect to Neo4j
            with self.indexer.driver.session() as session:
                # Add repository node
                properties = {
                    'name': self.github_repo,
                    'url': f"https://github.com/{self.github_repo}",
                    'branch': self.branch,
                    'indexed_at': datetime.now().isoformat()
                }

                # Create repository node
                query = """
                CREATE (repo:REPOSITORY $props)
                RETURN repo.id
                """
                session.run(query, {'props': properties})

                # Connect all modules to the repository
                query = """
                MATCH (repo:REPOSITORY {name: $repo_name})
                MATCH (m:MODULE)
                MERGE (repo)-[:CONTAINS]->(m)
                """
                session.run(query, {'repo_name': self.github_repo})

                logger.info("Added repository metadata to the graph")
        except Exception as e:
            logger.error(f"Error adding repository metadata: {e}")