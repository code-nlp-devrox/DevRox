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
from typing import Dict, Set, Optional, List, Tuple
from collections import defaultdict
from dataclasses import dataclass

# Keep PyGithub import for GitHub version, but here we remove GitPython usage.
# from github import Github  <-- Not needed for Azure Repos

from neo4j import GraphDatabase

# Import Azure DevOps libraries
from azure.devops.connection import Connection
from msrest.authentication import BasicAuthentication

# Configure logging for AWS Lambda or your environment
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Lambda (or temporary file) directory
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
    kind: str  # CLASS, FUNCTION, METHOD, MODULE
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

        # Add keyword-only args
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

            # Process nodes in the module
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

                    # Process methods within the class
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
                    # Create (m:MODULE)-[:REEXPORTS]->(s) relationship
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

                    # Create (m)-[:DEPENDS_ON]->(ownerModule)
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
                # Extract Python code cells
                content = self.extract_ipynb_code(file_path)
                with open(file_path, 'r', encoding='utf-8') as f:
                    documentation = f.read()
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

            module_name = self.get_module_name(file_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': file_path,
                'code': content,
                'documentation': documentation
            })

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


class AzureRepoProcessor:
    """Processor for Azure Repos that mimics the GitHub workflow,
    using the Azure DevOps API to fetch repository contents without cloning."""

    def __init__(self, azure_repo: str, azure_pat: str, organization_url: str, project: str,
                 neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 branch: str = "main", clear_existing: bool = False):
        """
        Parameters:
            azure_repo: Name of the Azure repository.
            azure_pat: Personal Access Token for authentication.
            organization_url: URL for the Azure DevOps organization (e.g., "https://dev.azure.com/myorg").
            project: The project name within the organization.
            branch: Branch name to index.
        """
        self.azure_repo = azure_repo
        self.azure_pat = azure_pat
        self.organization_url = organization_url
        self.project = project
        self.branch = branch
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.clear_existing = clear_existing

        self.temp_dir = None
        self.indexer = None
        self.connection = None
        self.git_client = None
        self.repo = None

    def initialize_azure_client(self):
        """Initialize the Azure DevOps connection and Git client with retry logic."""
        retry_count = 0
        max_retries = 3
        while retry_count < max_retries:
            try:
                credentials = BasicAuthentication("", self.azure_pat)
                self.connection = Connection(base_url=self.organization_url, creds=credentials)
                self.git_client = self.connection.clients.get_git_client()
                # Get repository info
                self.repo = self.git_client.get_repository(self.azure_repo, project=self.project)
                logger.info(f"Connected to Azure repository: {self.azure_repo} in project {self.project}")
                return True
            except Exception as e:
                retry_count += 1
                if retry_count >= max_retries:
                    logger.error(f"Failed to connect to Azure Repos after {max_retries} attempts: {str(e)}")
                    raise
                wait_time = 2 ** retry_count
                logger.warning(f"Azure DevOps API error: {e}. Retrying in {wait_time} seconds...")
                time.sleep(wait_time)

    def fetch_repo_contents(self) -> Tuple[str, List[Dict]]:
        """Fetch repository contents directly from Azure Repos without cloning.

        Returns:
            A tuple with:
            - Local path to the temporary directory with repository files.
            - A list of file metadata dictionaries.
        """
        # Create a temporary directory to store repository contents
        self.temp_dir = tempfile.mkdtemp(dir=TEMP_DIR)
        logger.info(f"Created temporary directory for repository contents: {self.temp_dir}")

        file_count = 0
        total_size = 0
        processed_files = []

        try:
            if not self.repo:
                self.initialize_azure_client()

            # Define a version descriptor for the branch
            version_descriptor = {
                'version': self.branch,
                'versionType': 'branch'
            }
            # Get all items in the repository recursively
            items = self.git_client.get_items(repository_id=self.repo.id,
                                              project=self.project,
                                              scope_path="/",
                                              recursion_level="Full",
                                              version_descriptor=version_descriptor)

            for item in items:
                # Skip folders and typical non-code directories
                if item.is_folder:
                    continue
                if item.path.startswith(('.git', 'node_modules', '__pycache__', 'venv', 'env', '.venv')):
                    continue

                # Optionally, skip files larger than 1MB if item has a size attribute
                if hasattr(item, 'size') and item.size and item.size > 1024 * 1024:
                    logger.warning(f"Skipping large file: {item.path} ({item.size / 1024:.2f} KB)")
                    continue

                try:
                    # Create local directory structure
                    local_file_path = os.path.join(self.temp_dir, item.path.lstrip("/"))
                    os.makedirs(os.path.dirname(local_file_path), exist_ok=True)

                    # Fetch the file content from Azure Repos.
                    # Note: get_item_content returns a stream of bytes.
                    content_stream = self.git_client.get_item_content(
                        repository_id=self.repo.id,
                        path=item.path,
                        project=self.project,
                        version_descriptor=version_descriptor
                    )
                    file_data = b"".join(content_stream)  # Combine bytes from the stream

                    with open(local_file_path, 'wb') as f:
                        f.write(file_data)

                    file_count += 1
                    total_size += len(file_data)
                    processed_files.append({
                        'path': item.path,
                        'size': len(file_data),
                        'type': 'file'
                    })

                    if file_count % 100 == 0:
                        logger.info(f"Fetched {file_count} files ({total_size / (1024 * 1024):.2f} MB)")

                except Exception as e:
                    logger.warning(f"Error processing file {item.path}: {str(e)}")

            logger.info(f"Repository contents fetched: {file_count} files, {total_size / (1024 * 1024):.2f} MB")
            return self.temp_dir, processed_files

        except Exception as e:
            logger.error(f"Error fetching repository contents: {str(e)}")
            if self.temp_dir and os.path.exists(self.temp_dir):
                shutil.rmtree(self.temp_dir)
            raise

    def process(self):
        """Process the Azure repository and create a knowledge graph."""
        start_time = time.time()
        logger.info(f"Starting knowledge graph generation for Azure repo: {self.azure_repo}")

        try:
            # Fetch repository contents using Azure DevOps API
            local_path, file_stats = self.fetch_repo_contents()
            fetch_time = time.time()
            logger.info(f"Repository contents fetched in {fetch_time - start_time:.2f} seconds")

            # Initialize the codebase indexer with the local repository path
            self.indexer = CodebaseIndexer(
                uri=self.neo4j_uri,
                user=self.neo4j_user,
                password=self.neo4j_password,
                project_root=local_path
            )

            logger.info("Starting knowledge graph creation...")
            self.indexer.create_knowledge_graph(local_path)

            # Add repository metadata to the graph
            self._add_repo_metadata(file_stats)

            end_time = time.time()
            logger.info(f"Knowledge graph created in {end_time - start_time:.2f} seconds")
            logger.info(f"Total symbols indexed: {len(self.indexer.symbol_table)}")

            return {
                "success": True,
                "repository": self.azure_repo,
                "symbols_indexed": len(self.indexer.symbol_table),
                "execution_time_seconds": end_time - start_time,
                "files_processed": len(file_stats)
            }

        except Exception as e:
            logger.error(f"Error processing repository: {str(e)}", exc_info=True)
            return {
                "success": False,
                "repository": self.azure_repo,
                "error": str(e)
            }

        finally:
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

    def _add_repo_metadata(self, file_stats=None):
        """Add Azure repository metadata to the Neo4j graph."""
        try:
            if not self.repo:
                self.initialize_azure_client()

            # Retrieve repository metadata from Azure DevOps
            repo_info = self.repo.__dict__
            properties = {
                'name': self.azure_repo,
                'url': f"{self.organization_url}/{self.project}/_git/{self.azure_repo}",
                'branch': self.branch,
                'indexed_at': datetime.now().isoformat(),
                'description': repo_info.get('description', ''),
                'default_branch': self.repo.default_branch,
                'remote_url': self.repo.remote_url,
                'file_count': len(file_stats) if file_stats else 0
            }

            with self.indexer.driver.session() as session:
                query = """
                CREATE (repo:REPOSITORY $props)
                RETURN repo.id
                """
                session.run(query, {'props': properties})

                query = """
                MATCH (repo:REPOSITORY {name: $repo_name})
                MATCH (m:MODULE)
                MERGE (repo)-[:CONTAINS]->(m)
                """
                session.run(query, {'repo_name': self.azure_repo})

                logger.info("Added Azure repository metadata to the graph")
        except Exception as e:
            logger.error(f"Error adding repository metadata: {e}")
