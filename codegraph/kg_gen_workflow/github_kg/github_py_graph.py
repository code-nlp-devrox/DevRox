#!/usr/bin/env python3
"""
GitHub Python Knowledge Graph Generator

This script processes a GitHub repository, extracts Python code structure,
and builds a knowledge graph in Neo4j.

Usage:
    python github_knowledge_graph.py --github-repo owner/repo --github-token YOUR_TOKEN --neo4j-uri bolt://localhost:7687 --neo4j-user neo4j --neo4j-password password

Alternative: Use environment variables instead of command-line arguments:
    export GITHUB_REPO=owner/repo
    export GITHUB_TOKEN=YOUR_TOKEN
    export NEO4J_URI=bolt://localhost:7687
    export NEO4J_USER=neo4j
    export NEO4J_PASSWORD=password
    python github_knowledge_graph.py

Options:
    --branch            Specify the branch to process (default: main)
    --clear-existing    Clear existing repository data before processing
    --log-level         Set logging level (DEBUG, INFO, WARNING, ERROR)
"""

import os
import ast
import json
import logging
import tempfile
import uuid
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Set, Optional, List
from collections import defaultdict
from dataclasses import dataclass

from github import Github
from github.GithubException import GithubException
from github.ContentFile import ContentFile
from neo4j import GraphDatabase
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

# Configure logging for AWS Lambda
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Lambda has a 512MB /tmp directory that we can use for temporary storage if needed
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
        # Use central Neo4j helper for resilient connection handling
        self.driver = get_neo4j_driver(uri, user, password)
        if self.driver is None:
            raise RuntimeError("Unable to establish Neo4j connection – check credentials and network reachability.")
        self.project_root = project_root if project_root else ""

        # Phase 1 tracking
        self.symbol_table: Dict[str, Symbol] = {}  # Fully qualified name -> Symbol
        self.import_table: Dict[str, List[ImportInfo]] = defaultdict(list)  # file_path -> [ImportInfo]
        self.reexport_table: Dict[str, Set[str]] = defaultdict(set)  # module -> reexported symbols

    def get_module_name(self, file_path: str) -> str:
        """Convert GitHub file path to module name."""
        # Remove leading slash if present
        if file_path.startswith('/'):
            file_path = file_path[1:]

        # Convert path to module notation
        module_path = str(Path(file_path).with_suffix(''))
        return module_path.replace('/', '.')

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

    def process_python_file(self, content: str, github_path: str) -> None:
        """Process a Python file content directly from GitHub API."""
        try:
            # Parse the content
            tree = ast.parse(content)
            transformer = ParentNodeVisitor()
            transformer.visit(tree)

            # Create module node
            module_name = self.get_module_name(github_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': github_path,
                'code': content
            })

            # Track in symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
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
                    self.import_table[github_path].append(import_info)

                    if node.module:
                        for alias in node.names:
                            symbol_name = alias.asname if alias.asname else alias.name
                            self.reexport_table[module_name].add(symbol_name)

                elif isinstance(node, ast.ClassDef):
                    # Get class source code
                    class_code = ast.get_source_segment(content, node)
                    if class_code and len(class_code) > 50000:  # Limit very large class definitions
                        class_code = class_code[:50000] + "... [truncated]"

                    class_id = self._create_node(
                        'CLASS',
                        {
                            'name': node.name,
                            'file_path': github_path,
                            'code': class_code
                        },
                        f"MATCH (m:MODULE {{id: '{module_id}'}})",
                        "(m)-[:CONTAINS]->(n)"
                    )

                    # Add to symbol table
                    self.symbol_table[f"{module_name}.{node.name}"] = Symbol(
                        name=node.name,
                        kind="CLASS",
                        file_path=github_path,
                        node_id=class_id
                    )

                    # Process methods
                    for child in node.body:
                        if isinstance(child, ast.FunctionDef):
                            method_code = ast.get_source_segment(content, child)
                            if method_code and len(method_code) > 20000:
                                method_code = method_code[:20000] + "... [truncated]"

                            self._create_node(
                                'METHOD',
                                {
                                    'name': child.name,
                                    'file_path': github_path,
                                    'code': method_code,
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
                        function_code = ast.get_source_segment(content, node)
                        if function_code and len(function_code) > 20000:
                            function_code = function_code[:20000] + "... [truncated]"

                        function_id = self._create_node(
                            'FUNCTION',
                            {
                                'name': node.name,
                                'file_path': github_path,
                                'code': function_code,
                                'signature': self.get_function_signature(node)
                            },
                            f"MATCH (m:MODULE {{id: '{module_id}'}})",
                            "(m)-[:CONTAINS]->(n)"
                        )

                        # Add to symbol table
                        self.symbol_table[f"{module_name}.{node.name}"] = Symbol(
                            name=node.name,
                            kind="FUNCTION",
                            file_path=github_path,
                            node_id=function_id
                        )

        except SyntaxError as e:
            logger.warning(f"Syntax error in {github_path}: {str(e)}. Skipping file.")
        except Exception as e:
            logger.error(f"Error processing file {github_path}: {str(e)}")

    def extract_ipynb_code(self, content: str) -> str:
        """Extracts and concatenates code cells from notebook content."""
        try:
            notebook = json.loads(content)
            code_cells = []
            for cell in notebook.get('cells', []):
                if cell.get('cell_type') == 'code':
                    source = cell.get('source', [])
                    if isinstance(source, list):
                        code_cells.append("".join(source))
                    else:
                        code_cells.append(str(source))

            return "\n".join(code_cells)
        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON in notebook content")
            return ""
        except Exception as e:
            logger.warning(f"Error processing notebook: {str(e)}")
            return ""

    def process_non_python_file(self, content: str, github_path: str) -> None:
        """Process a non-Python file content from GitHub API."""
        try:
            ext = Path(github_path).suffix.lower()
            processed_content = content
            documentation = ""

            # Limit file sizes for large content
            max_content_size = 1024 * 1024  # 1MB

            if ext == '.ipynb':
                # For notebooks, extract the Python code from code cells
                processed_content = self.extract_ipynb_code(content)
                documentation = content[:max_content_size] if len(content) < max_content_size else content[
                                                                                                   :max_content_size] + "... [truncated]"
            else:
                # For other file types, limit size if needed
                if len(content) >= max_content_size:
                    processed_content = content[:max_content_size] + "... [truncated]"

            module_name = self.get_module_name(github_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': github_path,
                'code': processed_content,
                'documentation': documentation  # Additional property as per your schema
            })

            # Add to symbol table for possible cross-referencing later
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
                node_id=module_id
            )

        except Exception as e:
            logger.error(f"Error processing non-Python file {github_path}: {str(e)}")

    def phase2_complete_edges(self):
        """Phase 2: Create REEXPORTS edges and DEPENDS_ON edges (only direct containments)."""
        logger.info("Starting Phase 2: Creating REEXPORTS and DEPENDS_ON edges...")

        with self.driver.session() as session:
            for module, reexports in self.reexport_table.items():
                module_symbol = self.symbol_table.get(module)
                if not module_symbol:
                    continue

                for reexport in reexports:
                    try:
                        # Use parameterized queries for security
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
                    except Exception as e:
                        logger.warning(f"Error creating relationship for {module}.{reexport}: {str(e)}")

    def close(self):
        """Close the Neo4j driver."""
        try:
            if self.driver:
                self.driver.close()
        except Exception as e:
            logger.error(f"Error closing Neo4j connection: {str(e)}")


class GitHubRepoProcessor:
    """API-based processor for GitHub repositories (no Git cloning required)."""

    def __init__(self, github_repo: str, github_token: str,
                 neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 branch: str = "main", clear_existing: bool = False):
        # Validate inputs
        if not github_repo or not '/' in github_repo:
            raise ValueError("Invalid GitHub repository format. Expected 'owner/repo'")

        if not github_token:
            raise ValueError("GitHub token is required")

        if not neo4j_uri:
            raise ValueError("Invalid Neo4j URI format")

        self.github_repo = github_repo
        self.github_token = github_token
        self.branch = branch
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.clear_existing = clear_existing
        self.indexer = None
        self.repo_metadata = {}

    def process(self):
        """Process the GitHub repository and create a knowledge graph without cloning."""
        start_time = datetime.now()
        logger.info(f"Starting knowledge graph generation for {self.github_repo}")

        try:
            # Initialize GitHub API client
            g = Github(self.github_token)

            # Get the repository
            repo = g.get_repo(self.github_repo)
            logger.info(f"Successfully connected to GitHub repository: {self.github_repo}")

            # Initialize the codebase indexer
            self.indexer = CodebaseIndexer(
                uri=self.neo4j_uri,
                user=self.neo4j_user,
                password=self.neo4j_password,
                project_root=self.github_repo
            )

            # Clear existing data if requested
            if self.clear_existing:
                self._clear_existing_data()

            # Collect repository metadata
            self.repo_metadata = {
                'name': repo.name,
                'full_name': repo.full_name,
                'description': repo.description,
                'default_branch': repo.default_branch,
                'stars': repo.stargazers_count,
                'forks': repo.forks_count,
                'language': repo.language,
                'created_at': repo.created_at.isoformat() if repo.created_at else None,
                'updated_at': repo.updated_at.isoformat() if repo.updated_at else None
            }

            # Process all files in the repository
            self._process_repository_contents(repo)

            # Create REEXPORTS and DEPENDS_ON edges
            self.indexer.phase2_complete_edges()

            # Add repository metadata to the graph
            self._add_repo_metadata()

            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            logger.info(f"Knowledge graph created successfully in {execution_time:.2f} seconds")
            logger.info(f"Total symbols indexed: {len(self.indexer.symbol_table)}")

            return {
                "success": True,
                "repository": self.github_repo,
                "symbols_indexed": len(self.indexer.symbol_table),
                "execution_time_seconds": execution_time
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

    def _clear_existing_data(self):
        """Clear existing data for this repository in Neo4j."""
        try:
            with self.indexer.driver.session() as session:
                query = """
                MATCH (repo:REPOSITORY {name: $repo_name})
                OPTIONAL MATCH (repo)-[:CONTAINS]->(m)
                DETACH DELETE repo, m
                """
                session.run(query, {'repo_name': self.github_repo})
                logger.info(f"Cleared existing data for repository {self.github_repo}")
        except Exception as e:
            logger.error(f"Error clearing existing data: {str(e)}")

    def _process_repository_contents(self, repo):
        """Process all contents of the repository recursively."""
        logger.info(f"Processing repository contents from branch: {self.branch}")

        # Process files recursively
        self._process_directory(repo, "", "/")

    def _process_directory(self, repo, path, module_path):
        """Recursively process a directory in the repository."""
        try:
            contents = repo.get_contents(path, ref=self.branch)

            # If we got a single file instead of a list, wrap it in a list
            if not isinstance(contents, list):
                contents = [contents]

            for content in contents:
                if content.type == "dir":
                    # Process subdirectory - update the module path
                    new_module_path = f"{module_path}.{content.name}" if module_path != "/" else content.name
                    logger.debug(f"Processing directory: {content.path}")
                    self._process_directory(repo, content.path, new_module_path)

                elif content.type == "file":
                    # Skip very large files
                    if content.size > 1 * 1024 * 1024:  # 1MB
                        logger.info(f"Skipping large file: {content.path} ({content.size} bytes)")
                        continue

                    # Skip non-text files and other files we don't want to index
                    file_extension = os.path.splitext(content.name)[1].lower()
                    if file_extension in ['.pyc', '.so', '.dll', '.exe', '.jpg', '.jpeg', '.png', '.gif']:
                        logger.debug(f"Skipping binary file: {content.path}")
                        continue

                    # Process the file based on its type
                    logger.debug(f"Processing file: {content.path}")
                    self._process_file(repo, content)

        except GithubException as e:
            logger.error(f"GitHub API error processing directory {path}: {str(e)}")
        except Exception as e:
            logger.error(f"Error processing directory {path}: {str(e)}")

    def _process_file(self, repo, content_file):
        """Process a single file from the repository."""
        file_path = content_file.path
        file_extension = os.path.splitext(file_path)[1].lower()

        try:
            # Get file content
            file_content = content_file.decoded_content.decode('utf-8')

            # Process based on file type
            if file_extension == '.py':
                self.indexer.process_python_file(file_content, file_path)
            else:
                self.indexer.process_non_python_file(file_content, file_path)

        except UnicodeDecodeError:
            logger.info(f"Skipping binary file: {file_path}")
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {str(e)}")

    def _add_repo_metadata(self):
        """Add repository metadata to the graph."""
        try:
            # Connect to Neo4j
            with self.indexer.driver.session() as session:
                # Add repository node with additional metadata
                repo_id = str(uuid.uuid4())
                properties = {
                    'id': repo_id,
                    'name': self.github_repo,
                    'url': f"https://github.com/{self.github_repo}",
                    'branch': self.branch,
                    'indexed_at': datetime.now().isoformat()
                }

                # Add additional metadata from GitHub API
                properties.update(self.repo_metadata)

                # Create repository node with parameterized query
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

                # Add some additional analytics information
                stats_query = """
                MATCH (r:REPOSITORY {id: $repo_id})
                MATCH (r)-[:CONTAINS]->(m:MODULE)
                WITH r, count(m) as moduleCount
                MATCH (m:MODULE)-[:CONTAINS]->(c:CLASS)
                WITH r, moduleCount, count(c) as classCount
                MATCH (m:MODULE)-[:CONTAINS]->(f:FUNCTION)
                WITH r, moduleCount, classCount, count(f) as functionCount
                MATCH (c:CLASS)-[:HAS_METHOD]->(mt:METHOD)
                WITH r, moduleCount, classCount, functionCount, count(mt) as methodCount
                SET r.stats = {
                    moduleCount: moduleCount,
                    classCount: classCount,
                    functionCount: functionCount,
                    methodCount: methodCount,
                    totalSymbols: moduleCount + classCount + functionCount + methodCount
                }
                """
                session.run(stats_query, {'repo_id': repo_id})

        except Exception as e:
            logger.error(f"Error adding repository metadata: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Python knowledge graph from GitHub repository")
    parser.add_argument("--github-repo", help="GitHub repository in 'owner/repo' format")
    parser.add_argument("--github-token", help="GitHub API token")
    parser.add_argument("--branch", default="main", help="GitHub branch to process (default: main)")
    parser.add_argument("--neo4j-uri", help="Neo4j URI (e.g., bolt://localhost:7687)")
    parser.add_argument("--neo4j-user", help="Neo4j username")
    parser.add_argument("--neo4j-password", help="Neo4j password")
    parser.add_argument("--clear-existing", action="store_true", help="Clear existing repository data before processing")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], 
                        help="Logging level")
    
    args = parser.parse_args()
    
    # Get parameters from environment variables if not provided via command line
    github_repo = args.github_repo or os.environ.get("GITHUB_REPO")
    github_token = args.github_token or os.environ.get("GITHUB_TOKEN")
    neo4j_uri = os.environ.get("NEO4J_URI")
    neo4j_user = os.environ.get("NEO4J_USER")
    neo4j_password = os.environ.get("NEO4J_PASSWORD")
    branch = os.environ.get("GITHUB_BRANCH", "main")
    
    # Validate required parameters
    missing_params = []
    if not github_repo:
        missing_params.append("github-repo (or GITHUB_REPO env var)")
    if not github_token:
        missing_params.append("github-token (or GITHUB_TOKEN env var)")
    if not neo4j_uri:
        missing_params.append("neo4j-uri (or NEO4J_URI env var)")
    if not neo4j_user:
        missing_params.append("neo4j-user (or NEO4J_USER env var)")
    if not neo4j_password:
        missing_params.append("neo4j-password (or NEO4J_PASSWORD env var)")
    
    if missing_params:
        for param in missing_params:
            logger.error(f"Missing required parameter: {param}")
        exit(1)
    
    # Configure logging
    logging_level = getattr(logging, args.log_level)
    logging.basicConfig(
        level=logging_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info(f"Processing repository: {github_repo}, branch: {branch}")
    
    # Process the repository
    processor = GitHubRepoProcessor(
        github_repo=github_repo,
        github_token=github_token,
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
        branch=branch,
        clear_existing=args.clear_existing
    )
    
    try:
        result = processor.process()
        
        if result["success"]:
            logger.info(f"Successfully processed repository: {github_repo}")
            logger.info(f"Indexed {result['symbols_indexed']} symbols in {result['execution_time_seconds']:.2f} seconds")
            exit(0)
        else:
            logger.error(f"Failed to process repository: {github_repo}")
            logger.error(f"Error: {result['error']}")
            exit(1)
    except Exception as e:
        logger.error(f"Unhandled exception during processing: {str(e)}", exc_info=True)
        exit(1)