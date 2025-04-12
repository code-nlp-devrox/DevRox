import os
import json
import logging
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Set, Optional, List, Any
from collections import defaultdict
from dataclasses import dataclass

import esprima
from esprima import nodes
from github import Github
from github.GithubException import GithubException
from github.ContentFile import ContentFile
from neo4j import GraphDatabase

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
    is_default: bool = False
    import_type: str = "import"  # "import" or "require"


@dataclass
class Symbol:
    name: str
    kind: str  # CLASS, FUNCTION, METHOD, VARIABLE
    file_path: str
    node_id: str
    scope: Optional[str] = None  # For methods, this would be the class name
    is_exported: bool = False


class JSCodebaseIndexer:
    def __init__(self, uri: str = "bolt://localhost:7687",
                 user: str = "neo4j",
                 password: str = "password",
                 project_root: Optional[str] = None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.project_root = project_root if project_root else ""

        # Phase 1 tracking
        self.symbol_table: Dict[str, Symbol] = {}  # Fully qualified name -> Symbol
        self.import_table: Dict[str, List[ImportInfo]] = defaultdict(list)  # file_path -> [ImportInfo]
        self.export_table: Dict[str, Set[str]] = defaultdict(set)  # module -> exported symbols

        # File extensions to process with JS-specific parsing
        self.js_extensions = {'.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs'}
        self.css_extensions = {'.css', '.scss', '.sass', '.less', '.styl'}
        self.template_extensions = {'.html', '.vue', '.svelte', '.astro', '.ejs', '.hbs', '.pug'}

    def get_module_name(self, file_path: str) -> str:
        """Convert GitHub file path to module name."""
        # Remove leading slash if present
        if file_path.startswith('/'):
            file_path = file_path[1:]

        # Convert path to module notation (for JavaScript imports)
        module_path = str(Path(file_path).with_suffix(''))

        # Handle index files
        if module_path.endswith('/index'):
            module_path = module_path[:-6]  # Remove /index

        return module_path

    def resolve_relative_import(self, import_info: ImportInfo, current_module_path: str) -> str:
        """Resolve relative import to absolute import path."""
        if not import_info.is_relative:
            return import_info.module_path

        # Get the base directory of the current module
        current_dir = str(Path(current_module_path).parent)

        # Handle different relative path patterns
        if import_info.module_path.startswith('./'):
            # Same directory
            relative_path = import_info.module_path[2:]
            return str(Path(current_dir) / relative_path)
        elif import_info.module_path.startswith('../'):
            # Parent directory(s)
            # Count the number of ../
            level = 0
            path = import_info.module_path
            while path.startswith('../'):
                level += 1
                path = path[3:]

            # Go up 'level' directories
            resolved_dir = current_dir
            for _ in range(level):
                resolved_dir = str(Path(resolved_dir).parent)

            return str(Path(resolved_dir) / path)

        # Default case - just return the original
        return import_info.module_path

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

    def process_js_file(self, content: str, github_path: str) -> None:
        """Process a JavaScript/TypeScript file content from GitHub API."""
        try:
            # Parse the content
            ast = esprima.parseModule(content, {'jsx': True, 'comment': True, 'loc': True, 'range': True})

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

            # Lists to track different node types
            classes = []
            functions = []
            exports = []
            imports = []
            variables = []

            # Traverse the AST to find declarations
            self._traverse_js_ast(ast.body, classes, functions, exports, imports, variables)

            # Process import statements
            for import_node in imports:
                self._process_import(import_node, github_path, module_name)

            # Process export statements
            for export_node in exports:
                self._process_export(export_node, github_path, module_name)

            # Process class declarations
            for class_node in classes:
                self._process_class(class_node, github_path, module_id, module_name)

            # Process function declarations
            for func_node in functions:
                self._process_function(func_node, github_path, module_id, module_name)

            # Process variable declarations (for component functions, etc.)
            for var_node in variables:
                self._process_variable(var_node, github_path, module_id, module_name)

        except Exception as e:
            logger.warning(f"Error processing JS file {github_path}: {str(e)}")

    def _traverse_js_ast(self, body, classes, functions, exports, imports, variables, parent=None):
        """Recursively traverse the JavaScript AST to collect nodes."""
        for node in body:
            if isinstance(node, nodes.ClassDeclaration):
                classes.append(node)
                # Also mark as exported if the parent is an export declaration
                if parent and isinstance(parent, nodes.ExportNamedDeclaration):
                    node.is_exported = True

            elif isinstance(node, nodes.FunctionDeclaration):
                functions.append(node)
                # Also mark as exported if the parent is an export declaration
                if parent and isinstance(parent, nodes.ExportNamedDeclaration):
                    node.is_exported = True

            elif isinstance(node, nodes.VariableDeclaration):
                # For arrow functions stored in variables
                variables.append(node)
                # Also mark as exported if the parent is an export declaration
                if parent and isinstance(parent, nodes.ExportNamedDeclaration):
                    node.is_exported = True

            elif isinstance(node, nodes.ExportNamedDeclaration) or isinstance(node, nodes.ExportDefaultDeclaration):
                exports.append(node)
                # Recursively process the declaration within the export
                if hasattr(node, 'declaration') and node.declaration:
                    if isinstance(node.declaration, (nodes.ClassDeclaration, nodes.FunctionDeclaration)):
                        # Add the export flag to the declaration
                        node.declaration.is_exported = True
                        if isinstance(node.declaration, nodes.ClassDeclaration):
                            classes.append(node.declaration)
                        else:
                            functions.append(node.declaration)
                    elif isinstance(node.declaration, nodes.VariableDeclaration):
                        node.declaration.is_exported = True
                        variables.append(node.declaration)

            elif isinstance(node, nodes.ImportDeclaration):
                imports.append(node)

            # Handle blocks that might contain more declarations
            elif hasattr(node, 'body') and isinstance(node.body, list):
                self._traverse_js_ast(node.body, classes, functions, exports, imports, variables, node)
            elif hasattr(node, 'body') and hasattr(node.body, 'body') and isinstance(node.body.body, list):
                self._traverse_js_ast(node.body.body, classes, functions, exports, imports, variables, node)

    def _process_import(self, node, github_path, module_name):
        """Process an import statement."""
        if isinstance(node, nodes.ImportDeclaration):
            # ES Modules import
            source = node.source.value
            is_relative = source.startswith('./') or source.startswith('../')

            # Process import specifiers
            symbols = []
            has_default = False

            for specifier in node.specifiers:
                if isinstance(specifier, nodes.ImportDefaultSpecifier):
                    symbols.append(specifier.local.name)
                    has_default = True
                elif isinstance(specifier, nodes.ImportSpecifier):
                    imported_name = specifier.imported.name if hasattr(specifier, 'imported') else specifier.local.name
                    symbols.append(imported_name)

            import_info = ImportInfo(
                module_path=source,
                symbols=symbols,
                is_relative=is_relative,
                is_default=has_default,
                import_type="import"
            )

            self.import_table[github_path].append(import_info)

    def _process_export(self, node, github_path, module_name):
        """Process an export statement to track exported symbols."""
        if isinstance(node, nodes.ExportNamedDeclaration):
            # Named exports like: export { foo, bar }
            if node.specifiers:
                for specifier in node.specifiers:
                    if hasattr(specifier, 'exported'):
                        symbol_name = specifier.exported.name
                        self.export_table[module_name].add(symbol_name)

            # Direct exports like: export function foo() {}
            elif hasattr(node, 'declaration') and node.declaration:
                if isinstance(node.declaration, nodes.FunctionDeclaration):
                    self.export_table[module_name].add(node.declaration.id.name)
                elif isinstance(node.declaration, nodes.ClassDeclaration):
                    self.export_table[module_name].add(node.declaration.id.name)
                elif isinstance(node.declaration, nodes.VariableDeclaration):
                    for declarator in node.declaration.declarations:
                        if hasattr(declarator, 'id') and hasattr(declarator.id, 'name'):
                            self.export_table[module_name].add(declarator.id.name)

        elif isinstance(node, nodes.ExportDefaultDeclaration):
            # Default exports
            if hasattr(node, 'declaration'):
                if hasattr(node.declaration, 'id') and node.declaration.id:
                    # Named function or class as default export
                    self.export_table[module_name].add('default')
                else:
                    # Anonymous function or expression as default export
                    self.export_table[module_name].add('default')

    def _process_class(self, node, github_path, module_id, module_name):
        """Process a class declaration."""
        # Extract class name and create class node
        class_name = node.id.name if hasattr(node, 'id') and node.id else "AnonymousClass"

        # Extract class source code
        class_code = self._get_node_code(node, github_path)

        # Check if the class is exported
        is_exported = hasattr(node, 'is_exported') and node.is_exported

        # Create class node
        class_id = self._create_node(
            'CLASS',
            {
                'name': class_name,
                'file_path': github_path,
                'code': class_code,
                'is_exported': is_exported
            },
            f"MATCH (m:MODULE {{id: '{module_id}'}})",
            "(m)-[:CONTAINS]->(n)"
        )

        # Add to symbol table
        self.symbol_table[f"{module_name}.{class_name}"] = Symbol(
            name=class_name,
            kind="CLASS",
            file_path=github_path,
            node_id=class_id,
            is_exported=is_exported
        )

        # Process methods
        if hasattr(node, 'body') and hasattr(node.body, 'body'):
            for element in node.body.body:
                if isinstance(element, nodes.MethodDefinition):
                    method_name = element.key.name if hasattr(element.key, 'name') else "anonymousMethod"
                    method_code = self._get_node_code(element, github_path)

                    # Get method signature
                    method_params = []
                    if hasattr(element, 'value') and hasattr(element.value, 'params'):
                        for param in element.value.params:
                            if hasattr(param, 'name'):
                                method_params.append(param.name)
                            elif hasattr(param, 'left') and hasattr(param.left, 'name'):
                                method_params.append(f"{param.left.name}=default")

                    # Create method node
                    self._create_node(
                        'METHOD',
                        {
                            'name': method_name,
                            'file_path': github_path,
                            'code': method_code,
                            'signature': f"({', '.join(method_params)})",
                            'class_id': class_id
                        },
                        f"MATCH (c:CLASS {{id: '{class_id}'}})",
                        "(c)-[:HAS_METHOD]->(n)"
                    )

    def _process_function(self, node, github_path, module_id, module_name):
        """Process a function declaration."""
        # Only process top-level functions
        if not hasattr(node, 'id') or not node.id:
            return

        function_name = node.id.name
        function_code = self._get_node_code(node, github_path)

        # Check if the function is exported
        is_exported = hasattr(node, 'is_exported') and node.is_exported

        # Get function signature
        params = []
        if hasattr(node, 'params'):
            for param in node.params:
                if hasattr(param, 'name'):
                    params.append(param.name)
                elif hasattr(param, 'left') and hasattr(param.left, 'name'):
                    params.append(f"{param.left.name}=default")

        # Create function node
        function_id = self._create_node(
            'FUNCTION',
            {
                'name': function_name,
                'file_path': github_path,
                'code': function_code,
                'signature': f"({', '.join(params)})",
                'is_exported': is_exported
            },
            f"MATCH (m:MODULE {{id: '{module_id}'}})",
            "(m)-[:CONTAINS]->(n)"
        )

        # Add to symbol table
        self.symbol_table[f"{module_name}.{function_name}"] = Symbol(
            name=function_name,
            kind="FUNCTION",
            file_path=github_path,
            node_id=function_id,
            is_exported=is_exported
        )

    def _process_variable(self, node, github_path, module_id, module_name):
        """Process a variable declaration that might contain function expressions."""
        if not hasattr(node, 'declarations'):
            return

        # Check if the variable declaration is exported
        is_exported = hasattr(node, 'is_exported') and node.is_exported

        for declarator in node.declarations:
            if not hasattr(declarator, 'id') or not hasattr(declarator.id, 'name'):
                continue

            var_name = declarator.id.name

            # Check if this is a function expression or arrow function
            is_function = False
            if hasattr(declarator, 'init'):
                init = declarator.init
                is_function = (hasattr(init, 'type') and
                               (init.type == 'FunctionExpression' or init.type == 'ArrowFunctionExpression'))

            if is_function:
                var_code = self._get_node_code(declarator, github_path)

                # Get function signature
                params = []
                if hasattr(declarator.init, 'params'):
                    for param in declarator.init.params:
                        if hasattr(param, 'name'):
                            params.append(param.name)
                        elif hasattr(param, 'left') and hasattr(param.left, 'name'):
                            params.append(f"{param.left.name}=default")

                # For React components (convention: starts with uppercase)
                if var_name[0].isupper():
                    # Likely a React component
                    node_id = self._create_node(
                        'CLASS',  # We'll use CLASS for components too
                        {
                            'name': var_name,
                            'file_path': github_path,
                            'code': var_code,
                            'is_component': True,
                            'is_exported': is_exported
                        },
                        f"MATCH (m:MODULE {{id: '{module_id}'}})",
                        "(m)-[:CONTAINS]->(n)"
                    )

                    # Add to symbol table
                    self.symbol_table[f"{module_name}.{var_name}"] = Symbol(
                        name=var_name,
                        kind="CLASS",  # Using CLASS for component consistency
                        file_path=github_path,
                        node_id=node_id,
                        is_exported=is_exported
                    )
                else:
                    # Regular function
                    node_id = self._create_node(
                        'FUNCTION',
                        {
                            'name': var_name,
                            'file_path': github_path,
                            'code': var_code,
                            'signature': f"({', '.join(params)})",
                            'is_exported': is_exported
                        },
                        f"MATCH (m:MODULE {{id: '{module_id}'}})",
                        "(m)-[:CONTAINS]->(n)"
                    )

                    # Add to symbol table
                    self.symbol_table[f"{module_name}.{var_name}"] = Symbol(
                        name=var_name,
                        kind="FUNCTION",
                        file_path=github_path,
                        node_id=node_id,
                        is_exported=is_exported
                    )

    def _get_node_code(self, node, github_path):
        """Extract the source code for a specific node."""
        # In a real implementation, we'd use the source map or location info
        # to extract the exact source. Here we're simplifying.
        # For a complete implementation, we'd need to track the original file content
        # and use node.range or node.loc to extract the exact source

        # Since we don't have direct access to source maps here,
        # we'll return a placeholder. In a real implementation,
        # you'd extract the actual source code based on node.range
        return f"/* Source code for {node.type} in {github_path} */"

    def process_css_file(self, content: str, github_path: str) -> None:
        """Process a CSS file content from GitHub API."""
        try:
            # For CSS files, we'll just create a module node with the content
            module_name = self.get_module_name(github_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': github_path,
                'code': content,
                'language': 'css'
            })

            # Add to symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
                node_id=module_id
            )

            # A more advanced implementation would parse the CSS
            # and extract classes, IDs, and other selectors

        except Exception as e:
            logger.warning(f"Error processing CSS file {github_path}: {str(e)}")

    def process_html_template_file(self, content: str, github_path: str) -> None:
        """Process HTML, Vue, Svelte, or other template files from GitHub API."""
        try:
            # For template files, we'll create a module node with the content
            module_name = self.get_module_name(github_path)
            file_ext = Path(github_path).suffix.lower()

            # Determine the template type
            template_type = file_ext.lstrip('.')

            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': github_path,
                'code': content,
                'language': template_type
            })

            # Add to symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
                node_id=module_id
            )

            # A more advanced implementation would parse the template files
            # and extract components, script sections, etc.

        except Exception as e:
            logger.warning(f"Error processing template file {github_path}: {str(e)}")

    def process_json_file(self, content: str, github_path: str) -> None:
        """Process JSON configuration files from GitHub API."""
        try:
            # Parse JSON content
            json_data = json.loads(content)

            module_name = self.get_module_name(github_path)
            file_name = Path(github_path).name

            # Special handling for package.json
            if file_name == 'package.json':
                # Extract dependencies
                dependencies = {}
                if 'dependencies' in json_data:
                    dependencies.update(json_data['dependencies'])
                if 'devDependencies' in json_data:
                    dependencies.update(json_data['devDependencies'])

                module_id = self._create_node('MODULE', {
                    'name': module_name,
                    'file_path': github_path,
                    'code': content,
                    'language': 'json',
                    'package_name': json_data.get('name', ''),
                    'version': json_data.get('version', ''),
                    'description': json_data.get('description', ''),
                    'dependencies': dependencies
                })
            else:
                # Regular JSON file
                module_id = self._create_node('MODULE', {
                    'name': module_name,
                    'file_path': github_path,
                    'code': content,
                    'language': 'json'
                })

            # Add to symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
                node_id=module_id
            )

        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON in file {github_path}")
        except Exception as e:
            logger.warning(f"Error processing JSON file {github_path}: {str(e)}")

    def process_typescript_file(self, content: str, github_path: str) -> None:
        """Process TypeScript files from GitHub API."""
        # For TypeScript, we'll leverage the same JS parser but with extended handling
        # Since esprima has some TypeScript support, we'll use the process_js_file method
        # as a starting point
        try:
            # Process with JS parser first
            self.process_js_file(content, github_path)

            # Update the module node to indicate it's TypeScript
            module_name = self.get_module_name(github_path)
            symbol = self.symbol_table.get(module_name)

            if symbol:
                with self.driver.session() as session:
                    session.run("""
                    MATCH (m:MODULE {id: $node_id})
                    SET m.language = 'typescript'
                    """, {'node_id': symbol.node_id})

            # A more complete implementation would handle:
            # - TypeScript interfaces
            # - Type aliases
            # - Enums
            # - Generic types

        except Exception as e:
            logger.warning(f"Error processing TypeScript file {github_path}: {str(e)}")

    def process_non_js_file(self, content: str, github_path: str) -> None:
        """Process a non-JS/TS file content from GitHub API."""
        try:
            ext = Path(github_path).suffix.lower()

            # Create a basic module node
            module_name = self.get_module_name(github_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': github_path,
                'code': content[:100000] if len(content) > 100000 else content
            })

            # Add to symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
                node_id=module_id
            )

        except Exception as e:
            logger.error(f"Error processing file {github_path}: {str(e)}")

    def phase2_complete_edges(self):
        """Phase 2: Create REEXPORTS edges and DEPENDS_ON edges."""
        logger.info("Starting Phase 2: Creating REEXPORTS and DEPENDS_ON edges...")

        with self.driver.session() as session:
            # Process exports
            for module, exported_symbols in self.export_table.items():
                module_symbol = self.symbol_table.get(module)
                if not module_symbol:
                    continue

                for symbol_name in exported_symbols:
                    # Create REEXPORTS relationships
                    try:
                        reexport_query = """
                        MATCH (m:MODULE { id: $module_id })
                        MATCH (s)
                        WHERE s.name = $symbol_name 
                              AND (s:CLASS OR s:FUNCTION OR s:METHOD)
                        MERGE (m)-[:REEXPORTS]->(s)
                        """
                        session.run(reexport_query, {
                            'module_id': module_symbol.node_id,
                            'symbol_name': symbol_name
                        })
                    except Exception as e:
                        logger.warning(f"Error creating REEXPORTS relationship for {module}.{symbol_name}: {str(e)}")

            # Process imports to create DEPENDS_ON relationships
            for file_path, imports in self.import_table.items():
                # Get the module symbol for this file
                module_name = self.get_module_name(file_path)
                source_module = self.symbol_table.get(module_name)
                if not source_module:
                    continue

                for import_info in imports:
                    try:
                        # Resolve the import path
                        resolved_path = self.resolve_relative_import(import_info, file_path)

                        # Don't create dependencies for external modules
                        if import_info.is_relative:
                            target_module_name = self.get_module_name(resolved_path)
                            target_module = self.symbol_table.get(target_module_name)

                            if target_module:
                                depends_query = """
                                MATCH (source:MODULE { id: $source_id })
                                MATCH (target:MODULE { id: $target_id })
                                MERGE (source)-[:DEPENDS_ON]->(target)
                                """
                                session.run(depends_query, {
                                    'source_id': source_module.node_id,
                                    'target_id': target_module.node_id
                                })
                    except Exception as e:
                        logger.warning(
                            f"Error creating DEPENDS_ON relationship for {file_path} -> {import_info.module_path}: {str(e)}")

    def close(self):
        """Close the Neo4j driver."""
        try:
            if self.driver:
                self.driver.close()
        except Exception as e:
            logger.error(f"Error closing Neo4j connection: {str(e)}")


class GitHubJSRepoProcessor:
    """API-based processor for JavaScript GitHub repositories."""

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
        logger.info(f"Starting JavaScript knowledge graph generation for {self.github_repo}")

        try:
            # Initialize GitHub API client
            g = Github(self.github_token)

            # Get the repository
            repo = g.get_repo(self.github_repo)
            logger.info(f"Successfully connected to GitHub repository: {self.github_repo}")

            # Initialize the codebase indexer
            self.indexer = JSCodebaseIndexer(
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
                    # Skip node_modules and other common directories to exclude
                    if content.name in ['node_modules', '.git', 'dist', 'build', 'out', '.next', '.nuxt', '.output']:
                        logger.info(f"Skipping directory: {content.path}")
                        continue

                    # Process subdirectory
                    new_module_path = f"{module_path}.{content.name}" if module_path != "/" else content.name
                    logger.debug(f"Processing directory: {content.path}")
                    self._process_directory(repo, content.path, new_module_path)

                elif content.type == "file":
                    # Skip very large files
                    if content.size > 1 * 1024 * 1024:  # 1MB
                        logger.info(f"Skipping large file: {content.path} ({content.size} bytes)")
                        continue

                    # Skip binary files and other files we don't want to index
                    file_extension = os.path.splitext(content.name)[1].lower()
                    if file_extension in ['.jpg', '.jpeg', '.png', '.gif', '.svg', '.ico', '.woff', '.ttf', '.eot']:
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
        """Process a single file from the repository based on its type."""
        file_path = content_file.path
        file_extension = os.path.splitext(file_path)[1].lower()

        try:
            # Get file content
            try:
                file_content = content_file.decoded_content.decode('utf-8')
            except UnicodeDecodeError:
                logger.info(f"Skipping binary file: {file_path}")
                return

            # Process based on file type
            if file_extension in self.indexer.js_extensions:
                if file_extension in ['.ts', '.tsx']:
                    self.indexer.process_typescript_file(file_content, file_path)
                else:
                    self.indexer.process_js_file(file_content, file_path)
            elif file_extension in self.indexer.css_extensions:
                self.indexer.process_css_file(file_content, file_path)
            elif file_extension in self.indexer.template_extensions:
                self.indexer.process_html_template_file(file_content, file_path)
            elif file_extension == '.json':
                self.indexer.process_json_file(file_content, file_path)
            else:
                self.indexer.process_non_js_file(file_content, file_path)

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


def lambda_handler(event, context):
    """AWS Lambda handler function."""
    # Get parameters from the event or environment variables
    github_repo = event.get('github_repo')
    github_token = event.get('github_token') or os.environ.get('GITHUB_TOKEN')
    neo4j_uri = event.get('neo4j_uri') or os.environ.get('NEO4J_URI')
    neo4j_user = event.get('neo4j_user') or os.environ.get('NEO4J_USER')
    neo4j_password = event.get('neo4j_password') or os.environ.get('NEO4J_PASSWORD')
    branch = event.get('branch', 'main')
    clear_existing = event.get('clear_existing', False)

    # Validate required parameters
    if not github_repo:
        return {
            'statusCode': 400,
            'body': json.dumps({
                'error': 'Missing required parameter: github_repo'
            })
        }

    if not github_token:
        return {
            'statusCode': 400,
            'body': json.dumps({
                'error': 'Missing GitHub token. Provide as event parameter or set GITHUB_TOKEN environment variable.'
            })
        }

    if not all([neo4j_uri, neo4j_user, neo4j_password]):
        return {
            'statusCode': 400,
            'body': json.dumps({
                'error': 'Missing Neo4j credentials. Provide as event parameters or set NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD environment variables.'
            })
        }

    try:
        # Process the repository
        processor = GitHubJSRepoProcessor(
            github_repo=github_repo,
            github_token=github_token,
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
            branch=branch,
            clear_existing=clear_existing
        )

        result = processor.process()

        return {
            'statusCode': 200,
            'body': json.dumps(result)
        }

    except Exception as e:
        logger.error(f"Error in lambda handler: {str(e)}", exc_info=True)
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': str(e)
            })
        }


# For local testing
if __name__ == "__main__":
    # Parse command-line arguments
    import argparse

    parser = argparse.ArgumentParser(description='Process a JavaScript GitHub repository into a Neo4j knowledge graph.')
    parser.add_argument('--repo', required=True, help='GitHub repository in format owner/repo')
    parser.add_argument('--token', help='GitHub API token (or set GITHUB_TOKEN env var)')
    parser.add_argument('--uri', help='Neo4j URI (e.g., bolt://localhost:7687) (or set NEO4J_URI env var)')
    parser.add_argument('--user', help='Neo4j username (or set NEO4J_USER env var)')
    parser.add_argument('--password', help='Neo4j password (or set NEO4J_PASSWORD env var)')
    parser.add_argument('--branch', default='main', help='Branch to process (default: main)')
    parser.add_argument('--clear', action='store_true', help='Clear existing data for this repository')

    args = parser.parse_args()

    # Configure logging for local execution
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Get credentials from command line args or environment variables
    github_token = args.token or os.environ.get('GITHUB_TOKEN')
    neo4j_uri = args.uri or os.environ.get('NEO4J_URI')
    neo4j_user = args.user or os.environ.get('NEO4J_USER')
    neo4j_password = args.password or os.environ.get('NEO4J_PASSWORD')

    # Validate required parameters
    if not github_token:
        parser.error("GitHub token is required. Provide with --token or set GITHUB_TOKEN environment variable.")

    if not all([neo4j_uri, neo4j_user, neo4j_password]):
        parser.error(
            "Neo4j credentials are required. Provide as arguments or set NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD environment variables.")

    # Process the repository
    processor = GitHubJSRepoProcessor(
        github_repo=args.repo,
        github_token=github_token,
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
        branch=args.branch,
        clear_existing=args.clear
    )

    result = processor.process()
    print(json.dumps(result, indent=2))