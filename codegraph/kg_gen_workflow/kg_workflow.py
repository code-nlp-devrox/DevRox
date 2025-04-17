import os
import json
import logging
from dotenv import load_dotenv
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Set, Optional, List, Any
from collections import defaultdict
from dataclasses import dataclass
import subprocess
import tempfile

from github import Github
from github.GithubException import GithubException
from github.ContentFile import ContentFile
from neo4j import GraphDatabase

# Configure logging for AWS Lambda
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Lambda has a 512MB /tmp directory that we can use for temporary storage if needed
TEMP_DIR = "/tmp"

load_dotenv()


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
    kind: str  # CLASS, FUNCTION, METHOD, VARIABLE, INTERFACE
    file_path: str
    node_id: str
    scope: Optional[str] = None  # For methods, this would be the class name
    is_exported: bool = False


class TypeScriptParser:
    """Parser that uses typescript-estree to parse TypeScript and JavaScript files."""

    def __init__(self):
        # Verify that Node.js is installed
        try:
            subprocess.run(["node", "--version"], capture_output=True, check=True)
        except (subprocess.SubprocessError, FileNotFoundError):
            logger.error("Node.js is required but not found. Please install Node.js.")
            raise RuntimeError("Node.js is required but not found")

        # Path to the parser script
        self.parser_script = self._create_parser_script()

    def _create_parser_script(self):
        """Create a temporary Node.js script for parsing TypeScript/JavaScript."""
        script = """
        const fs = require('fs');
        const parser = require('@typescript-eslint/typescript-estree');

        // Read the file content from stdin
        let content = '';
        process.stdin.on('data', chunk => {
            content += chunk;
        });

        process.stdin.on('end', () => {
            try {
                // Parse the content
                const ast = parser.parse(content, {
                    jsx: true,
                    tokens: false,
                    loc: true,
                    range: true,
                    comment: true,
                    useJSXTextNode: true,
                    // Include all TypeScript features
                    ecmaFeatures: {
                        jsx: true
                    }
                });

                // Output the AST as JSON
                console.log(JSON.stringify(ast));
                process.exit(0);
            } catch (error) {
                console.error(JSON.stringify({
                    error: true,
                    message: error.message,
                    stack: error.stack
                }));
                process.exit(1);
            }
        });
        """

        # Create a temporary file for the script
        script_file = tempfile.NamedTemporaryFile(mode='w', suffix='.js', delete=False)
        script_file.write(script)
        script_file.close()

        return script_file.name

    def parse(self, content: str) -> Dict:
        """Parse TypeScript/JavaScript content and return AST as dict."""
        try:
            # Execute the Node.js parser script with the content as input
            process = subprocess.Popen(
                ["node", self.parser_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            stdout, stderr = process.communicate(input=content)

            if process.returncode != 0:
                error_data = json.loads(stderr)
                logger.error(f"Parsing error: {error_data.get('message')}")
                return {"error": True, "message": error_data.get('message')}

            # Parse the AST from JSON
            return json.loads(stdout)

        except Exception as e:
            logger.error(f"Error parsing content: {str(e)}")
            return {"error": True, "message": str(e)}

    def cleanup(self):
        """Clean up temporary files."""
        try:
            os.unlink(self.parser_script)
        except Exception as e:
            logger.warning(f"Error cleaning up parser script: {str(e)}")


class JSCodebaseIndexer:
    def __init__(self, uri: str = "bolt://localhost:7687",
                 user: str = "neo4j",
                 password: str = "password",
                 project_root: Optional[str] = None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.project_root = project_root if project_root else ""
        self.parser = TypeScriptParser()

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
            # Parse the content using the TypeScript parser
            ast = self.parser.parse(content)

            if ast.get("error"):
                logger.warning(f"Error parsing {github_path}: {ast.get('message')}")
                return

            # Create module node
            module_name = self.get_module_name(github_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': github_path,
                'code': content,
                'language': 'javascript' if github_path.endswith(('.js', '.jsx', '.mjs', '.cjs')) else 'typescript'
            })

            # Track in symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
                node_id=module_id
            )

            # Process the AST
            self._process_ast(ast, content, github_path, module_id, module_name)

        except Exception as e:
            logger.warning(f"Error processing JS/TS file {github_path}: {str(e)}")

    def _process_ast(self, ast, content, github_path, module_id, module_name):
        """Process the AST to extract imports, exports, classes, functions, etc."""
        # Lists to track different node types
        classes = []
        functions = []
        exports = []
        imports = []
        variables = []
        interfaces = []

        # Get the program body
        body = ast.get('body', [])

        # Traverse the AST nodes
        self._collect_nodes(body, classes, functions, exports, imports, variables, interfaces)

        # Process imports
        for import_node in imports:
            self._process_import(import_node, github_path, module_name)

        # Process exports
        for export_node in exports:
            self._process_export(export_node, github_path, module_name)

        # Process classes
        for class_node in classes:
            self._process_class(class_node, content, github_path, module_id, module_name)

        # Process functions
        for func_node in functions:
            self._process_function(func_node, content, github_path, module_id, module_name)

        # Process variables (including React components)
        for var_node in variables:
            self._process_variable(var_node, content, github_path, module_id, module_name)

        # Process interfaces (TypeScript only)
        for interface_node in interfaces:
            self._process_interface(interface_node, content, github_path, module_id, module_name)

    def _collect_nodes(self, body, classes, functions, exports, imports, variables, interfaces, parent=None):
        """Recursively collect different node types from the AST."""
        for node in body:
            node_type = node.get('type')

            # Mark as exported if parent is an export declaration
            is_exported = parent and parent.get('type') in ('ExportNamedDeclaration', 'ExportDefaultDeclaration')
            if is_exported:
                node['is_exported'] = True

            # Collect different node types
            if node_type == 'ClassDeclaration':
                classes.append(node)

            elif node_type == 'FunctionDeclaration':
                functions.append(node)

            elif node_type == 'VariableDeclaration':
                variables.append(node)

            elif node_type == 'ImportDeclaration':
                imports.append(node)

            elif node_type == 'ExportNamedDeclaration' or node_type == 'ExportDefaultDeclaration':
                exports.append(node)
                # Process the declaration within the export
                if node.get('declaration'):
                    declaration = node.get('declaration')
                    declaration['is_exported'] = True
                    declaration_type = declaration.get('type')

                    if declaration_type == 'ClassDeclaration':
                        classes.append(declaration)
                    elif declaration_type == 'FunctionDeclaration':
                        functions.append(declaration)
                    elif declaration_type == 'VariableDeclaration':
                        variables.append(declaration)
                    elif declaration_type == 'TSInterfaceDeclaration':
                        interfaces.append(declaration)

            elif node_type == 'TSInterfaceDeclaration':
                interfaces.append(node)

            # Recursively process nested blocks
            if node.get('body') and isinstance(node.get('body'), dict) and node.get('body').get('body'):
                self._collect_nodes(
                    node.get('body').get('body'),
                    classes, functions, exports, imports, variables, interfaces,
                    node
                )

    def _process_import(self, node, github_path, module_name):
        """Process an import declaration."""
        if node.get('type') != 'ImportDeclaration':
            return

        source = node.get('source', {}).get('value', '')
        is_relative = source.startswith('./') or source.startswith('../')

        specifiers = node.get('specifiers', [])
        symbols = []
        has_default = False

        for specifier in specifiers:
            specifier_type = specifier.get('type')

            if specifier_type == 'ImportDefaultSpecifier':
                symbols.append(specifier.get('local', {}).get('name', ''))
                has_default = True
            elif specifier_type == 'ImportSpecifier':
                imported = specifier.get('imported', {})
                if imported:
                    symbols.append(imported.get('name', ''))
                else:
                    symbols.append(specifier.get('local', {}).get('name', ''))
            elif specifier_type == 'ImportNamespaceSpecifier':
                symbols.append('*')

        import_info = ImportInfo(
            module_path=source,
            symbols=symbols,
            is_relative=is_relative,
            is_default=has_default,
            import_type="import"
        )

        self.import_table[github_path].append(import_info)

    def _process_export(self, node, github_path, module_name):
        """Process an export declaration."""
        node_type = node.get('type')

        if node_type == 'ExportNamedDeclaration':
            # Process named exports
            if node.get('specifiers'):
                for specifier in node.get('specifiers', []):
                    if specifier.get('exported'):
                        symbol_name = specifier.get('exported', {}).get('name', '')
                        self.export_table[module_name].add(symbol_name)

            # Process direct exports (export function/class/etc.)
            declaration = node.get('declaration')
            if declaration:
                declaration_type = declaration.get('type')

                if declaration_type == 'FunctionDeclaration' and declaration.get('id'):
                    self.export_table[module_name].add(declaration.get('id', {}).get('name', ''))
                elif declaration_type == 'ClassDeclaration' and declaration.get('id'):
                    self.export_table[module_name].add(declaration.get('id', {}).get('name', ''))
                elif declaration_type == 'VariableDeclaration':
                    for declarator in declaration.get('declarations', []):
                        if declarator.get('id', {}).get('type') == 'Identifier':
                            self.export_table[module_name].add(declarator.get('id', {}).get('name', ''))
                elif declaration_type == 'TSInterfaceDeclaration' and declaration.get('id'):
                    self.export_table[module_name].add(declaration.get('id', {}).get('name', ''))

        elif node_type == 'ExportDefaultDeclaration':
            # Handle default exports
            self.export_table[module_name].add('default')

            # If it's a named declaration being exported as default, also track it
            declaration = node.get('declaration')
            if declaration and declaration.get('type') in (
            'FunctionDeclaration', 'ClassDeclaration') and declaration.get('id'):
                self.export_table[module_name].add(declaration.get('id', {}).get('name', ''))

        elif node_type == 'ExportAllDeclaration':
            # Export * from 'module'
            self.export_table[module_name].add('*')

    def _process_class(self, node, content, github_path, module_id, module_name):
        """Process a class declaration."""
        # Skip if no ID (anonymous class)
        if not node.get('id'):
            return

        class_name = node.get('id', {}).get('name', '')
        if not class_name:
            return

        # Get location for source extraction
        start = node.get('range', [0])[0]
        end = node.get('range', [0, 0])[1]

        # Extract class code
        class_code = content[start:end] if 0 <= start < end <= len(content) else "/* Code unavailable */"
        if len(class_code) > 50000:
            class_code = class_code[:50000] + "... [truncated]"

        # Check if exported
        is_exported = node.get('is_exported', False)

        # Create class node
        class_id = self._create_node(
            'CLASS',
            {
                'name': class_name,
                'file_path': github_path,
                'code': class_code,
                'is_exported': is_exported,
                'is_component': class_name[0].isupper()  # Heuristic for React components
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
        if node.get('body') and node.get('body').get('body'):
            for method_node in node.get('body').get('body', []):
                if method_node.get('type') == 'MethodDefinition':
                    self._process_method(method_node, content, github_path, class_id, class_name)

    def _process_method(self, node, content, github_path, class_id, class_name):
        """Process a class method."""
        # Get method name
        key = node.get('key', {})
        method_name = key.get('name', '')

        # Handle computed property names
        if not method_name and key.get('type') == 'Literal':
            method_name = str(key.get('value', ''))

        if not method_name:
            return

        # Get location for source extraction
        start = node.get('range', [0])[0]
        end = node.get('range', [0, 0])[1]

        # Extract method code
        method_code = content[start:end] if 0 <= start < end <= len(content) else "/* Code unavailable */"
        if len(method_code) > 20000:
            method_code = method_code[:20000] + "... [truncated]"

        # Get method parameters
        params = []
        if node.get('value') and node.get('value').get('params'):
            for param in node.get('value').get('params', []):
                param_type = param.get('type')
                if param_type == 'Identifier':
                    params.append(param.get('name', ''))
                elif param_type == 'AssignmentPattern':
                    left = param.get('left', {})
                    params.append(f"{left.get('name', '')}=default")
                elif param_type == 'RestElement':
                    arg = param.get('argument', {})
                    params.append(f"...{arg.get('name', '')}")
                else:
                    params.append('param')

        # Create method node
        self._create_node(
            'METHOD',
            {
                'name': method_name,
                'file_path': github_path,
                'code': method_code,
                'signature': f"({', '.join(params)})",
                'class_id': class_id
            },
            f"MATCH (c:CLASS {{id: '{class_id}'}})",
            "(c)-[:HAS_METHOD]->(n)"
        )

    def _process_function(self, node, content, github_path, module_id, module_name):
        """Process a function declaration."""
        # Skip anonymous functions
        if not node.get('id'):
            return

        function_name = node.get('id', {}).get('name', '')
        if not function_name:
            return

        # Get location for source extraction
        start = node.get('range', [0])[0]
        end = node.get('range', [0, 0])[1]

        # Extract function code
        function_code = content[start:end] if 0 <= start < end <= len(content) else "/* Code unavailable */"
        if len(function_code) > 20000:
            function_code = function_code[:20000] + "... [truncated]"

        # Check if exported
        is_exported = node.get('is_exported', False)

        # Get function parameters
        params = []
        for param in node.get('params', []):
            param_type = param.get('type')
            if param_type == 'Identifier':
                params.append(param.get('name', ''))
            elif param_type == 'AssignmentPattern':
                left = param.get('left', {})
                params.append(f"{left.get('name', '')}=default")
            elif param_type == 'RestElement':
                arg = param.get('argument', {})
                params.append(f"...{arg.get('name', '')}")
            elif param_type == 'ObjectPattern':
                params.append('{...}')
            elif param_type == 'ArrayPattern':
                params.append('[...]')
            else:
                params.append('param')

        # Check if this is likely a React component (PascalCase name)
        is_component = function_name[0].isupper()

        if is_component:
            # Create as a component (using the CLASS label for consistency)
            node_id = self._create_node(
                'CLASS',  # Using CLASS for components
                {
                    'name': function_name,
                    'file_path': github_path,
                    'code': function_code,
                    'signature': f"({', '.join(params)})",
                    'is_exported': is_exported,
                    'is_component': True
                },
                f"MATCH (m:MODULE {{id: '{module_id}'}})",
                "(m)-[:CONTAINS]->(n)"
            )
        else:
            # Create as a regular function
            node_id = self._create_node(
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
            kind="CLASS" if is_component else "FUNCTION",
            file_path=github_path,
            node_id=node_id,
            is_exported=is_exported
        )

    def _process_variable(self, node, content, github_path, module_id, module_name):
        """Process variable declarations that might contain functions/components."""
        # Skip invalid nodes
        if node.get('type') != 'VariableDeclaration':
            return

        # Check if exported
        is_exported = node.get('is_exported', False)

        # Process each declarator in the variable declaration
        for declarator in node.get('declarations', []):
            if declarator.get('type') != 'VariableDeclarator':
                continue

            # Skip if no ID or not an Identifier
            id_node = declarator.get('id')
            if not id_node or id_node.get('type') != 'Identifier':
                continue

            var_name = id_node.get('name', '')
            if not var_name:
                continue

            # Check if it's a function expression or arrow function
            init = declarator.get('init', {})
            init_type = init.get('type', '')

            is_function = init_type in ('FunctionExpression', 'ArrowFunctionExpression')
            if not is_function:
                continue

            # Get location for source extraction
            start = declarator.get('range', [0])[0]
            end = declarator.get('range', [0, 0])[1]

            # Extract variable code
            var_code = content[start:end] if 0 <= start < end <= len(content) else "/* Code unavailable */"
            if len(var_code) > 20000:
                var_code = var_code[:20000] + "... [truncated]"

            # Get function parameters
            params = []
            for param in init.get('params', []):
                param_type = param.get('type')
                if param_type == 'Identifier':
                    params.append(param.get('name', ''))
                elif param_type == 'AssignmentPattern':
                    left = param.get('left', {})
                    params.append(f"{left.get('name', '')}=default")
                elif param_type == 'RestElement':
                    arg = param.get('argument', {})
                    params.append(f"...{arg.get('name', '')}")
                elif param_type == 'ObjectPattern':
                    params.append('{...}')
                elif param_type == 'ArrayPattern':
                    params.append('[...]')
                else:
                    params.append('param')

            # Check if this is likely a React component (PascalCase name)
            is_component = var_name[0].isupper()

            if is_component:
                # Create as a component
                node_id = self._create_node(
                    'CLASS',  # Using CLASS for components
                    {
                        'name': var_name,
                        'file_path': github_path,
                        'code': var_code,
                        'signature': f"({', '.join(params)})",
                        'is_exported': is_exported,
                        'is_component': True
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
                # Create as a regular function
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

    def _process_interface(self, node, content, github_path, module_id, module_name):
        """Process a TypeScript interface declaration."""
        # Skip if no ID
        if not node.get('id'):
            return

        interface_name = node.get('id', {}).get('name', '')
        if not interface_name:
            return

        # Get location for source extraction
        start = node.get('range', [0])[0]
        end = node.get('range', [0, 0])[1]

        # Extract interface code
        interface_code = content[start:end] if 0 <= start < end <= len(content) else "/* Code unavailable */"
        if len(interface_code) > 20000:
            interface_code = interface_code[:20000] + "... [truncated]"

        # Check if exported
        is_exported = node.get('is_exported', False)

        # Create interface node
        interface_id = self._create_node(
            'INTERFACE',
            {
                'name': interface_name,
                'file_path': github_path,
                'code': interface_code,
                'is_exported': is_exported
            },
            f"MATCH (m:MODULE {{id: '{module_id}'}})",
            "(m)-[:CONTAINS]->(n)"
        )

        # Add to symbol table
        self.symbol_table[f"{module_name}.{interface_name}"] = Symbol(
            name=interface_name,
            kind="INTERFACE",
            file_path=github_path,
            node_id=interface_id,
            is_exported=is_exported
        )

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
                    'dependencies': json.dumps(dependencies)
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
                              AND (s:CLASS OR s:FUNCTION OR s:METHOD OR s:INTERFACE)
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
        """Close the Neo4j driver and cleanup resources."""
        try:
            if self.driver:
                self.driver.close()

            # Clean up the TypeScript parser
            self.parser.cleanup()
        except Exception as e:
            logger.error(f"Error closing connections: {str(e)}")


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
                OPTIONAL MATCH (m:MODULE)-[:CONTAINS]->(i:INTERFACE)
                WITH r, moduleCount, classCount, functionCount, methodCount, count(i) as interfaceCount
                SET r.stats = {
                    moduleCount: moduleCount,
                    classCount: classCount,
                    functionCount: functionCount,
                    methodCount: methodCount,
                    interfaceCount: interfaceCount,
                    totalSymbols: moduleCount + classCount + functionCount + methodCount + interfaceCount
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

    parser = argparse.ArgumentParser(
        description='Process a JavaScript/TypeScript GitHub repository into a Neo4j knowledge graph.')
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