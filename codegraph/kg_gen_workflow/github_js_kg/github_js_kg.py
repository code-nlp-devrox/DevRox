import os
import json
import logging
import re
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
from neo4j import GraphDatabase

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Lambda has a 512MB /tmp directory that we can use for temporary storage if needed
TEMP_DIR = "/tmp"

load_dotenv()

@dataclass
class ImportInfo:
    """Information about an import statement"""
    module_path: str
    symbols: List[str]
    is_relative: bool
    is_default: bool = False

@dataclass
class Symbol:
    """Information about a code symbol (class, function, etc.)"""
    name: str
    kind: str  # CLASS, FUNCTION, METHOD, MODULE
    file_path: str
    node_id: str
    is_exported: bool = False

class SimpleParser:
    """Simple regex-based parser for JavaScript/TypeScript files"""
    
    def __init__(self):
        # Regex patterns for detecting different code elements
        self.patterns = {
            # Match class declaration
            'class': re.compile(r'(?:export\s+)?class\s+(\w+)(?:\s+extends\s+(?:\w+|[\w.]+))?'),
            
            # Match function declaration
            'function': re.compile(r'(?:export\s+)?function\s+(\w+)\s*\('),
            
            # Match React functional component (PascalCase variable with arrow function)
            'component': re.compile(r'(?:export\s+)?(?:const|let|var)\s+([A-Z]\w+)\s*=\s*(?:\([^)]*\)|[^=]*)\s*=>\s*{'),
            
            # Match class component (extends React.Component or Component)
            'component_class': re.compile(r'(?:export\s+)?class\s+([A-Z]\w+)\s+extends\s+(?:React\.Component|Component)'),
            
            # Match import statement
            'import': re.compile(r'import\s+(?:{([^}]+)}|([^;{]+))\s+from\s+[\'"]([^\'"]+)[\'"]'),
            
            # Match default import
            'default_import': re.compile(r'import\s+(\w+)\s+from\s+[\'"]([^\'"]+)[\'"]'),
            
            # Match export statement
            'export': re.compile(r'export\s+(?:{([^}]+)}|default\s+(\w+)|(?:const|let|var|function|class)\s+(\w+))'),
            
            # Match method definition in a class
            'method': re.compile(r'(?:async\s+)?(\w+)\s*\([^)]*\)\s*{'),
        }
    
    def parse(self, content: str, file_path: str = "") -> Dict:
        """
        Parse JavaScript/TypeScript content using simple regex matching.
        Returns a dict with detected classes, functions, components, imports and exports.
        """
        try:
            # Basic AST structure
            ast = {
                "type": "Program",
                "classes": [],
                "functions": [],
                "components": [],
                "imports": [],
                "exports": [],
                "methods": defaultdict(list),
                "file_path": file_path
            }
            
            # Handle encoding issues
            if isinstance(content, bytes):
                try:
                    content = content.decode('utf-8-sig')
                except UnicodeDecodeError:
                    content = content.decode('utf-8', errors='replace')
            
            # Split content into lines for easier analysis
            lines = content.split('\n')
            
            # Track current class for method assignment
            current_class = None
            
            # Process each line
            for i, line in enumerate(lines):
                line = line.strip()
                
                # Skip empty lines and comments
                if not line or line.startswith('//') or line.startswith('/*') or line.startswith('*'):
                    continue
                
                # Check for classes
                class_match = self.patterns['class'].search(line)
                if class_match:
                    class_name = class_match.group(1)
                    is_exported = 'export' in line
                    is_component = class_name[0].isupper()  # Consider PascalCase as component
                    
                    # Save class info
                    ast["classes"].append({
                        "name": class_name,
                        "is_exported": is_exported,
                        "is_component": is_component,
                        "line": i
                    })
                    
                    # Track current class for method assignment
                    current_class = class_name
                    continue
                
                # Check for class components
                component_class_match = self.patterns['component_class'].search(line)
                if component_class_match:
                    component_name = component_class_match.group(1)
                    is_exported = 'export' in line
                    
                    # Save component info
                    ast["components"].append({
                        "name": component_name,
                        "type": "class",
                        "is_exported": is_exported,
                        "line": i
                    })
                    
                    # Track current class for method assignment
                    current_class = component_name
                    continue
                
                # Check for functional components
                component_match = self.patterns['component'].search(line)
                if component_match:
                    component_name = component_match.group(1)
                    is_exported = 'export' in line
                    
                    # Save component info
                    ast["components"].append({
                        "name": component_name,
                        "type": "functional",
                        "is_exported": is_exported,
                        "line": i
                    })
                    continue
                
                # Check for functions
                function_match = self.patterns['function'].search(line)
                if function_match:
                    function_name = function_match.group(1)
                    is_exported = 'export' in line
                    
                    # Skip if function name starts with uppercase (already considered as component)
                    if function_name[0].isupper() and any(c["name"] == function_name for c in ast["components"]):
                        continue
                    
                    # Save function info
                    ast["functions"].append({
                        "name": function_name,
                        "is_exported": is_exported,
                        "line": i
                    })
                    continue
                
                # Check for methods if we're in a class context
                if current_class:
                    method_match = self.patterns['method'].search(line)
                    if method_match:
                        method_name = method_match.group(1)
                        
                        # Skip constructor and React lifecycle methods
                        if method_name in ['constructor', 'render', 'componentDidMount', 
                                          'componentWillUnmount', 'shouldComponentUpdate']:
                            continue
                        
                        # Skip method names that start with underscore (private)
                        if method_name.startswith('_'):
                            continue
                            
                        # Save method info
                        ast["methods"][current_class].append({
                            "name": method_name,
                            "class": current_class,
                            "line": i
                        })
                        continue
                
                # Check for imports
                import_match = self.patterns['import'].search(line)
                if import_match:
                    # Extract symbols based on which group matched
                    symbols = []
                    if import_match.group(1):  # Named imports
                        symbols = [s.strip() for s in import_match.group(1).split(',')]
                    elif import_match.group(2):  # Namespace import
                        symbols = [import_match.group(2).strip()]
                    
                    module_path = import_match.group(3)
                    is_relative = module_path.startswith('./') or module_path.startswith('../')
                    
                    # Save import info
                    ast["imports"].append({
                        "symbols": symbols,
                        "module_path": module_path,
                        "is_relative": is_relative,
                        "is_default": False,
                        "line": i
                    })
                    continue
                
                # Check for default imports
                default_import_match = self.patterns['default_import'].search(line)
                if default_import_match:
                    symbol = default_import_match.group(1)
                    module_path = default_import_match.group(2)
                    is_relative = module_path.startswith('./') or module_path.startswith('../')
                    
                    # Save import info
                    ast["imports"].append({
                        "symbols": [symbol],
                        "module_path": module_path,
                        "is_relative": is_relative,
                        "is_default": True,
                        "line": i
                    })
                    continue
                
                # Check for exports
                export_match = self.patterns['export'].search(line)
                if export_match:
                    # Named exports
                    if export_match.group(1):
                        exports = [s.strip() for s in export_match.group(1).split(',')]
                        ast["exports"].extend(exports)
                    # Default export
                    elif export_match.group(2):
                        ast["exports"].append('default')
                    # Declaration export
                    elif export_match.group(3):
                        ast["exports"].append(export_match.group(3))
            
            return ast
            
        except Exception as e:
            logger.error(f"Error parsing content for {file_path}: {str(e)}")
            return {
                "type": "Program",
                "classes": [],
                "functions": [],
                "components": [],
                "imports": [],
                "exports": [],
                "methods": {},
                "file_path": file_path,
                "error": str(e)
            }

class JSCodebaseIndexer:
    def __init__(self, uri: str = "bolt://localhost:7687",
                 user: str = "neo4j",
                 password: str = "password",
                 project_root: Optional[str] = None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.project_root = project_root if project_root else ""
        self.parser = SimpleParser()

        # Tracking data structures
        self.symbol_table = {}  # Fully qualified name -> Symbol
        self.import_table = defaultdict(list)  # file_path -> [ImportInfo]
        self.export_table = defaultdict(set)  # module -> exported symbols

        # File extensions to process
        self.js_extensions = {'.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs'}
        self.config_extensions = {'.json', '.jsonc', '.yaml', '.yml'}

    def get_module_name(self, file_path: str) -> str:
        """Convert GitHub file path to module name."""
        # Remove leading slash if present
        if file_path.startswith('/'):
            file_path = file_path[1:]

        # Convert path to module notation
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
        
        # Ensure properties match the schema based on node label
        if label == 'MODULE':
            # Required properties for MODULE
            if 'name' not in properties:
                properties['name'] = ''
            if 'file_path' not in properties:
                properties['file_path'] = ''
            if 'code' not in properties:
                properties['code'] = ''
            if 'documentation' not in properties:
                properties['documentation'] = ''
                
        elif label == 'CLASS':
            # Required properties for CLASS
            if 'name' not in properties:
                properties['name'] = ''
            if 'file_path' not in properties:
                properties['file_path'] = ''
            if 'code' not in properties:
                properties['code'] = ''
                
        elif label == 'METHOD':
            # Required properties for METHOD
            if 'name' not in properties:
                properties['name'] = ''
            if 'class_id' not in properties:
                properties['class_id'] = ''
            if 'file_path' not in properties:
                properties['file_path'] = ''
            if 'signature' not in properties:
                properties['signature'] = ''
            if 'code' not in properties:
                properties['code'] = ''
                
        elif label == 'FUNCTION':
            # Required properties for FUNCTION
            if 'name' not in properties:
                properties['name'] = ''
            if 'file_path' not in properties:
                properties['file_path'] = ''
            if 'signature' not in properties:
                properties['signature'] = ''
            if 'code' not in properties:
                properties['code'] = ''
                
        elif label == 'REPOSITORY':
            # Required properties for REPOSITORY
            if 'name' not in properties:
                properties['name'] = ''
            if 'url' not in properties:
                properties['url'] = ''
            if 'branch' not in properties:
                properties['branch'] = ''
            if 'indexed_at' not in properties:
                properties['indexed_at'] = datetime.now().isoformat()
            if 'high-level documentation' not in properties:
                properties['high-level documentation'] = ''

        # Create the node with appropriate relationship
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
            result = session.run(query, {'props': properties})
            return node_id

    def process_js_file(self, content: str, github_path: str) -> None:
        """Process a JavaScript/TypeScript file."""
        try:
            # Parse the file content
            ast = self.parser.parse(content, github_path)
            
            # Create module node
            module_name = self.get_module_name(github_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': github_path,
                'code': content,
                'documentation': self._generate_module_documentation(ast, github_path),
                'language': 'javascript' if github_path.endswith(('.js', '.jsx', '.mjs', '.cjs')) else 'typescript'
            })

            # Track in symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
                node_id=module_id
            )
            
            # Process classes
            for class_info in ast["classes"]:
                class_name = class_info["name"]
                is_exported = class_info["is_exported"]
                
                # Find approximate code range for the class
                class_line = class_info["line"]
                class_code = self._extract_code_block(content, class_line)
                
                # Create class node
                class_id = self._create_node(
                    'CLASS',
                    {
                        'name': class_name,
                        'file_path': github_path,
                        'code': class_code,
                        'is_exported': is_exported,
                        'is_component': class_info.get("is_component", False)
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
                
                # Process methods for this class
                for method_info in ast["methods"].get(class_name, []):
                    method_name = method_info["name"]
                    
                    # Find approximate code range for the method
                    method_line = method_info["line"]
                    method_code = self._extract_code_block(content, method_line)
                    
                    # Create method node
                    self._create_node(
                        'METHOD',
                        {
                            'name': method_name,
                            'class_id': class_id,
                            'file_path': github_path,
                            'signature': '()',  # Simplified
                            'code': method_code
                        },
                        f"MATCH (c:CLASS {{id: '{class_id}'}})",
                        "(c)-[:HAS_METHOD]->(n)"
                    )
            
            # Process components (as CLASS nodes for consistency)
            for component_info in ast["components"]:
                component_name = component_info["name"]
                is_exported = component_info["is_exported"]
                
                # Skip if already processed as a class
                if any(c["name"] == component_name for c in ast["classes"]):
                    continue
                
                # Find approximate code range for the component
                component_line = component_info["line"]
                component_code = self._extract_code_block(content, component_line)
                
                # Create component node
                component_id = self._create_node(
                    'CLASS',  # Using CLASS for components
                    {
                        'name': component_name,
                        'file_path': github_path,
                        'code': component_code,
                        'is_exported': is_exported,
                        'is_component': True
                    },
                    f"MATCH (m:MODULE {{id: '{module_id}'}})",
                    "(m)-[:CONTAINS]->(n)"
                )
                
                # Add to symbol table
                self.symbol_table[f"{module_name}.{component_name}"] = Symbol(
                    name=component_name,
                    kind="CLASS",  # Using CLASS for component consistency
                    file_path=github_path,
                    node_id=component_id,
                    is_exported=is_exported
                )
            
            # Process functions
            for function_info in ast["functions"]:
                function_name = function_info["name"]
                is_exported = function_info["is_exported"]
                
                # Skip if already processed as a component or class
                if any(c["name"] == function_name for c in ast["components"]) or \
                   any(c["name"] == function_name for c in ast["classes"]):
                    continue
                
                # Find approximate code range for the function
                function_line = function_info["line"]
                function_code = self._extract_code_block(content, function_line)
                
                # Create function node
                function_id = self._create_node(
                    'FUNCTION',
                    {
                        'name': function_name,
                        'file_path': github_path,
                        'code': function_code,
                        'signature': '()',  # Simplified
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
            
            # Process imports
            for import_info in ast["imports"]:
                self.import_table[github_path].append(ImportInfo(
                    module_path=import_info["module_path"],
                    symbols=import_info["symbols"],
                    is_relative=import_info["is_relative"],
                    is_default=import_info["is_default"]
                ))
            
            # Process exports
            for export_name in ast["exports"]:
                self.export_table[module_name].add(export_name)

        except Exception as e:
            logger.warning(f"Error processing JS/TS file {github_path}: {str(e)}")
            # Create a basic module node even if processing fails
            try:
                module_name = self.get_module_name(github_path)
                module_id = self._create_node('MODULE', {
                    'name': module_name,
                    'file_path': github_path,
                    'code': content,
                    'documentation': f"This module encountered an error during processing: {str(e)}",
                    'language': 'javascript' if github_path.endswith(('.js', '.jsx', '.mjs', '.cjs')) else 'typescript'
                })
                
                self.symbol_table[module_name] = Symbol(
                    name=module_name,
                    kind="MODULE",
                    file_path=github_path,
                    node_id=module_id
                )
            except Exception as inner_e:
                logger.error(f"Failed to create module node for {github_path}: {str(inner_e)}")
    
    def _extract_code_block(self, content: str, start_line: int) -> str:
        """
        Extract a code block starting from a given line.
        Simple heuristic implementation.
        """
        lines = content.split('\n')
        if start_line >= len(lines):
            return "// Code extraction failed"
        
        result = [lines[start_line]]
        
        # Count braces to find the end of the block
        depth = 0
        for i in range(start_line, len(lines)):
            line = lines[i]
            
            # Count opening and closing braces
            depth += line.count('{') - line.count('}')
            
            if i > start_line:
                result.append(line)
            
            # End of block reached
            if depth <= 0 and i > start_line and ('}' in line or ';' in line):
                break
            
            # Safety limit
            if len(result) > 100:
                result.append('// ... truncated')
                break
        
        return '\n'.join(result)
    
    def _generate_module_documentation(self, ast, file_path):
        """Generate documentation for a module."""
        try:
            # Get file type
            is_typescript = file_path.endswith(('.ts', '.tsx'))
            is_react = file_path.endswith(('.jsx', '.tsx')) or 'react' in file_path.lower()
            
            # Build documentation
            doc_parts = []
            
            # File type description
            if is_react:
                if is_typescript:
                    doc_parts.append("TypeScript React module.")
                else:
                    doc_parts.append("JavaScript React module.")
            else:
                if is_typescript:
                    doc_parts.append("TypeScript module.")
                else:
                    doc_parts.append("JavaScript module.")
            
            # Component information
            components = ast["components"]
            if components:
                component_names = [comp["name"] for comp in components]
                if len(component_names) == 1:
                    doc_parts.append(f"Contains React component: {component_names[0]}.")
                elif len(component_names) > 1:
                    doc_parts.append(f"Contains multiple React components: {', '.join(component_names)}.")
            
            # Class information
            classes = ast["classes"]
            if classes and not components:  # Only add if not already covered by components
                class_names = [cls["name"] for cls in classes 
                              if not any(comp["name"] == cls["name"] for comp in components)]
                if class_names:
                    if len(class_names) == 1:
                        doc_parts.append(f"Contains class: {class_names[0]}.")
                    else:
                        doc_parts.append(f"Contains classes: {', '.join(class_names)}.")
            
            # Function information
            functions = ast["functions"]
            if functions:
                function_names = [func["name"] for func in functions 
                                if not any(comp["name"] == func["name"] for comp in components)]
                if function_names:
                    if len(function_names) == 1:
                        doc_parts.append(f"Contains function: {function_names[0]}.")
                    else:
                        doc_parts.append(f"Contains functions: {', '.join(function_names)}.")
            
            return " ".join(doc_parts)
        except Exception as e:
            logger.debug(f"Error generating module documentation: {str(e)}")
            return "JavaScript/TypeScript module."  # Fallback
    
    def process_config_file(self, content: str, github_path: str) -> None:
        """Process configuration files."""
        try:
            module_name = self.get_module_name(github_path)
            file_ext = Path(github_path).suffix.lower()
            file_name = Path(github_path).name
            
            # Generate documentation based on file type
            if file_name == 'package.json':
                documentation = "NPM package configuration file."
            elif file_name in ('tsconfig.json', 'jsconfig.json'):
                documentation = "TypeScript/JavaScript compiler configuration."
            else:
                documentation = f"Configuration file ({file_ext})."
            
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': github_path,
                'code': content,
                'documentation': documentation,
                'language': file_ext.lstrip('.')
            })

            # Add to symbol table
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=github_path,
                node_id=module_id
            )

        except Exception as e:
            logger.warning(f"Error processing config file {github_path}: {str(e)}")

    def create_relationships(self):
        """Create REEXPORTS and DEPENDS_ON relationships in batches."""
        with self.driver.session() as session:
            # Process exports in batches
            self._create_reexport_relationships(session)
            
            # Process imports to create DEPENDS_ON relationships
            self._create_dependency_relationships(session)
    
    def _create_reexport_relationships(self, session, batch_size=50):
        """Create REEXPORTS relationships."""
        reexport_relationships = []
        
        # Collect all relationships to create
        for module, exported_symbols in self.export_table.items():
            module_symbol = self.symbol_table.get(module)
            if not module_symbol:
                continue

            for symbol_name in exported_symbols:
                # Skip wildcard exports
                if symbol_name == '*':
                    continue
                    
                # For default exports, try to find the actual symbol
                if symbol_name == 'default':
                    # Look for exported symbols in this module
                    for full_name, symbol in self.symbol_table.items():
                        if full_name.startswith(f"{module}.") and symbol.is_exported:
                            reexport_relationships.append({
                                'module_id': module_symbol.node_id,
                                'symbol_id': symbol.node_id
                            })
                else:
                    # Find the symbol with this name
                    symbol_to_reexport = self.symbol_table.get(f"{module}.{symbol_name}")
                    if symbol_to_reexport:
                        reexport_relationships.append({
                            'module_id': module_symbol.node_id,
                            'symbol_id': symbol_to_reexport.node_id
                        })
        
        # Process in batches
        for i in range(0, len(reexport_relationships), batch_size):
            batch = reexport_relationships[i:i+batch_size]
            try:
                # Create batch of REEXPORTS relationships
                batch_query = """
                UNWIND $relationships AS rel
                MATCH (m:MODULE {id: rel.module_id})
                MATCH (s {id: rel.symbol_id})
                WHERE s:CLASS OR s:FUNCTION OR s:METHOD
                MERGE (m)-[:REEXPORTS]->(s)
                """
                session.run(batch_query, {'relationships': batch})
                
                logger.info(f"Created batch of {len(batch)} REEXPORTS relationships")
            except Exception as e:
                logger.warning(f"Error creating batch of REEXPORTS relationships: {str(e)}")
    
    def _create_dependency_relationships(self, session, batch_size=100):
        """Create DEPENDS_ON relationships."""
        dependency_relationships = []
        
        # Collect all dependency relationships to create
        for file_path, imports in self.import_table.items():
            # Get the module symbol for this file
            module_name = self.get_module_name(file_path)
            source_module = self.symbol_table.get(module_name)
            if not source_module:
                continue

            for import_info in imports:
                try:
                    # Only process relative imports within the project
                    if import_info.is_relative:
                        # Resolve the import path
                        resolved_path = self.resolve_relative_import(import_info, file_path)
                        target_module_name = self.get_module_name(resolved_path)
                        target_module = self.symbol_table.get(target_module_name)

                        if target_module:
                            dependency_relationships.append({
                                'source_id': source_module.node_id,
                                'target_id': target_module.node_id
                            })
                except Exception as e:
                    logger.debug(f"Error resolving import {file_path} -> {import_info.module_path}: {str(e)}")
        
        # Process in batches
        for i in range(0, len(dependency_relationships), batch_size):
            batch = dependency_relationships[i:i+batch_size]
            try:
                # Create batch of DEPENDS_ON relationships
                batch_query = """
                UNWIND $dependencies AS dep
                MATCH (source:MODULE {id: dep.source_id})
                MATCH (target:MODULE {id: dep.target_id})
                MERGE (source)-[:DEPENDS_ON]->(target)
                """
                session.run(batch_query, {'dependencies': batch})
                
                logger.info(f"Created batch of {len(batch)} DEPENDS_ON relationships")
            except Exception as e:
                logger.warning(f"Error creating batch of DEPENDS_ON relationships: {str(e)}")

    def close(self):
        """Close the Neo4j driver."""
        try:
            if self.driver:
                self.driver.close()
        except Exception as e:
            logger.error(f"Error closing connections: {str(e)}")


class GitHubRepoProcessor:
    """Process GitHub repositories to create a knowledge graph."""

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
        """Process the GitHub repository and create a knowledge graph."""
        start_time = datetime.now()
        logger.info(f"Starting knowledge graph generation for {self.github_repo}")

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

            # Create relationships
            self.indexer.create_relationships()

            # Add repository metadata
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
        """Process all contents of the repository."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        logger.info(f"Collecting files from repository: {self.github_repo}")
        
        # First collect all files
        all_files = []
        self._collect_files_to_process(repo, "", all_files)
        
        # Then process files in parallel
        logger.info(f"Processing {len(all_files)} files...")
        
        # Process in batches to avoid GitHub API rate limits
        batch_size = 50
        max_workers = min(10, len(all_files))
        
        for i in range(0, len(all_files), batch_size):
            batch = all_files[i:i+batch_size]
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_file = {
                    executor.submit(self._process_file, repo, file): file 
                    for file in batch
                }
                
                # Process as they complete
                for future in as_completed(future_to_file):
                    file = future_to_file[future]
                    try:
                        future.result()
                    except Exception as e:
                        logger.error(f"Error processing file {file.path}: {str(e)}")
            
            logger.info(f"Processed {min(i+batch_size, len(all_files))}/{len(all_files)} files")

    def _collect_files_to_process(self, repo, path, all_files):
        """Recursively collect files to process from repository."""
        try:
            contents = repo.get_contents(path, ref=self.branch)

            # If we got a single file instead of a list, wrap it in a list
            if not isinstance(contents, list):
                contents = [contents]

            for content in contents:
                if content.type == "dir":
                    # Skip node_modules and other common directories to exclude
                    if content.name in ['node_modules', '.git', 'dist', 'build', 'out', '.next', '.nuxt']:
                        logger.info(f"Skipping directory: {content.path}")
                        continue

                    # Collect files from subdirectory
                    self._collect_files_to_process(repo, content.path, all_files)

                elif content.type == "file":
                    # Skip very large files
                    if content.size > 1 * 1024 * 1024:  # 1MB
                        logger.info(f"Skipping large file: {content.path} ({content.size} bytes)")
                        continue

                    # Only process JS/TS and config files
                    file_extension = os.path.splitext(content.name)[1].lower()
                    if file_extension in self.indexer.js_extensions or file_extension in self.indexer.config_extensions:
                        all_files.append(content)
                    
        except GithubException as e:
            logger.error(f"GitHub API error scanning directory {path}: {str(e)}")
        except Exception as e:
            logger.error(f"Error scanning directory {path}: {str(e)}")

    def _process_file(self, repo, content_file):
        """Process a single file from the repository."""
        file_path = content_file.path
        file_extension = os.path.splitext(file_path)[1].lower()

        try:
            # Skip common excluded files
            if (
                '.git/' in file_path or 
                'node_modules/' in file_path or
                'dist/' in file_path or
                'build/' in file_path
            ):
                logger.debug(f"Skipping excluded file: {file_path}")
                return
            
            # Get file content with better error handling
            try:
                # Download raw content
                raw_content = content_file.decoded_content
                
                # Try to decode the content
                try:
                    # First try with UTF-8 with BOM
                    file_content = raw_content.decode('utf-8-sig') 
                except UnicodeDecodeError:
                    # Fallback to regular UTF-8
                    try:
                        file_content = raw_content.decode('utf-8')
                    except UnicodeDecodeError:
                        # Last resort: replace invalid characters
                        file_content = raw_content.decode('utf-8', errors='replace')
                        logger.warning(f"Replaced invalid characters in {file_path}")
            except Exception as decode_err:
                logger.info(f"Skipping file due to decoding issues: {file_path}: {str(decode_err)}")
                return

            # Process based on file type
            if file_extension in self.indexer.js_extensions:
                self.indexer.process_js_file(file_content, file_path)
            elif file_extension in self.indexer.config_extensions:
                self.indexer.process_config_file(file_content, file_path)

        except Exception as e:
            logger.error(f"Error processing file {file_path}: {str(e)}")

    def _add_repo_metadata(self):
        """Add repository metadata to the graph with correct schema properties."""
        try:
            # Connect to Neo4j
            with self.indexer.driver.session() as session:
                # Add repository node with schema-compliant properties
                repo_id = str(uuid.uuid4())
                properties = {
                    'id': repo_id,
                    'name': self.github_repo,
                    'url': f"https://github.com/{self.github_repo}",
                    'branch': self.branch,
                    'indexed_at': datetime.now().isoformat(),
                    'high-level documentation': self._generate_repo_documentation(),
                    'file_count': 0,  # Will be updated in stats
                    'last_updated': self.repo_metadata.get('updated_at'),
                    'created_at': self.repo_metadata.get('created_at'),
                    'language': self.repo_metadata.get('language', '')
                }

                # Add additional metadata
                if 'forks_count' in self.repo_metadata:
                    properties['forks'] = self.repo_metadata.get('forks_count')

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

                # Update file count
                update_stats_query = """
                MATCH (r:REPOSITORY {id: $repo_id})-[:CONTAINS]->(m:MODULE)
                WITH r, count(m) as file_count
                SET r.file_count = file_count
                """
                session.run(update_stats_query, {'repo_id': repo_id})

        except Exception as e:
            logger.error(f"Error adding repository metadata: {e}")
            
    def _generate_repo_documentation(self):
        """Generate high-level documentation for the repository."""
        try:
            doc_parts = []
            
            # Basic repository information
            if self.repo_metadata.get('description'):
                doc_parts.append(self.repo_metadata.get('description'))
                
            # Language information
            if self.repo_metadata.get('language'):
                doc_parts.append(f"Primary language: {self.repo_metadata.get('language')}.")
                
            # Repository statistics
            stats = []
            if self.repo_metadata.get('stars'):
                stats.append(f"{self.repo_metadata.get('stars')} stars")
            if self.repo_metadata.get('forks'):
                stats.append(f"{self.repo_metadata.get('forks')} forks")
                
            if stats:
                doc_parts.append(f"Repository statistics: {', '.join(stats)}.")
                
            # Add creation date
            if self.repo_metadata.get('created_at'):
                created_date = self.repo_metadata.get('created_at').split('T')[0]
                doc_parts.append(f"Created on {created_date}.")
                
            # Combine all documentation parts
            documentation = " ".join(doc_parts)
            
            # If we couldn't generate any documentation, provide a generic message
            if not documentation:
                documentation = f"Repository: {self.github_repo}"
                
            return documentation
            
        except Exception as e:
            logger.error(f"Error generating repository documentation: {str(e)}")
            return f"Repository: {self.github_repo}"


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
        processor = GitHubRepoProcessor(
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

    parser = argparse.ArgumentParser(description='Process a JavaScript/TypeScript GitHub repository into a Neo4j knowledge graph.')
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
    processor = GitHubRepoProcessor(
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