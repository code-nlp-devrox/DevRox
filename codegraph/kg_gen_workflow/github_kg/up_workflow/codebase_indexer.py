import os
import ast
import json
import logging
import uuid
from pathlib import Path
from typing import Dict, Set, Optional, List, Any
from collections import defaultdict
from dataclasses import dataclass

from neo4j import GraphDatabase

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

@dataclass
class ImportInfo:
    """Information about an import statement in Python."""
    module_path: str
    symbols: List[str]
    is_relative: bool
    level: int = 0


@dataclass
class Symbol:
    """Represents a code symbol (module, class, function, etc.)."""
    name: str
    kind: str  # MODULE, CLASS, FUNCTION, METHOD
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
    """
    Indexes a codebase by parsing Python files and building a knowledge graph
    in Neo4j that represents the code structure.
    """
    
    def __init__(self, uri: str = "bolt://localhost:7687",
                 user: str = "neo4j",
                 password: str = "password",
                 project_root: Optional[str] = None):
        """
        Initialize the CodebaseIndexer.
        
        Args:
            uri: Neo4j URI
            user: Neo4j username
            password: Neo4j password
            project_root: Root path of the project
        """
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.project_root = project_root if project_root else ""

        # Phase 1 tracking
        self.symbol_table: Dict[str, Symbol] = {}  # Fully qualified name -> Symbol
        self.import_table: Dict[str, List[ImportInfo]] = defaultdict(list)  # file_path -> [ImportInfo]
        self.reexport_table: Dict[str, Set[str]] = defaultdict(set)  # module -> reexported symbols

    def get_module_name(self, file_path: str) -> str:
        """
        Convert file path to module name.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Module name in dot notation
        """
        # Remove leading slash if present
        if file_path.startswith('/'):
            file_path = file_path[1:]

        # Convert path to module notation
        module_path = str(Path(file_path).with_suffix(''))
        return module_path.replace('/', '.')

    def resolve_relative_import(self, import_info: ImportInfo, current_module: str) -> str:
        """
        Resolve relative import to absolute import path.
        
        Args:
            import_info: Import information
            current_module: Current module name
            
        Returns:
            Resolved absolute import path
        """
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
        """
        Extract function signature from AST node.
        
        Args:
            node: AST function definition node
            
        Returns:
            Function signature as string
        """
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

    def _create_node(self, label: str, properties: Dict[str, Any], parent_match: Optional[str] = None,
                     relationship: Optional[str] = None) -> str:
        """
        Create a node in Neo4j with optional relationship to a parent node.
        
        Args:
            label: Node label
            properties: Node properties
            parent_match: Cypher match clause for parent node (optional)
            relationship: Relationship to create from parent to new node (optional)
            
        Returns:
            ID of the created node
        """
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

    def process_python_file(self, content: str, file_path: str) -> None:
        """
        Process a Python file content and update the knowledge graph.
        
        Args:
            content: File content
            file_path: Path to the file
        """
        try:
            # Parse the content
            tree = ast.parse(content)
            transformer = ParentNodeVisitor()
            transformer.visit(tree)

            # Create module node
            module_name = self.get_module_name(file_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': file_path,
                'code': content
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
                    self._process_import_from(node, file_path, module_name)
                elif isinstance(node, ast.ClassDef):
                    self._process_class_def(node, content, file_path, module_name, module_id)
                elif isinstance(node, ast.FunctionDef):
                    self._process_function_def(node, content, file_path, module_name, module_id, class_defs)

            logger.info(f"Successfully processed Python file: {file_path}")

        except SyntaxError as e:
            logger.warning(f"Syntax error in {file_path}: {str(e)}. Skipping file.")
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {str(e)}", exc_info=True)

    def _process_import_from(self, node: ast.ImportFrom, file_path: str, module_name: str) -> None:
        """Process an import from statement."""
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

    def _process_class_def(self, node: ast.ClassDef, content: str, file_path: str, 
                          module_name: str, module_id: str) -> None:
        """Process a class definition."""
        # Get class source code
        class_code = ast.get_source_segment(content, node)
        if class_code and len(class_code) > 50000:  # Limit very large class definitions
            class_code = class_code[:50000] + "... [truncated]"

        class_id = self._create_node(
            'CLASS',
            {
                'name': node.name,
                'file_path': file_path,
                'code': class_code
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
                method_code = ast.get_source_segment(content, child)
                if method_code and len(method_code) > 20000:
                    method_code = method_code[:20000] + "... [truncated]"

                self._create_node(
                    'METHOD',
                    {
                        'name': child.name,
                        'file_path': file_path,
                        'code': method_code,
                        'signature': self.get_function_signature(child),
                        'class_id': class_id
                    },
                    f"MATCH (c:CLASS {{id: '{class_id}'}})",
                    "(c)-[:HAS_METHOD]->(n)"
                )

    def _process_function_def(self, node: ast.FunctionDef, content: str, file_path: str,
                             module_name: str, module_id: str, class_defs: Dict) -> None:
        """Process a function definition."""
        # Check if this is a standalone function (not a method)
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
                    'file_path': file_path,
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
                file_path=file_path,
                node_id=function_id
            )

    def extract_ipynb_code(self, content: str) -> str:
        """
        Extract and concatenate code cells from notebook content.
        
        Args:
            content: Notebook content as JSON string
            
        Returns:
            Concatenated code from all code cells
        """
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

    def process_non_python_file(self, content: str, file_path: str) -> None:
        """
        Process a non-Python file and update the knowledge graph.
        
        Args:
            content: File content
            file_path: Path to the file
        """
        try:
            ext = Path(file_path).suffix.lower()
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

            module_name = self.get_module_name(file_path)
            module_id = self._create_node('MODULE', {
                'name': module_name,
                'file_path': file_path,
                'code': processed_content,
                'documentation': documentation
            })

            # Add to symbol table for possible cross-referencing later
            self.symbol_table[module_name] = Symbol(
                name=module_name,
                kind="MODULE",
                file_path=file_path,
                node_id=module_id
            )

            logger.info(f"Successfully processed non-Python file: {file_path}")

        except Exception as e:
            logger.error(f"Error processing non-Python file {file_path}: {str(e)}", exc_info=True)

    def phase2_complete_edges(self):
        """
        Phase 2: Create REEXPORTS edges and DEPENDS_ON edges.
        
        This should be called after all files have been processed to establish 
        relationships between modules based on imports.
        """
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

        logger.info("Completed Phase 2: Created REEXPORTS and DEPENDS_ON edges")

    def find_node_by_path(self, file_path: str):
        """
        Find a node in the knowledge graph by file path.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Node ID if found, None otherwise
        """
        try:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (m:MODULE {file_path: $file_path})
                    RETURN id(m) as neo4j_id, m.id as node_id
                """, {"file_path": file_path})
                
                record = result.single()
                if record:
                    return record["node_id"], record["neo4j_id"]
                return None, None
        except Exception as e:
            logger.error(f"Error finding node by path {file_path}: {str(e)}")
            return None, None

    def delete_node_by_path(self, file_path: str):
        """
        Delete a node and its children from the knowledge graph.
        
        Args:
            file_path: Path to the file
        
        Returns:
            True if successful, False otherwise
        """
        try:
            with self.driver.session() as session:
                # Delete module and its directly contained nodes
                session.run("""
                    MATCH (m:MODULE {file_path: $file_path})
                    OPTIONAL MATCH (m)-[:CONTAINS]->(n)
                    DETACH DELETE m, n
                """, {"file_path": file_path})
                
                # Delete any classes and methods from this file
                session.run("""
                    MATCH (c:CLASS {file_path: $file_path})-[:HAS_METHOD]->(method)
                    DETACH DELETE c, method
                """, {"file_path": file_path})
                
                # Delete any remaining functions or methods from this file
                session.run("""
                    MATCH (n)
                    WHERE n.file_path = $file_path
                    DETACH DELETE n
                """, {"file_path": file_path})
                
                # Clean up symbol table
                module_name = self.get_module_name(file_path)
                prefix = module_name + "."
                
                # Remove this module and any symbols defined in it
                if module_name in self.symbol_table:
                    del self.symbol_table[module_name]
                
                # Remove any symbols within this module
                keys_to_delete = [k for k in self.symbol_table if k.startswith(prefix)]
                for key in keys_to_delete:
                    del self.symbol_table[key]
                
                return True
        except Exception as e:
            logger.error(f"Error deleting node by path {file_path}: {str(e)}")
            return False

    def get_topological_order(self):
        """
        Get the modules in topological order based on dependencies.
        
        Returns:
            List of layers, where each layer is a list of module file paths
        """
        with self.driver.session() as session:
            # Find all modules that have no incoming DEPENDS_ON relationships
            result = session.run("""
                MATCH (m:MODULE)
                WHERE NOT EXISTS((m)<-[:DEPENDS_ON]-())
                RETURN m.file_path as file_path, m.id as node_id
            """)
            
            # First layer are modules with no dependencies
            layers = [[{"file_path": record["file_path"], "node_id": record["node_id"]} 
                      for record in result]]
            
            # Track processed modules
            processed = set(item["node_id"] for item in layers[0])
            
            # Continue until all modules are processed
            while True:
                # Find modules whose dependencies are all satisfied
                result = session.run("""
                    MATCH (m:MODULE)<-[:DEPENDS_ON]-(dependent:MODULE)
                    WHERE NOT dependent.id IN $processed
                    WITH dependent, COUNT(m) as dependency_count
                    MATCH (dependent)<-[:DEPENDS_ON]-(d)
                    WITH dependent, COUNT(d) as total_dependencies, dependency_count
                    WHERE dependency_count = total_dependencies
                    RETURN dependent.file_path as file_path, dependent.id as node_id
                """, {"processed": list(processed)})
                
                next_layer = [{"file_path": record["file_path"], "node_id": record["node_id"]} 
                             for record in result]
                
                if not next_layer:
                    break
                    
                layers.append(next_layer)
                processed.update(item["node_id"] for item in next_layer)
            
            return layers

    def close(self):
        """Close the Neo4j driver."""
        try:
            if self.driver:
                self.driver.close()
        except Exception as e:
            logger.error(f"Error closing Neo4j connection: {str(e)}")


# For local testing
if __name__ == "__main__":
    import sys
    
    # Configure basic logging
    logging.basicConfig(level=logging.INFO)
    
    if len(sys.argv) < 2:
        print("Usage: python codebase_indexer.py <file_path>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    
    # Initialize indexer
    indexer = CodebaseIndexer()
    
    try:
        # Read file
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Process file based on extension
        if file_path.endswith('.py'):
            print(f"Processing Python file: {file_path}")
            indexer.process_python_file(content, file_path)
        else:
            print(f"Processing non-Python file: {file_path}")
            indexer.process_non_python_file(content, file_path)
        
        # Complete edges
        indexer.phase2_complete_edges()
        
        print("Successfully processed file!")
    
    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        # Close Neo4j connection
        indexer.close()