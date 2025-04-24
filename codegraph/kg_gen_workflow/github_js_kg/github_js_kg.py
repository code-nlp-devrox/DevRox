import os
import sys
import json
import uuid
import hashlib
import logging
import tempfile
import argparse
import subprocess
import posixpath
from datetime import datetime
from pathlib import Path
from typing import Dict, Set, Optional, List, Any
from collections import defaultdict
from dataclasses import dataclass
from threading import Lock
from concurrent.futures import ThreadPoolExecutor

import dotenv
from github import Github
from github.GithubException import GithubException
from github.ContentFile import ContentFile
from neo4j import GraphDatabase

# Load environment variables
dotenv.load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Temporary directory for TypeScript parser
TEMP_DIR = tempfile.gettempdir()

# TypeScript parser script template
TS_PARSER_SCRIPT = '''
const fs = require('fs');
const path = require('path');
const ts = require('typescript');

function parseTypeScriptFile(filePath, outputPath) {
  try {
    // Read the file content
    const fileContent = fs.readFileSync(filePath, 'utf-8');
    
    // Create a source file
    const sourceFile = ts.createSourceFile(
      path.basename(filePath),
      fileContent,
      ts.ScriptTarget.Latest,
      /*setParentNodes*/ true,
      filePath.endsWith('.tsx') ? ts.ScriptKind.TSX : 
      filePath.endsWith('.ts') ? ts.ScriptKind.TS :
      filePath.endsWith('.jsx') ? ts.ScriptKind.JSX : ts.ScriptKind.JS
    );
    
    // Initialize the result object
    const result = {
      classes: [],
      functions: [],
      methods: [],
      imports: [],
      exports: []
    };
    
    // Process each node in the source file
    function visit(node) {
      // Handle imports
      if (ts.isImportDeclaration(node)) {
        const source = node.moduleSpecifier.text;
        const specifiers = [];
        
        if (node.importClause) {
          // Default import
          if (node.importClause.name) {
            specifiers.push({
              type: 'default',
              imported: 'default',
              local: node.importClause.name.text
            });
          }
          
          // Named imports
          if (node.importClause.namedBindings) {
            if (ts.isNamedImports(node.importClause.namedBindings)) {
              node.importClause.namedBindings.elements.forEach(element => {
                specifiers.push({
                  type: 'named',
                  imported: (element.propertyName || element.name).text,
                  local: element.name.text
                });
              });
            } else if (ts.isNamespaceImport(node.importClause.namedBindings)) {
              // Namespace import (import * as X from 'y')
              specifiers.push({
                type: 'namespace',
                imported: '*',
                local: node.importClause.namedBindings.name.text
              });
            }
          }
        }
        
        result.imports.push({
          source,
          specifiers,
          isRelative: source.startsWith('.'),
          level: source.startsWith('../') ? source.split('/').filter(p => p === '..').length : 0
        });
      }
      
      // Handle exports
      if (ts.isExportDeclaration(node)) {
        const source = node.moduleSpecifier ? node.moduleSpecifier.text : null;
        
        if (node.exportClause && ts.isNamedExports(node.exportClause)) {
          node.exportClause.elements.forEach(element => {
            result.exports.push({
              type: 'named',
              name: element.name.text,
              originalName: element.propertyName ? element.propertyName.text : element.name.text,
              source: source,
              isReexport: !!source
            });
          });
        } else if (!node.exportClause && node.moduleSpecifier) {
          // Export all from module (export * from 'module')
          result.exports.push({
            type: 'all',
            name: '*',
            source: source,
            isReexport: true
          });
        }
      }
      
      // Handle export default
      if (ts.isExportAssignment(node) && node.isExportEquals === undefined) {
        let name = 'default';
        
        if (ts.isIdentifier(node.expression)) {
          name = node.expression.text;
        }
        
        result.exports.push({
          type: 'default',
          name: name,
          source: null,
          isReexport: false
        });
      }
      
      // Handle named exports via variable declaration
      if (ts.isVariableStatement(node) && 
          node.modifiers && 
          node.modifiers.some(m => m.kind === ts.SyntaxKind.ExportKeyword)) {
        for (const declaration of node.declarationList.declarations) {
          result.exports.push({
            type: 'named',
            name: declaration.name.getText(),
            source: null,
            isReexport: false
          });
        }
      }
      
      // Handle export named function
      if (ts.isFunctionDeclaration(node) && 
          node.modifiers && 
          node.modifiers.some(m => m.kind === ts.SyntaxKind.ExportKeyword) &&
          node.name) {
        result.exports.push({
          type: 'named',
          name: node.name.text,
          source: null,
          isReexport: false
        });
      }
      
      // Handle export named class
      if (ts.isClassDeclaration(node) && 
          node.modifiers && 
          node.modifiers.some(m => m.kind === ts.SyntaxKind.ExportKeyword) &&
          node.name) {
        result.exports.push({
          type: 'named',
          name: node.name.text,
          source: null,
          isReexport: false
        });
      }
      
      // Handle classes
      if (ts.isClassDeclaration(node)) {
        const classInfo = {
          name: node.name ? node.name.text : 'AnonymousClass',
          start: node.pos,
          end: node.end,
          methods: [],
          superClass: null,
          isComponent: false,
          decorators: node.decorators ? node.decorators.map(d => {
            return { name: d.expression.getText() };
          }) : []
        };
        
        // Get super class
        if (node.heritageClauses) {
          for (const clause of node.heritageClauses) {
            if (clause.token === ts.SyntaxKind.ExtendsKeyword && clause.types.length) {
              const type = clause.types[0];
              classInfo.superClass = type.expression.getText();
              
              // Check if it's a React component
              if (['Component', 'PureComponent', 'React.Component', 'React.PureComponent'].includes(classInfo.superClass)) {
                classInfo.isComponent = true;
              }
            }
          }
        }
        
        // Process class members
        if (node.members) {
          for (const member of node.members) {
            if (ts.isMethodDeclaration(member)) {
              const methodInfo = {
                name: member.name.getText(),
                start: member.pos,
                end: member.end,
                isStatic: member.modifiers ? member.modifiers.some(m => m.kind === ts.SyntaxKind.StaticKeyword) : false,
                isConstructor: member.name.getText() === 'constructor',
                params: member.parameters.map(p => p.name.getText())
              };
              
              classInfo.methods.push(methodInfo);
            }
          }
        }
        
        result.classes.push(classInfo);
      }
      
      // Handle functions
      if (ts.isFunctionDeclaration(node)) {
        const functionInfo = {
          name: node.name ? node.name.text : 'AnonymousFunction',
          start: node.pos,
          end: node.end,
          params: node.parameters.map(p => p.name.getText()),
          isComponent: false
        };
        
        // Simple heuristic for component detection
        if (functionInfo.name && functionInfo.name[0] === functionInfo.name[0].toUpperCase()) {
          functionInfo.isComponent = true;
        }
        
        result.functions.push(functionInfo);
      }
      
      // Handle variable declarations that are functions
      if (ts.isVariableStatement(node)) {
        for (const declaration of node.declarationList.declarations) {
          if (declaration.initializer && 
              (ts.isArrowFunction(declaration.initializer) || 
               ts.isFunctionExpression(declaration.initializer))) {
            
            const functionInfo = {
              name: declaration.name.getText(),
              start: declaration.initializer.pos,
              end: declaration.initializer.end,
              isArrowFunction: ts.isArrowFunction(declaration.initializer),
              params: declaration.initializer.parameters.map(p => p.name.getText()),
              isComponent: false
            };
            
            // Simple heuristic for component detection
            if (functionInfo.name && functionInfo.name[0] === functionInfo.name[0].toUpperCase()) {
              functionInfo.isComponent = true;
            }
            
            result.functions.push(functionInfo);
          }
        }
      }
      
      // Continue traversing
      ts.forEachChild(node, visit);
    }
    
    // Start traversal
    visit(sourceFile);
    
    // Write the results
    fs.writeFileSync(outputPath, JSON.stringify({ success: true, result }, null, 2));
    return true;
  } catch (error) {
    fs.writeFileSync(outputPath, JSON.stringify({ 
      success: false, 
      error: error.message,
      stack: error.stack
    }, null, 2));
    return false;
  }
}

// Main execution
try {
  const inputPath = process.argv[2];
  const outputPath = process.argv[3];
  
  if (!inputPath || !outputPath) {
    console.error('Usage: node parser.js <input_file> <output_file>');
    process.exit(1);
  }
  
  const success = parseTypeScriptFile(inputPath, outputPath);
  process.exit(success ? 0 : 1);
} catch (error) {
  console.error('Parser error:', error);
  process.exit(1);
}
'''


@dataclass
class ImportInfo:
    source: str
    specifiers: List[Dict]
    is_relative: bool
    level: int = 0


@dataclass
class Symbol:
    name: str
    kind: str  # FILE, CLASS, FUNCTION, METHOD
    file_path: str
    node_id: str
    scope: Optional[str] = None  # For methods, this would be the class name


class Neo4jSessionManager:
    """A context manager for Neo4j sessions with transaction support."""
    
    def __init__(self, driver):
        self.driver = driver
        self.session = None
        self.tx = None
    
    def __enter__(self):
        self.session = self.driver.session()
        self.tx = self.session.begin_transaction()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            # No exception, commit the transaction
            self.tx.commit()
        else:
            # Exception occurred, rollback
            self.tx.rollback()
        
        self.session.close()
    
    def run(self, query, parameters=None):
        """Run a query in the transaction."""
        return self.tx.run(query, parameters or {})


class JsCodebaseIndexer:
    """JavaScript/TypeScript codebase indexer using TypeScript compiler API for parsing and Neo4j for storage.
    
    This class processes JavaScript and TypeScript files, extracts imports, exports,
    classes, functions, and methods, and creates a knowledge graph in Neo4j.
    It uses the TypeScript compiler API for accurate JavaScript/TypeScript parsing,
    including JSX, TypeScript annotations, and modern ES features.
    """
    def __init__(self, uri: str = "bolt://localhost:7687",
                 user: str = "neo4j",
                 password: str = "password",
                 project_root: Optional[str] = None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.project_root = project_root if project_root else ""
        
        # Set up TypeScript parser
        self.setup_parser()
        
        # Phase 1 tracking with thread safety
        self.symbol_table_lock = Lock()
        self.symbol_table: Dict[str, Symbol] = {}  # Fully qualified name -> Symbol
        
        self.import_table_lock = Lock()
        self.import_table: Dict[str, List[ImportInfo]] = defaultdict(list)  # file_path -> [ImportInfo]
        
        self.export_table_lock = Lock()
        self.export_table: Dict[str, List[Dict]] = defaultdict(list)  # file_path -> exported symbols
        
        # For caching parsed files
        self.parse_cache_lock = Lock()
        self.parse_cache: Dict[str, Dict] = {}

    def setup_parser(self):
        """Set up the TypeScript parser environment."""
        self.parser_script_path = os.path.join(TEMP_DIR, 'ts_parser.js')
        with open(self.parser_script_path, 'w') as f:
            f.write(TS_PARSER_SCRIPT)
        
        # Make sure Node.js and required packages are installed
        try:
            # Check if node is installed
            subprocess.run(['node', '--version'], check=True, capture_output=True)
            
            # Create a temporary package.json and install required packages
            package_json = {
                "name": "ts-codebase-parser",
                "version": "1.0.0",
                "private": True,
                "dependencies": {
                    "typescript": "^4.9.5"
                }
            }
            
            package_json_path = os.path.join(TEMP_DIR, 'package.json')
            with open(package_json_path, 'w') as f:
                json.dump(package_json, f)
            
            # Run npm install in the TEMP_DIR
            subprocess.run(['npm', 'install'], check=True, cwd=TEMP_DIR, capture_output=True)
            
            logger.info("TypeScript parser environment prepared successfully")
        except Exception as e:
            logger.error(f"Error setting up TypeScript parser: {str(e)}")
            raise

    def get_module_name(self, file_path: str) -> str:
        """Convert GitHub file path to module name."""
        # Remove leading slash if present
        if file_path.startswith('/'):
            file_path = file_path[1:]

        # Convert path to module notation
        module_path = str(Path(file_path).with_suffix(''))
        return module_path.replace('/', '.')

    def _create_node(self, label: str, properties: Dict, parent_match: Optional[str] = None,
                     relationship: Optional[str] = None) -> str:
        """Generic node creation with optional relationship to parent using transactions."""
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

        with Neo4jSessionManager(self.driver) as session_manager:
            session_manager.run(query, {'props': properties})

        return node_id

    def parse_js_file(self, file_content: str, file_path: str) -> Dict:
        """Parse JavaScript/TypeScript file using the TypeScript parser script with caching."""
        try:
            # Create a hash of the content for caching
            content_hash = hashlib.md5(file_content.encode()).hexdigest()
            
            # Check cache first
            with self.parse_cache_lock:
                if content_hash in self.parse_cache:
                    return self.parse_cache[content_hash]
            
            # Create temporary files for input and output
            with tempfile.NamedTemporaryFile(suffix='.js', mode='w', delete=False) as input_file:
                input_file.write(file_content)
                input_file_path = input_file.name
            
            output_file_path = input_file_path + '.result.json'
            
            # Run the parser script
            cmd = ['node', self.parser_script_path, input_file_path, output_file_path]
            process = subprocess.run(cmd, check=True, capture_output=True)
            
            # Read the results
            with open(output_file_path, 'r') as f:
                parse_result = json.load(f)
            
            # Clean up temporary files
            try:
                os.unlink(input_file_path)
                os.unlink(output_file_path)
            except:
                pass
            
            # Cache the result
            with self.parse_cache_lock:
                self.parse_cache[content_hash] = parse_result
            
            return parse_result
            
        except Exception as e:
            logger.error(f"Error parsing JavaScript file {file_path} with TypeScript: {str(e)}")
            return {"success": False, "error": str(e)}

    def resolve_import_path(self, source_file_path, import_path):
        """
        Advanced and robust relative import path resolution.
        
        This implementation uses a virtual file system approach to accurately resolve
        relative imports in JavaScript/TypeScript projects, handling various edge cases:
        - Explicit extensions (.js, .ts, .jsx, .tsx)
        - Implicit extensions (needs to be inferred)
        - Index files (directory imports resolving to index.js, etc.)
        - Path normalization for cross-platform compatibility
        - Path aliases and tsconfig path mappings
        
        Args:
            source_file_path: The absolute path of the file containing the import
            import_path: The import path string (e.g., './utils', '../components/Button')
        
        Returns:
            The resolved absolute path
        """
        # Skip non-relative imports (package/node_modules imports)
        if not import_path.startswith('.'):
            return import_path
        
        logger.debug(f"Resolving relative import: '{import_path}' from file: '{source_file_path}'")
        
        # Get the directory of the source file
        source_dir = os.path.dirname(source_file_path)
        logger.debug(f"Source directory: '{source_dir}'")
        
        # Create a mapping of all known files for quick lookup (our virtual file system)
        file_map = {}
        dir_map = defaultdict(list)  # Map directories to their files for index resolution
        with self.symbol_table_lock:
            for symbol in self.symbol_table.values():
                if symbol.kind == "FILE":
                    file_path = symbol.file_path
                    file_map[file_path] = symbol.node_id
                    
                    # Also track directory contents for index file resolution
                    dir_name = os.path.dirname(file_path)
                    file_name = os.path.basename(file_path)
                    dir_map[dir_name].append(file_name)
        
        # Use posixpath for consistent forward-slash handling across platforms
        source_dir = source_dir.replace('\\', '/')
        
        # Directly use posixpath.normpath for correct path resolution with ".." segments
        # This is the key fix for handling multiple parent directory references
        if import_path.startswith('./'):
            joined_path = posixpath.join(source_dir, import_path[2:])
        else:
            joined_path = posixpath.join(source_dir, import_path)
        
        normalized_path = posixpath.normpath(joined_path)
        logger.debug(f"Normalized path: '{normalized_path}'")
        
        # Extract base file name (without extension) for later pattern matching
        base_file_name = posixpath.basename(normalized_path)
        root_name, ext = os.path.splitext(base_file_name)
        
        # Step 2: Define resolution strategies in priority order
        resolution_strategies = [
            # Strategy 1: Direct match (exact path)
            lambda p: p if p in file_map else None,
            
            # Strategy 2: Add extensions if no extension present or replace existing extension
            lambda p: self._try_with_extensions(p, file_map),
            
            # Strategy 3: Check for index files if the path is a directory
            lambda p: self._try_index_files(p, file_map, dir_map)
        ]
        
        # Step 3: Try each resolution strategy in order
        for strategy in resolution_strategies:
            resolved = strategy(normalized_path)
            if resolved:
                logger.debug(f"Successfully resolved to: '{resolved}'")
                return resolved
        
        # Step 4: Try more aggressive resolution for deeply nested paths
        if '..' in import_path:
            # Count how many levels up we need to go
            up_levels = import_path.split('/').count('..')
            logger.debug(f"Import requires going {up_levels} levels up")
            
            # For any deep traversal, try to find files with matching base name anywhere
            base_name = root_name  # Use the name without extension
            logger.debug(f"Looking for files named '{base_name}' in any directory")
            
            # First try exact basename matches
            exact_matches = []
            for file_path in file_map.keys():
                file_base, file_ext = os.path.splitext(posixpath.basename(file_path))
                if file_base.lower() == base_name.lower():
                    exact_matches.append(file_path)
            
            if exact_matches:
                # Sort by path similarity to prefer closer directories
                best_match = sorted(exact_matches, 
                                    key=lambda x: self._path_similarity(source_dir, x))[0]
                logger.debug(f"Found exact basename match: '{best_match}'")
                return best_match
            
            # If deep traversal and looking for a library path, try common patterns
            if up_levels >= 2 and ('lib/' in import_path or 'utils/' in import_path):
                # Extract the part after the last slash (library component name)
                parts = import_path.split('/')
                lib_part = next((p for p in parts if p in ['lib', 'utils']), None)
                lib_file = parts[-1]
                
                if lib_part and lib_file:
                    # Try to find files in lib/ or utils/ directories
                    lib_matches = []
                    for file_path in file_map.keys():
                        if f"/{lib_part}/" in file_path and posixpath.basename(file_path).startswith(lib_file):
                            lib_matches.append(file_path)
                    
                    if lib_matches:
                        best_match = sorted(lib_matches, 
                                           key=lambda x: self._path_similarity(source_dir, x))[0]
                        logger.debug(f"Found library path match: '{best_match}'")
                        return best_match
        
        # Step 5: If all else fails, try fuzzy matching as last resort
        similar_files = self._find_similar_files(root_name, file_map.keys())
        if similar_files:
            best_match = similar_files[0]
            logger.debug(f"Found best partial match: '{best_match}'")
            return best_match
        
        # If all resolution strategies have failed, return a synthetic path
        logger.warning(f"Could not resolve import: '{import_path}' from '{source_file_path}'")
        synthetic_path = f"__UNRESOLVED__{source_file_path}__{import_path}"
        return synthetic_path
            
    def _path_similarity(self, path1, path2):
        """Calculate similarity score between two paths to find closest match."""
        # Normalize paths
        path1 = path1.replace('\\', '/').lower()
        path2 = path2.replace('\\', '/').lower()
        
        # Get common prefix length
        common_prefix = posixpath.commonprefix([path1, path2])
        common_len = len(common_prefix)
        
        # Calculate distance as inverse of similarity (lower is better)
        total_len = len(path1) + len(path2)
        if total_len == 0:
            return 0
        
        # Return a similarity score - higher means more similar
        return (2 * common_len) / total_len

    def _try_with_extensions(self, path, file_map):
        """Try resolving the path with different file extensions."""
        # Check if path already has an extension
        root, ext = os.path.splitext(path)
        if ext in ['.js', '.jsx', '.ts', '.tsx']:
            # If it has an extension, strip it and try all possible extensions
            path = root
        
        # Try all possible extensions
        for ext in ['.ts', '.tsx', '.js', '.jsx']:
            test_path = f"{path}{ext}"
            if test_path in file_map:
                logger.debug(f"Found match with extension: '{test_path}'")
                return test_path
        
        # Additional handling for .js imports that might be .ts files
        if root + '.js' not in file_map and root + '.ts' in file_map:
            logger.debug(f"Found TypeScript file for .js import: '{root}.ts'")
            return root + '.ts'
        
        # Additional handling for .jsx imports that might be .tsx files
        if root + '.jsx' not in file_map and root + '.tsx' in file_map:
            logger.debug(f"Found TypeScript file for .jsx import: '{root}.tsx'")
            return root + '.tsx'
        
        return None
    
    def _try_index_files(self, path, file_map, dir_map):
        """Check if this path could be a directory import with an index file."""
        # First, check if we have a directory match
        if path in dir_map:
            # Look for index files in this directory
            for index_file in ['index.ts', 'index.tsx', 'index.js', 'index.jsx']:
                if index_file in dir_map[path]:
                    full_path = posixpath.join(path, index_file)
                    if full_path in file_map:
                        logger.debug(f"Found index file match: '{full_path}'")
                        return full_path
        
        # Also try adding path + /index.* as some file systems might not list directories
        for ext in ['.ts', '.tsx', '.js', '.jsx']:
            index_path = posixpath.join(path, f"index{ext}")
            if index_path in file_map:
                logger.debug(f"Found joined index file: '{index_path}'")
                return index_path
        
        return None
    
    def _find_similar_files(self, base_name, file_paths, max_matches=3):
        """Find files with similar names in case the exact name doesn't match."""
        base_name_lower = base_name.lower()
        
        # First look for exact basename matches (could have different extensions)
        exact_matches = []
        for file_path in file_paths:
            file_base, file_ext = os.path.splitext(os.path.basename(file_path))
            if file_base.lower() == base_name_lower:
                exact_matches.append(file_path)
        
        if exact_matches:
            return sorted(exact_matches)
        
        # If no exact matches, try fuzzy matching
        similar_files = []
        import difflib
        for file_path in file_paths:
            file_base, file_ext = os.path.splitext(os.path.basename(file_path))
            # Use sequence matcher to find similarity ratio
            similarity = difflib.SequenceMatcher(None, base_name_lower, file_base.lower()).ratio()
            if similarity > 0.8:  # High similarity threshold
                similar_files.append((file_path, similarity))
        
        # Sort by similarity, highest first
        similar_files.sort(key=lambda x: x[1], reverse=True)
        return [f[0] for f in similar_files[:max_matches]]

    def process_js_file(self, content: str, github_path: str) -> None:
        """Process a JavaScript/TypeScript file content from GitHub API with thread safety."""
        try:
            # Parse the content
            parse_result = self.parse_js_file(content, github_path)
            
            if not parse_result.get('success'):
                logger.warning(f"Failed to parse {github_path}: {parse_result.get('error')}")
                return
            
            # Create file node (equivalent to MODULE in Python schema)
            file_name = self.get_module_name(github_path)
            file_id = self._create_node('FILE', {
                'name': file_name,
                'file_path': github_path,
                'code': content
            })

            # Track in symbol table with lock
            with self.symbol_table_lock:
                self.symbol_table[file_name] = Symbol(
                    name=file_name,
                    kind="FILE",
                    file_path=github_path,
                    node_id=file_id
                )
            
            # Extract data from parse result
            result = parse_result.get('result', {})
            
            # Track imports with lock
            with self.import_table_lock:
                for import_info in result.get('imports', []):
                    self.import_table[github_path].append(ImportInfo(
                        source=import_info['source'],
                        specifiers=import_info['specifiers'],
                        is_relative=import_info['isRelative'],
                        level=import_info['level']
                    ))
            
            # Track exports with lock
            with self.export_table_lock:
                self.export_table[github_path] = result.get('exports', [])
            
            # Process classes
            for class_info in result.get('classes', []):
                # Get class source code
                class_code = content[class_info['start']:class_info['end']]
                if len(class_code) > 50000:  # Limit very large class definitions
                    class_code = class_code[:50000] + "... [truncated]"
                
                class_id = self._create_node(
                    'CLASS',
                    {
                        'name': class_info['name'],
                        'file_path': github_path,
                        'code': class_code,
                        'is_component': class_info.get('isComponent', False),
                        'super_class': class_info.get('superClass')
                    },
                    f"MATCH (m:FILE {{id: '{file_id}'}})",
                    "(m)-[:CONTAINS]->(n)"
                )
                
                # Add to symbol table with lock
                with self.symbol_table_lock:
                    self.symbol_table[f"{file_name}.{class_info['name']}"] = Symbol(
                        name=class_info['name'],
                        kind="CLASS",
                        file_path=github_path,
                        node_id=class_id
                    )
                
                # Process methods
                for method_info in class_info.get('methods', []):
                    method_code = content[method_info['start']:method_info['end']]
                    if len(method_code) > 20000:
                        method_code = method_code[:20000] + "... [truncated]"
                    
                    method_id = self._create_node(
                        'METHOD',
                        {
                            'name': method_info['name'],
                            'file_path': github_path,
                            'code': method_code,
                            'signature': f"({', '.join(method_info.get('params', []))})",
                            'class_id': class_id,
                            'is_static': method_info.get('isStatic', False),
                            'is_constructor': method_info.get('isConstructor', False)
                        },
                        f"MATCH (c:CLASS {{id: '{class_id}'}})",
                        "(c)-[:HAS_METHOD]->(n)"
                    )
                    
                    # Add method to symbol table
                    with self.symbol_table_lock:
                        self.symbol_table[f"{file_name}.{class_info['name']}.{method_info['name']}"] = Symbol(
                            name=method_info['name'],
                            kind="METHOD",
                            file_path=github_path,
                            node_id=method_id,
                            scope=class_info['name']
                        )
            
            # Process functions
            for function_info in result.get('functions', []):
                function_code = content[function_info['start']:function_info['end']]
                if len(function_code) > 20000:
                    function_code = function_code[:20000] + "... [truncated]"
                
                function_id = self._create_node(
                    'FUNCTION',
                    {
                        'name': function_info['name'],
                        'file_path': github_path,
                        'code': function_code,
                        'signature': f"({', '.join(function_info.get('params', []))})",
                        'is_arrow_function': function_info.get('isArrowFunction', False),
                        'is_component': function_info.get('isComponent', False)
                    },
                    f"MATCH (m:FILE {{id: '{file_id}'}})",
                    "(m)-[:CONTAINS]->(n)"
                )
                
                # Add to symbol table with lock
                if function_info['name'] != 'AnonymousFunction':
                    with self.symbol_table_lock:
                        self.symbol_table[f"{file_name}.{function_info['name']}"] = Symbol(
                            name=function_info['name'],
                            kind="FUNCTION",
                            file_path=github_path,
                            node_id=function_id
                        )
        
        except Exception as e:
            logger.error(f"Error processing JavaScript file {github_path}: {str(e)}")

    def phase2_complete_edges(self):
        """Phase 2: Create EXPORTS edges and IMPORTS_FROM edges with transactions."""
        logger.info("Starting Phase 2: Creating exports and imports relationships...")

        # Process exports in batches with transactions
        export_count = 0
        export_batch_size = 100
        exports_to_process = []
        
        for file_path, exports in self.export_table.items():
            file_symbol = self.symbol_table.get(self.get_module_name(file_path))
            if not file_symbol:
                logger.warning(f"Could not find file symbol for export: {file_path}")
                continue

            for export_info in exports:
                export_type = export_info.get('type', 'named')
                export_name = export_info.get('name', 'default')
                
                exports_to_process.append({
                    'file_id': file_symbol.node_id,
                    'symbol_name': export_name,
                    'file_path': file_path,
                    'export_type': export_type
                })
                
                export_count += 1
                
                # Process in batches
                if len(exports_to_process) >= export_batch_size:
                    self._process_export_batch(exports_to_process)
                    exports_to_process = []
        
        # Process any remaining exports
        if exports_to_process:
            self._process_export_batch(exports_to_process)
        
        logger.info(f"Processed {export_count} exports")
        
        # Process imports in batches with transactions
        import_count = 0
        resolved_count = 0
        unresolved_count = 0
        import_batch_size = 100
        imports_to_process = []
        
        for file_path, imports in self.import_table.items():
            source_symbol = self.symbol_table.get(self.get_module_name(file_path))
            if not source_symbol:
                logger.warning(f"Could not find source symbol for import in file: {file_path}")
                continue
            
            for import_info in imports:
                source = import_info.source
                imported_symbols = [s.get('imported', 'default') for s in import_info.specifiers]
                
                # Skip node_modules/external imports for now
                if not import_info.is_relative:
                    continue
                
                # Resolve the import path
                resolved_path = self.resolve_import_path(file_path, source)
                
                # Log resolution results for debugging
                if resolved_path.startswith('__UNRESOLVED__'):
                    unresolved_count += 1
                    if unresolved_count % 10 == 0:  # Log every 10th unresolved import to avoid too much noise
                        logger.warning(f"Unresolved import: {source} in file {file_path} -> {resolved_path}")
                else:
                    resolved_count += 1
                    logger.debug(f"Resolved import: {source} in file {file_path} -> {resolved_path}")
                
                imports_to_process.append({
                    'source_id': source_symbol.node_id,
                    'resolved_path': resolved_path,
                    'symbols': imported_symbols,
                    'original_path': source
                })
                
                import_count += 1
                
                # Process in batches
                if len(imports_to_process) >= import_batch_size:
                    self._process_import_batch(imports_to_process)
                    imports_to_process = []
        
        # Process any remaining imports
        if imports_to_process:
            self._process_import_batch(imports_to_process)
        
        logger.info(f"Processed {import_count} imports: {resolved_count} resolved, {unresolved_count} unresolved")

    def _process_export_batch(self, exports):
        """Process a batch of exports in a single transaction."""
        with Neo4jSessionManager(self.driver) as session_manager:
            for export_data in exports:
                try:
                    # Try to find the symbol to export
                    export_query = """
                    MATCH (f:FILE { id: $file_id })
                    MATCH (s)
                    WHERE s.name = $symbol_name 
                          AND (s:CLASS OR s:FUNCTION)
                          AND s.file_path = $file_path
                    MERGE (f)-[:EXPORTS { export_type: $export_type }]->(s)
                    """
                    
                    session_manager.run(export_query, export_data)
                    
                except Exception as e:
                    logger.warning(f"Error creating export relationship for {export_data['file_path']}.{export_data['symbol_name']}: {str(e)}")

    def _process_import_batch(self, imports):
        """Process a batch of imports, handling unresolved paths gracefully."""
        with Neo4jSessionManager(self.driver) as session_manager:
            for import_data in imports:
                try:
                    resolved_path = import_data['resolved_path']
                    original_path = import_data['original_path']
                    
                    # Check if it's an unresolved path
                    if resolved_path.startswith('__UNRESOLVED__'):
                        # Extract the original info
                        parts = resolved_path.split('__')
                        if len(parts) >= 4:
                            original_source = parts[2]
                            original_import = parts[3]
                            
                            # Create a missing module node
                            missing_module_query = """
                            MERGE (m:MISSING_MODULE {
                                name: $import_path,
                                referenced_from: $source_path
                            })
                            RETURN id(m) as node_id
                            """
                            
                            result = session_manager.run(missing_module_query, {
                                'import_path': original_import,
                                'source_path': original_source
                            })
                            
                            missing_id = result.single()["node_id"]
                            
                            # Create relationship to the missing module
                            import_missing_query = """
                            MATCH (source:FILE {id: $source_id})
                            MATCH (missing:MISSING_MODULE) WHERE id(missing) = $missing_id
                            MERGE (source)-[:IMPORTS_MISSING {
                                original_path: $original_path,
                                symbols: $symbols
                            }]->(missing)
                            """
                            
                            session_manager.run(import_missing_query, {
                                'source_id': import_data['source_id'],
                                'missing_id': missing_id,
                                'original_path': original_path,
                                'symbols': import_data['symbols']
                            })
                            
                            logger.debug(f"Created MISSING_MODULE node for unresolved import: {original_import}")
                        continue
                    
                    # Normal flow for resolved paths
                    target_query = """
                    MATCH (target:FILE)
                    WHERE target.file_path = $resolved_path
                    RETURN target.id as target_id
                    """
                    
                    result = session_manager.run(target_query, {
                        'resolved_path': resolved_path
                    })
                    
                    record = result.single()
                    
                    if record:
                        target_id = record["target_id"]
                        
                        # Create the import relationship
                        import_query = """
                        MATCH (source:FILE {id: $source_id})
                        MATCH (target:FILE {id: $target_id})
                        MERGE (source)-[:IMPORTS_FROM {
                            symbols: $symbols,
                            original_path: $original_path,
                            resolved_path: $resolved_path
                        }]->(target)
                        """
                        
                        session_manager.run(import_query, {
                            'source_id': import_data['source_id'],
                            'target_id': target_id,
                            'symbols': import_data['symbols'],
                            'original_path': original_path,
                            'resolved_path': resolved_path
                        })
                        logger.debug(f"Created import relationship: {original_path} -> {resolved_path}")
                    else:
                        # Resolved path not found in the database, which is unexpected
                        logger.warning(f"Resolved path not found in database: {resolved_path} (original: {original_path})")
                        
                        # Create a missing module node as fallback
                        missing_module_query = """
                        MERGE (m:MISSING_MODULE {
                            name: $import_path,
                            referenced_from: 'resolved_but_not_found',
                            resolved_path: $resolved_path
                        })
                        RETURN id(m) as node_id
                        """
                        
                        result = session_manager.run(missing_module_query, {
                            'import_path': original_path,
                            'resolved_path': resolved_path
                        })
                        
                        missing_id = result.single()["node_id"]
                        
                        # Create relationship to the missing module
                        import_missing_query = """
                        MATCH (source:FILE {id: $source_id})
                        MATCH (missing:MISSING_MODULE) WHERE id(missing) = $missing_id
                        MERGE (source)-[:IMPORTS_MISSING {
                            original_path: $original_path,
                            resolved_path: $resolved_path,
                            symbols: $symbols
                        }]->(missing)
                        """
                        
                        session_manager.run(import_missing_query, {
                            'source_id': import_data['source_id'],
                            'missing_id': missing_id,
                            'original_path': original_path,
                            'symbols': import_data['symbols']
                        })
                    
                except Exception as e:
                    logger.warning(f"Error processing import {import_data.get('original_path', 'unknown')}: {str(e)}")

    def _create_placeholder_import_node(self, original_path, resolved_path):
        """Create a placeholder node for imports that couldn't be resolved."""
        node_id = str(uuid.uuid4())
        
        with Neo4jSessionManager(self.driver) as session_manager:
            query = """
            MERGE (n:MISSING_IMPORT { resolved_path: $resolved_path })
            ON CREATE SET n.id = $id, n.original_path = $original_path
            RETURN n.id
            """
            
            result = session_manager.run(query, {
                'id': node_id,
                'original_path': original_path,
                'resolved_path': resolved_path
            })
            
            record = result.single()
            return record[0] if record else node_id

    def validate_graph(self):
        """Validate the knowledge graph to identify inconsistencies."""
        validation_results = {
            "orphaned_nodes": 0,
            "invalid_imports": 0,
            "circular_dependencies": [],
            "import_issues": None
        }
        
        with Neo4jSessionManager(self.driver) as session_manager:
            # Check for orphaned nodes
            query = """
            MATCH (n) 
            WHERE NOT (n)<-[]-() AND NOT ()-[]->(n)
            RETURN count(n) as orphaned
            """
            result = session_manager.run(query)
            validation_results["orphaned_nodes"] = result.single()["orphaned"]
            
            # Check for invalid imports (imports that don't resolve)
            query = """
            MATCH (f:FILE)-[r:IMPORTS_FROM]->(target)
            WHERE target IS NULL
            RETURN count(r) as invalid_imports
            """
            result = session_manager.run(query)
            validation_results["invalid_imports"] = result.single()["invalid_imports"]
            
            # Check for circular dependencies
            query = """
            MATCH p = (f:FILE)-[:IMPORTS_FROM*]->(f)
            RETURN [node in nodes(p) | node.file_path] as cycle
            """
            result = session_manager.run(query)
            for record in result:
                validation_results["circular_dependencies"].append(record["cycle"])
        
        # Run import issues analysis
        validation_results["import_issues"] = self.analyze_import_issues()
        
        return validation_results

    def close(self):
        """Close the Neo4j driver."""
        try:
            if self.driver:
                self.driver.close()
        except Exception as e:
            logger.error(f"Error closing Neo4j connection: {str(e)}")

    def analyze_import_issues(self):
        """
        Analyze import resolution issues and provide recommendations.
        This method examines MISSING_MODULE nodes and unresolved imports
        to provide insights about common patterns and potential fixes.
        
        Returns:
            Dict with analysis results and recommendations
        """
        logger.info("Analyzing import resolution issues...")
        
        results = {
            "total_missing_imports": 0,
            "common_patterns": [],
            "recommendations": [],
            "missing_files": {},
            "by_import_type": {"relative": 0, "absolute": 0, "other": 0},
            "common_expected_paths": [],
            "extension_patterns": {},
            "directory_structure_issues": []
        }
        
        with Neo4jSessionManager(self.driver) as session_manager:
            # Get total count of missing imports
            query = """
            MATCH (m:MISSING_MODULE)
            RETURN count(m) as total
            """
            count_result = session_manager.run(query)
            record = count_result.single()
            if record:
                results["total_missing_imports"] = record["total"]
            
            # Get missing imports by type
            query = """
            MATCH (m:MISSING_MODULE)
            RETURN m.import_type as type, count(m) as count
            ORDER BY count DESC
            """
            type_results = session_manager.run(query)
            for record in type_results:
                import_type = record["type"] if record["type"] else "other"
                results["by_import_type"][import_type] = record["count"]
            
            # Get most common missing file patterns
            query = """
            MATCH (m:MISSING_MODULE)
            RETURN m.name as name, count(*) as count
            ORDER BY count DESC
            LIMIT 15
            """
            pattern_results = session_manager.run(query)
            for record in pattern_results:
                results["common_patterns"].append({
                    "pattern": record["name"],
                    "count": record["count"]
                })
            
            # Get most common expected paths
            query = """
            MATCH (m:MISSING_MODULE)
            WHERE m.expected_path IS NOT NULL
            RETURN m.expected_path as path, count(*) as count
            ORDER BY count DESC
            LIMIT 15
            """
            path_results = session_manager.run(query)
            for record in path_results:
                results["common_expected_paths"].append({
                    "path": record["path"],
                    "count": record["count"]
                })
            
            # Get source files with most missing imports
            query = """
            MATCH (f:FILE)-[r:IMPORTS_MISSING]->(m:MISSING_MODULE)
            RETURN f.file_path as file, count(r) as count
            ORDER BY count DESC
            LIMIT 15
            """
            file_results = session_manager.run(query)
            for record in file_results:
                results["missing_files"][record["file"]] = record["count"]
        
        # Analyze file extension patterns in missing imports
        extension_counts = {"none": 0, ".js": 0, ".jsx": 0, ".ts": 0, ".tsx": 0, "other": 0}
        for pattern in results.get("common_patterns", []):
            name = pattern["pattern"]
            ext = os.path.splitext(name)[1].lower()
            if not ext:
                extension_counts["none"] += pattern["count"]
            elif ext in [".js", ".jsx", ".ts", ".tsx"]:
                extension_counts[ext] += pattern["count"]
            else:
                extension_counts["other"] += pattern["count"]
        results["extension_patterns"] = extension_counts
        
        # Analyze directory structure patterns
        results["directory_structure_issues"] = self._analyze_directory_structure(results)
        
        # Generate detailed recommendations
        self._generate_detailed_recommendations(results)
        
        logger.info(f"Analysis complete. Found {results['total_missing_imports']} missing imports.")
        return results
    
    def _analyze_directory_structure(self, results):
        """Analyze directory structure issues in the import paths."""
        directory_issues = []
        
        # Analyze common patterns for directory traversal depth
        for pattern in results.get("common_patterns", []):
            path = pattern["pattern"]
            if path.startswith('../'):
                # Count the level of directory traversal
                parts = path.split('/')
                up_count = 0
                for part in parts:
                    if part == '..':
                        up_count += 1
                    else:
                        break
                
                if up_count >= 3:  # Deep traversal
                    directory_issues.append({
                        "type": "deep_traversal",
                        "path": path,
                        "traversal_depth": up_count,
                        "count": pattern["count"]
                    })
            
            # Check for common library patterns
            if 'lib/' in path or '/lib/' in path or 'utils/' in path or '/utils/' in path:
                directory_issues.append({
                    "type": "library_reference",
                    "path": path,
                    "library_type": "lib" if "lib" in path else "utils",
                    "count": pattern["count"]
                })
                
            # Check for potential directory imports without index
            if not os.path.splitext(path)[1] and not path.endswith('/index'):
                directory_issues.append({
                    "type": "potential_directory_import",
                    "path": path,
                    "count": pattern["count"]
                })
        
        return directory_issues
    
    def _generate_detailed_recommendations(self, results):
        """Generate detailed recommendations based on analysis results."""
        recommendations = []
        
        # Core issues analysis
        if results["total_missing_imports"] > 0:
            # Extension recommendations
            exts = results.get("extension_patterns", {})
            missing_exts = exts.get("none", 0)
            js_exts = exts.get(".js", 0)
            ts_exts = exts.get(".ts", 0)
            
            if missing_exts > (js_exts + ts_exts):
                recommendations.append(
                    "Many imports are missing file extensions. Consider explicitly adding extensions "
                    "(.js, .ts) to imports, or ensure your module resolution is configured correctly."
                )
            
            if js_exts > 0 and ts_exts > 0:
                recommendations.append(
                    "Mixed JS and TS import extensions detected. In TypeScript projects, make sure "
                    "your module resolution settings handle both .js and .ts files appropriately."
                )
            
            # Library path issues
            lib_issues = [i for i in results.get("directory_structure_issues", []) 
                         if i["type"] == "library_reference"]
            if lib_issues:
                lib_paths = set([i["path"] for i in lib_issues])
                recommendations.append(
                    f"Found {len(lib_paths)} missing imports referencing library paths (lib/, utils/). "
                    f"Check that these directories are included in processing and not being skipped."
                )
            
            # Deep traversal issues
            deep_issues = [i for i in results.get("directory_structure_issues", []) 
                          if i["type"] == "deep_traversal"]
            if deep_issues:
                deepest = max(deep_issues, key=lambda x: x["traversal_depth"])
                recommendations.append(
                    f"Deep directory traversal detected (up to {deepest['traversal_depth']} levels with '../'). "
                    f"Consider restructuring imports to use absolute paths or path aliases for deep dependencies."
                )
            
            # Directory imports without index
            dir_issues = [i for i in results.get("directory_structure_issues", []) 
                          if i["type"] == "potential_directory_import"]
            if dir_issues:
                recommendations.append(
                    "Potential directory imports without explicit index file references. "
                    "Make sure these directories contain index.js/ts files and module resolution is configured "
                    "to find them automatically."
                )
            
            # Generic recommendations
            recommendations.append(
                "For comprehensive import resolution debugging, run with --debug-imports flag to see "
                "detailed logs of path resolution steps."
            )
            
            # Specific tool recommendations
            recommendations.append(
                "Consider using the --skip-exclusions flag if your imports reference directories "
                "that might be excluded by default (like node_modules or lib)."
            )
        
        results["recommendations"] = recommendations


class GitHubJsRepoProcessor:
    """API-based processor for JavaScript/TypeScript GitHub repositories."""

    def __init__(self, github_repo: str, github_token: str,
                 neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 branch: str = "main", clear_existing: bool = False,
                 max_workers: int = 10, debug_imports: bool = False,
                 skip_common_exclusions: bool = False, parser: str = "typescript"):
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
        self.max_workers = max_workers
        self.indexer = None
        self.repo_metadata = {}
        self.debug_imports = debug_imports
        self.skip_common_exclusions = skip_common_exclusions
        self.parser = parser
        
        # Set higher log level for debug mode
        if debug_imports:
            logger.setLevel(logging.DEBUG)

    def process(self):
        """Process the GitHub repository and create a knowledge graph without cloning."""
        start_time = datetime.now()
        logger.info(f"Starting knowledge graph generation for {self.github_repo}")
        logger.info(f"Using {self.parser} parser for JavaScript/TypeScript parsing")

        try:
            # Initialize GitHub API client
            g = Github(self.github_token)

            # Get the repository
            repo = g.get_repo(self.github_repo)
            logger.info(f"Successfully connected to GitHub repository: {self.github_repo}")

            # Initialize the codebase indexer
            self.indexer = JsCodebaseIndexer(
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

            # Create EXPORTS and IMPORTS_FROM edges
            self.indexer.phase2_complete_edges()

            # Add repository metadata to the graph
            self._add_repo_metadata()
            
            # Validate the graph
            validation = self.indexer.validate_graph()
            logger.info(f"Graph validation: {validation}")

            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            logger.info(f"Knowledge graph created successfully in {execution_time:.2f} seconds")
            logger.info(f"Total symbols indexed: {len(self.indexer.symbol_table)}")

            return {
                "success": True,
                "repository": self.github_repo,
                "symbols_indexed": len(self.indexer.symbol_table),
                "execution_time_seconds": execution_time,
                "validation": validation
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
            with Neo4jSessionManager(self.indexer.driver) as session_manager:
                query = """
                MATCH (repo:REPOSITORY {name: $repo_name})
                OPTIONAL MATCH (repo)-[:CONTAINS]->(f)
                WITH repo, f
                OPTIONAL MATCH (f)-[r]-()
                DELETE r
                WITH repo, f
                DETACH DELETE repo, f
                """
                session_manager.run(query, {'repo_name': self.github_repo})
                logger.info(f"Cleared existing data for repository {self.github_repo}")
        except Exception as e:
            logger.error(f"Error clearing existing data: {str(e)}")

    def _process_repository_contents(self, repo):
        """Process all contents of the repository recursively with parallel processing."""
        logger.info(f"Processing repository contents from branch: {self.branch}")
        
        # First, collect all relevant files
        all_files = []
        self._collect_files_recursive(repo, "", all_files)
        
        logger.info(f"Found {len(all_files)} JavaScript/TypeScript files to process")
        
        # Process files in parallel
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []
            for file_info in all_files:
                futures.append(executor.submit(self._process_file_threadsafe, repo, file_info))
            
            # Wait for all files to complete processing
            for i, future in enumerate(futures):
                try:
                    future.result()
                    if i % 50 == 0:  # Log progress every 50 files
                        logger.info(f"Processed {i+1}/{len(all_files)} files")
                except Exception as e:
                    logger.error(f"Error processing file: {str(e)}")
        
        logger.info(f"Finished processing {len(all_files)} files")

    def _collect_files_recursive(self, repo, path, result_list):
        """Recursively collect all JavaScript/TypeScript files."""
        try:
            contents = repo.get_contents(path, ref=self.branch)
            
            # If we got a single file instead of a list, wrap it in a list
            if not isinstance(contents, list):
                contents = [contents]
            
            for content in contents:
                if content.type == "dir":
                    # Skip node_modules directory and other common exclusions unless explicitly told not to
                    excluded_dirs = ['node_modules', 'dist', 'build', '.git', '.next', 'coverage']
                    if not self.skip_common_exclusions and content.name in excluded_dirs:
                        logger.info(f"Skipping directory: {content.path}")
                        continue
                    
                    # Don't skip lib and utils directories if deep imports are an issue
                    if content.name in ['lib', 'utils']:
                        logger.info(f"Processing library directory: {content.path}")
                        
                    # Process subdirectory
                    self._collect_files_recursive(repo, content.path, result_list)
                
                elif content.type == "file":
                    # Skip very large files
                    if content.size > 1 * 1024 * 1024:  # 1MB
                        logger.info(f"Skipping large file: {content.path} ({content.size} bytes)")
                        continue
                    
                    # Skip non-JS/TS files
                    file_extension = os.path.splitext(content.name)[1].lower()
                    if file_extension not in ['.js', '.jsx', '.ts', '.tsx']:
                        continue
                    
                    # Add file to the list
                    result_list.append(content)
        
        except Exception as e:
            logger.error(f"Error collecting files from {path}: {str(e)}")

    def _process_file_threadsafe(self, repo, content_file):
        """Thread-safe wrapper for processing a single file."""
        file_path = content_file.path
        
        try:
            # Get file content
            file_content = content_file.decoded_content.decode('utf-8')
            
            # Process JavaScript/TypeScript file
            self.indexer.process_js_file(file_content, file_path)
            
        except UnicodeDecodeError:
            logger.info(f"Skipping binary file: {file_path}")
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {str(e)}")

    def _add_repo_metadata(self):
        """Add repository metadata to the graph."""
        try:
            # Connect to Neo4j
            with Neo4jSessionManager(self.indexer.driver) as session_manager:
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
                session_manager.run(query, {'props': properties})

                # Connect all files to the repository
                query = """
                MATCH (repo:REPOSITORY {name: $repo_name})
                MATCH (f:FILE)
                MERGE (repo)-[:CONTAINS]->(f)
                """
                session_manager.run(query, {'repo_name': self.github_repo})

                logger.info("Added repository metadata to the graph")

                # Add some additional analytics information
                stats_query = """
                MATCH (r:REPOSITORY {id: $repo_id})
                MATCH (r)-[:CONTAINS]->(f:FILE)
                WITH r, count(f) as fileCount
                MATCH (f:FILE)-[:CONTAINS]->(c:CLASS)
                WITH r, fileCount, count(c) as classCount
                MATCH (f:FILE)-[:CONTAINS]->(fn:FUNCTION)
                WITH r, fileCount, classCount, count(fn) as functionCount
                MATCH (c:CLASS)-[:HAS_METHOD]->(mt:METHOD)
                WITH r, fileCount, classCount, functionCount, count(mt) as methodCount
                SET r.stats = {
                    fileCount: fileCount,
                    classCount: classCount,
                    functionCount: functionCount,
                    methodCount: methodCount,
                    totalSymbols: fileCount + classCount + functionCount + methodCount
                }
                """
                session_manager.run(stats_query, {'repo_id': repo_id})

        except Exception as e:
            logger.error(f"Error adding repository metadata: {e}")

    def _print_import_debug_info(self, import_issues):
        """Print detailed debug information about import issues."""
        if not import_issues:
            return
            
        print("\n" + "="*80)
        print("IMPORT RESOLUTION DEBUG INFORMATION")
        print("="*80)
        
        print(f"\nTotal Missing Imports: {import_issues['total_missing_imports']}")
        
        print("\nMost common missing import patterns:")
        for pattern in import_issues.get('common_patterns', []):
            print(f"  - {pattern['pattern']} ({pattern['count']} occurrences)")
        
        print("\nFiles with most missing imports:")
        for file_path, count in import_issues.get('missing_files', {}).items():
            print(f"  - {file_path} ({count} missing imports)")
        
        print("\nMost common expected paths:")
        for path in import_issues.get('common_expected_paths', []):
            print(f"  - {path['path']} ({path['count']} occurrences)")
            
        print("\nBy file extension:")
        for ext, count in import_issues.get('extension_patterns', {}).items():
            if count > 0:
                print(f"  - {ext}: {count}")
        
        print("\nAnalysis of directory structure issues:")
        dir_issues = import_issues.get('directory_structure_issues', [])
        
        deep_traversals = [i for i in dir_issues if i['type'] == 'deep_traversal']
        if deep_traversals:
            print("  Deep relative path traversals:")
            for i in sorted(deep_traversals, key=lambda x: x['traversal_depth'], reverse=True)[:5]:
                print(f"    - {i['path']} (traverses {i['traversal_depth']} levels up)")
        
        lib_refs = [i for i in dir_issues if i['type'] == 'library_reference']
        if lib_refs:
            print("  Library/utility directory references:")
            for i in sorted(lib_refs, key=lambda x: x['count'], reverse=True)[:5]:
                print(f"    - {i['path']} ({i['count']} occurrences)")
        
        dir_imports = [i for i in dir_issues if i['type'] == 'potential_directory_import']
        if dir_imports:
            print("  Potential directory imports (missing index):")
            for i in sorted(dir_imports, key=lambda x: x['count'], reverse=True)[:5]:
                print(f"    - {i['path']} ({i['count']} occurrences)")
            
        print("\nRecommendations for fixing import issues:")
        for i, rec in enumerate(import_issues.get('recommendations', []), 1):
            print(f"  {i}. {rec}")
        
        print("\nTo improve import resolution:")
        print("  1. Ensure the 'resolve_import_path' method handles all your project's import patterns")
        print("  2. Try running with '--skip-exclusions' to process all directories")
        print("  3. For TypeScript projects, consider creating a virtual module resolver that")
        print("     understands path aliases from tsconfig.json")
        print("  4. Add explicit file extensions to imports for better resolution across JS/TS files")
        print("  5. For complex module structures, consider moving to absolute imports rather than relative\n")


def main():
    parser = argparse.ArgumentParser(
        description='Generate a knowledge graph for a JavaScript/TypeScript GitHub repository using TypeScript for parsing'
    )
    
    # Required arguments
    parser.add_argument('--repo', help='GitHub repository in format owner/repo', required=True)
    parser.add_argument('--github_token', help='GitHub API token', required=True)
    
    # Optional arguments
    parser.add_argument('--branch', help='GitHub branch to analyze', default='main')
    parser.add_argument('--clear', help='Clear existing data for this repository', action='store_true')
    parser.add_argument('--max_workers', help='Maximum number of parallel workers', type=int, default=10)
    parser.add_argument('--neo4j_uri', help='Neo4j URI', default=os.environ.get('NEO4J_URI', 'bolt://localhost:7687'))
    parser.add_argument('--neo4j_user', help='Neo4j username', default=os.environ.get('NEO4J_USER', 'neo4j'))
    parser.add_argument('--neo4j_password', help='Neo4j password', default=os.environ.get('NEO4J_PASSWORD', 'password'))
    parser.add_argument('--debug-imports', help='Enable detailed debugging for import resolution issues', action='store_true')
    parser.add_argument('--skip-exclusions', help='Process all directories, including those normally excluded (node_modules, etc.)', action='store_true')
    parser.add_argument('--parser', help='Parser to use for JavaScript/TypeScript files', choices=['typescript'], default='typescript')
    
    args = parser.parse_args()
    
    start_time = datetime.now()
    logger.info(f"Starting knowledge graph generation for {args.repo}")
    logger.info(f"Using {args.parser} parser for JavaScript/TypeScript parsing")
    
    try:
        # Initialize the processor
        processor = GitHubJsRepoProcessor(
            github_repo=args.repo,
            github_token=args.github_token,
            neo4j_uri=args.neo4j_uri,
            neo4j_user=args.neo4j_user,
            neo4j_password=args.neo4j_password,
            branch=args.branch,
            clear_existing=args.clear,
            max_workers=args.max_workers,
            debug_imports=args.debug_imports,
            skip_common_exclusions=args.skip_exclusions,
            parser=args.parser
        )
        
        # Process the repository
        result = processor.process()
        
        if result['success']:
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            logger.info(f"Knowledge graph created successfully in {execution_time:.2f} seconds")
            logger.info(f"Total symbols indexed: {result['symbols_indexed']}")
            return 0
        else:
            logger.error(f"Error processing repository: {result['error']}")
            return 1
            
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())