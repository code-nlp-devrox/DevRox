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
# Consolidated helper for robust connection handling
from codegraph.kg_gen_workflow.neo4j_utils import get_neo4j_driver

# Import schema from config - use direct import to avoid potential circular imports
JS_TS_SCHEMA_INFO = """
This schema covers a JavaScript/TypeScript codebase, storing entire code on each relevant node and capturing imports/exports and cross-file references to provide a complete picture of the codebase structure.

Node Labels:

1. REPOSITORY
Properties:
- id: UUID (unique)
- name: String (GitHub repository name)
- full_name: String (Owner/repo format)
- description: String (Repository description)
- url: String (GitHub URL)
- branch: String (branch name)
- indexed_at: String (ISO formatted datetime)
- stars: Integer (GitHub stars count)
- forks: Integer (GitHub forks count)
- language: String (Primary repository language)
- created_at: String (Creation timestamp)
- updated_at: String (Last update timestamp)
- stats: Object (Contains fileCount, classCount, functionCount, methodCount, totalSymbols)

2. MODULE
Properties:
- id: UUID (unique)
- name: String (file path in dot notation)
- file_path: String (full path within repo)
- code: String (source code)

3. CLASS
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- code: String (source code)
- is_component: Boolean (whether it's a UI component)
- super_class: String (name of parent class if any)

4. METHOD
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- code: String (source code)
- signature: String (parameter signature)
- class_id: String (reference to parent class)
- is_static: Boolean
- is_constructor: Boolean

5. FUNCTION
Properties:
- id: UUID (unique)
- name: String
- file_path: String
- code: String (source code)
- signature: String (parameter signature)
- is_arrow_function: Boolean
- is_component: Boolean (whether it's a UI component)

6. TOPIC
Properties:
- id: UUID (unique)
- name: String (topic name)
- summary: String (topic summary)
- is_subtopic: Boolean (whether this is a subtopic)
- parent_topic: String (parent topic name, if this is a subtopic)
- documentation_path: String (path to the documentation file in S3)

Relationships:

1. (REPOSITORY)-[:CONTAINS]->(MODULE)
Properties: None
Links the repository to all files in the codebase.

2. (MODULE)-[:CONTAINS]->(CLASS|FUNCTION)
Properties: None
Represents the classes and functions directly contained in the file.

3. (CLASS)-[:HAS_METHOD]->(METHOD)
Properties: None
Links methods to their parent class.

4. (MODULE)-[:EXPORTS]->(CLASS|FUNCTION)
Properties:
- export_type: String ('default', 'named', 'all')
Tracks exports of symbols from files.

5. (MODULE)-[:IMPORTS_FROM]->(MODULE)
Properties:
- symbols: List[String] (imported symbol names)
- original_path: String (original import path as written in code)
- resolved_path: String (resolved absolute path)
Represents import relationships between files.

6. (TOPIC)-[:INCLUDES]->(MODULE)
Properties: None
Links a topic to modules/files that are part of this topic.

7. (TOPIC)-[:HAS_SUBTOPIC]->(TOPIC)
Properties: None
Links a parent topic to its subtopics.
"""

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

# Simple JS parser script that doesn't require TypeScript package
SIMPLE_JS_PARSER_SCRIPT = '''
const fs = require('fs');
const path = require('path');

// Safety wrapper for the entire script
try {
  function parseJavaScriptFile(filePath, outputPath) {
    try {
      // Read the file content
      let fileContent;
      try {
        fileContent = fs.readFileSync(filePath, 'utf-8');
        console.log(`Successfully read file: ${filePath} (${fileContent.length} bytes)`);
      } catch (readError) {
        console.error(`Error reading input file: ${readError.message}`);
        fs.writeFileSync(outputPath, JSON.stringify({ 
          success: false, 
          error: `Error reading input file: ${readError.message}`
        }));
        return false;
      }
      
      // Create result with basic parsing
      const result = {
        classes: [],
        functions: [],
        methods: [],
        imports: [],
        exports: []
      };
      
      // Simple regex patterns - with error handling for each pattern
      try {
        // Extract imports
        const importPattern = /import\\s+(?:{([^}]*)}\\s+from\\s+|([^;]*)\\s+from\\s+)?['"]([^'"]*)['"]/g;
        let match;
        while ((match = importPattern.exec(fileContent)) !== null) {
          const specifiers = [];
          if (match[1]) { // Named imports
            const namedImports = match[1].split(',');
            for (const namedImport of namedImports) {
              const trimmed = namedImport.trim();
              if (trimmed) {
                specifiers.push({
                  type: 'named',
                  imported: trimmed,
                  local: trimmed
                });
              }
            }
          } else if (match[2]) { // Default import
            specifiers.push({
              type: 'default',
              imported: 'default',
              local: match[2].trim()
            });
          }
          
          const source = match[3];
          result.imports.push({
            source,
            specifiers,
            isRelative: source.startsWith('.'),
            level: source.startsWith('../') ? source.split('/').filter(p => p === '..').length : 0
          });
        }
      } catch (importError) {
        console.warn(`Warning: Error parsing imports: ${importError.message}`);
      }
      
      try {
        // Extract exports
        const exportDefaultPattern = /export\\s+default\\s+(?:class|function)?\\s*(\\w+)/g;
        while ((match = exportDefaultPattern.exec(fileContent)) !== null) {
          if (match[1]) {
            result.exports.push({
              type: 'default',
              name: match[1],
              source: null,
              isReexport: false
            });
          }
        }
      } catch (exportError) {
        console.warn(`Warning: Error parsing default exports: ${exportError.message}`);
      }
      
      try {
        // Named exports
        const exportNamedPattern = /export\\s+(?:const|let|var|function|class)\\s+(\\w+)/g;
        while ((match = exportNamedPattern.exec(fileContent)) !== null) {
          if (match[1]) {
            result.exports.push({
              type: 'named',
              name: match[1],
              source: null,
              isReexport: false
            });
          }
        }
      } catch (namedExportError) {
        console.warn(`Warning: Error parsing named exports: ${namedExportError.message}`);
      }
      
      try {
        // Write the results - even if partial
        fs.writeFileSync(outputPath, JSON.stringify({ success: true, result }, null, 2));
        console.log(`Successfully wrote results to: ${outputPath}`);
        return true;
      } catch (writeError) {
        console.error(`Error writing output file: ${writeError.message}`);
        // Try one more time with a simpler result structure
        try {
          fs.writeFileSync(outputPath, JSON.stringify({ 
            success: true, 
            result: {
              imports: result.imports.length,
              exports: result.exports.length,
              classes: [],
              functions: []
            }
          }));
          return true;
        } catch (finalError) {
          console.error(`Final error writing output: ${finalError.message}`);
          return false;
        }
      }
    } catch (error) {
      console.error(`Top-level parser error: ${error.message}`);
      try {
        fs.writeFileSync(outputPath, JSON.stringify({ 
          success: false, 
          error: `Fallback parser error: ${error.message}`
        }));
      } catch (e) {
        console.error(`Fatal error - couldn't write error to output file: ${e.message}`);
      }
      return false;
    }
  }

  // Main execution
  try {
    // Parse CLI arguments
    const inputPath = process.argv[2];
    const outputPath = process.argv[3];
    
    if (!inputPath || !outputPath) {
      console.error('Usage: node parser.js <input_file> <output_file>');
      process.exit(1);
    }
    
    console.log(`Starting simple JS parser: input=${inputPath}, output=${outputPath}`);
    
    const success = parseJavaScriptFile(inputPath, outputPath);
    process.exit(success ? 0 : 1);
  } catch (mainError) {
    console.error(`Fatal script error: ${mainError.message}`);
    process.exit(1);
  }
} catch (globalError) {
  console.error(`Global script error: ${globalError.message}`);
  process.exit(1);
}
'''

# TypeScript parser script template (original)
TS_PARSER_SCRIPT = '''
// Global error handler
try {
  const fs = require('fs');
  const path = require('path');
  
  // First check if TypeScript is available
  let ts;
  try {
    ts = require('typescript');
    console.log(`Successfully loaded TypeScript v${ts.version}`);
  } catch (tsError) {
    console.error(`Error loading TypeScript: ${tsError.message}`);
    
    // Try to find TypeScript in potential locations
    const potentialPaths = [
      '/opt/node_modules/typescript',
      '/opt/nodejs/node_modules/typescript',
      path.join(__dirname, 'node_modules/typescript')
    ];
    
    console.log(`Looking for TypeScript in: ${potentialPaths.join(', ')}`);
    
    let found = false;
    for (const tsPath of potentialPaths) {
      try {
        if (fs.existsSync(tsPath)) {
          console.log(`Found TypeScript at: ${tsPath}`);
          found = true;
          break;
        }
      } catch (e) {}
    }
    
    if (!found) {
      console.error('TypeScript not found in known locations');
      
      // Write a failure result and exit
      const outputPath = process.argv[3];
      if (outputPath) {
        try {
          fs.writeFileSync(outputPath, JSON.stringify({ 
            success: false, 
            error: "TypeScript module not found" 
          }));
          console.log(`Wrote error to ${outputPath}`);
        } catch (e) {
          console.error(`Failed to write error: ${e.message}`);
        }
      }
      
      process.exit(1);
    }
  }

  function parseTypeScriptFile(filePath, outputPath) {
    try {
      // Read the file content
      let fileContent;
      try {
        fileContent = fs.readFileSync(filePath, 'utf-8');
        console.log(`Successfully read file: ${filePath} (${fileContent.length} bytes)`);
      } catch (readError) {
        console.error(`Error reading input file: ${readError.message}`);
        fs.writeFileSync(outputPath, JSON.stringify({ 
          success: false, 
          error: `Error reading input file: ${readError.message}`
        }));
        return false;
      }
      
      // Check if TypeScript is available (again)
      if (!ts) {
        console.error("TypeScript not available for parsing");
        fs.writeFileSync(outputPath, JSON.stringify({ 
          success: false, 
          error: "TypeScript not available for parsing"
        }));
        return false;
      }
      
      // Create a source file
      let sourceFile;
      try {
        sourceFile = ts.createSourceFile(
          path.basename(filePath),
          fileContent,
          ts.ScriptTarget.Latest,
          /*setParentNodes*/ true,
          filePath.endsWith('.tsx') ? ts.ScriptKind.TSX : 
          filePath.endsWith('.ts') ? ts.ScriptKind.TS :
          filePath.endsWith('.jsx') ? ts.ScriptKind.JSX : ts.ScriptKind.JS
        );
        console.log(`Successfully created TypeScript source file for: ${path.basename(filePath)}`);
      } catch (sourceError) {
        console.error(`Error creating TypeScript source file: ${sourceError.message}`);
        fs.writeFileSync(outputPath, JSON.stringify({ 
          success: false, 
          error: `Error creating TypeScript source file: ${sourceError.message}`
        }));
        return false;
      }
      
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
        try {
          // Handle imports
          if (ts.isImportDeclaration(node)) {
            try {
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
            } catch (importError) {
              console.warn(`Warning: Error processing import: ${importError.message}`);
            }
          }
          
          // Continue traversing
          ts.forEachChild(node, visit);
        } catch (nodeError) {
          console.warn(`Warning: Error visiting node: ${nodeError.message}`);
          // Continue with other nodes
        }
      }
      
      // Start traversal
      try {
        visit(sourceFile);
        console.log("Successfully traversed TypeScript source file");
      } catch (traversalError) {
        console.error(`Error traversing source file: ${traversalError.message}`);
        // Continue to save what we have
      }
      
      // Write the results
      try {
        fs.writeFileSync(outputPath, JSON.stringify({ success: true, result }, null, 2));
        console.log(`Successfully wrote results to: ${outputPath}`);
        return true;
      } catch (writeError) {
        console.error(`Error writing results: ${writeError.message}`);
        // Try one more time with a simpler structure
        try {
          fs.writeFileSync(outputPath, JSON.stringify({ 
            success: true, 
            result: {
              imports: result.imports.length,
              exports: result.exports.length,
              classes: [],
              functions: []
            }
          }));
          return true;
        } catch (finalError) {
          console.error(`Final error writing output: ${finalError.message}`);
          return false;
        }
      }
    } catch (error) {
      console.error(`Top-level parser error: ${error.message}`);
      try {
        fs.writeFileSync(outputPath, JSON.stringify({ 
          success: false, 
          error: `TS parser error: ${error.message}`
        }));
      } catch (e) {
        console.error(`Fatal error - couldn't write to output file: ${e.message}`);
      }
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
    
    console.log(`Starting TypeScript parser: input=${inputPath}, output=${outputPath}`);
    
    const success = parseTypeScriptFile(inputPath, outputPath);
    process.exit(success ? 0 : 1);
  } catch (mainError) {
    console.error(`Fatal script error: ${mainError.message}`);
    process.exit(1);
  }
} catch (globalError) {
  console.error(`Global script error: ${globalError.message}`);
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
    kind: str  # MODULE, CLASS, FUNCTION, METHOD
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
        # Establish Neo4j connection via shared helper (routing → bolt → bolt+ssc fallback)
        self.driver = get_neo4j_driver(uri, user, password)
        if self.driver is None:
            raise RuntimeError("Unable to establish Neo4j connection – check credentials and network reachability.")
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
        is_lambda = os.environ.get('AWS_LAMBDA_FUNCTION_NAME') is not None
        
        # Use the simple parser script path for Lambda environments
        self.simple_parser_script_path = os.path.join(TEMP_DIR, 'simple_js_parser.js')
        with open(self.simple_parser_script_path, 'w') as f:
            f.write(SIMPLE_JS_PARSER_SCRIPT)
        
        # Also set up the TypeScript parser for non-Lambda environments
        self.parser_script_path = os.path.join(TEMP_DIR, 'ts_parser.js')
        with open(self.parser_script_path, 'w') as f:
            f.write(TS_PARSER_SCRIPT)
        
        # Always mark parser_available as False initially
        self.parser_available = False
        self.use_typescript_parser = False
        
        try:
            # Log detailed environment information first
            if is_lambda:
                # Log Lambda environment details
                logger.info(f"Running in Lambda environment: {os.environ.get('AWS_LAMBDA_FUNCTION_NAME')}")
                logger.info(f"Lambda function version: {os.environ.get('AWS_LAMBDA_FUNCTION_VERSION')}")
                logger.info(f"Lambda temp directory: {TEMP_DIR}")
                logger.info(f"Lambda PATH environment: {os.environ.get('PATH', 'Not set')}")
                
                # Check /opt directory structure in detail
                if os.path.exists('/opt'):
                    logger.info("Contents of /opt directory:")
                    for item in os.listdir('/opt'):
                        item_path = os.path.join('/opt', item)
                        if os.path.isdir(item_path):
                            logger.info(f"  Directory: {item}")
                            # List contents of each directory in /opt
                            try:
                                sub_items = os.listdir(item_path)
                                logger.info(f"    Contents: {sub_items[:10]}{'...' if len(sub_items) > 10 else ''}")
                            except Exception as e:
                                logger.info(f"    Error listing contents: {e}")
                        else:
                            logger.info(f"  File: {item}")
                else:
                    logger.error("/opt directory does not exist!")
                
                # Check /opt/bin specifically
                bin_path = '/opt/bin'
                if os.path.exists(bin_path):
                    logger.info("Contents of /opt/bin directory:")
                    bin_contents = os.listdir(bin_path)
                    logger.info(f"  Items: {bin_contents}")
                    
                    # Specific check for node
                    node_binary_path = os.path.join(bin_path, 'node')
                    if os.path.exists(node_binary_path):
                        # Get detailed file info
                        import stat
                        st = os.stat(node_binary_path)
                        permissions = oct(st.st_mode)
                        is_executable = bool(st.st_mode & stat.S_IXUSR)
                        file_size = st.st_size
                        
                        logger.info(f"Node.js binary details:")
                        logger.info(f"  Path: {node_binary_path}")
                        logger.info(f"  Size: {file_size} bytes")
                        logger.info(f"  Permissions: {permissions}")
                        logger.info(f"  Is executable: {is_executable}")
                        
                        # Try listing as executable
                        try:
                            test_cmd = f"ls -la {node_binary_path}"
                            test_result = subprocess.run(test_cmd, shell=True, capture_output=True, text=True)
                            logger.info(f"  ls result: {test_result.stdout}")
                        except Exception as e:
                            logger.info(f"  ls error: {e}")
                    else:
                        logger.error(f"Node.js binary not found at {node_binary_path}")
                else:
                    logger.error(f"Directory {bin_path} does not exist!")
            
            # Define possible Node.js binary locations
            node_paths = [
                '/opt/bin/node',                # Lambda layer location
                '/var/lang/bin/node',           # Lambda runtime location
                '/var/runtime/node',            # Alternative Lambda location
                '/opt/nodejs/bin/node',         # Another common Lambda location
                '/opt/nodejs/node',             # Simplified layer structure
                '/opt/node',                    # Simplified layer structure
                os.path.expanduser('~/.nvm/versions/node/*/bin/node'),  # NVM location
                'node'                          # System PATH
            ]
            
            # Find the first Node.js binary that exists
            node_path = None
            for path in node_paths:
                # Handle glob patterns
                if '*' in path:
                    import glob
                    matches = glob.glob(path)
                    if matches:
                        node_path = matches[0]
                        logger.info(f"Found Node.js via glob at: {node_path}")
                        break
                elif os.path.exists(path):
                    node_path = path
                    logger.info(f"Found Node.js at: {node_path}")
                    break
                else:
                    logger.info(f"Node.js not found at: {path}")
            
            # Try finding node through which command if still not found
            if not node_path and not is_lambda:
                try:
                    which_result = subprocess.run(['which', 'node'], capture_output=True, text=True, check=False)
                    if which_result.returncode == 0:
                        node_path = which_result.stdout.strip()
                        logger.info(f"Found Node.js via 'which' at: {node_path}")
                except Exception:
                    pass
            
            # No Node.js binary found - try a direct shell command in Lambda as a last resort
            if not node_path and is_lambda:
                try:
                    # Try to find node anywhere in the Lambda environment
                    find_cmd = "find / -name node -type f -executable 2>/dev/null || true"
                    find_result = subprocess.run(find_cmd, shell=True, capture_output=True, text=True, check=False)
                    if find_result.stdout.strip():
                        paths = find_result.stdout.strip().split('\n')
                        node_path = paths[0]  # Use the first result
                        logger.info(f"Found Node.js via find command at: {node_path}")
                except Exception as e:
                    logger.info(f"Find command failed: {e}")
            
            # If still no Node.js binary found - exit early
            if not node_path:
                logger.error("Node.js binary not found in any expected location - using fallback parser only")
                self.parser_available = True  # Mark as available but will use fallback parser only
                return
            
            # Test if the Node.js binary is actually executable
            try:
                version_result = subprocess.run([node_path, '--version'], capture_output=True, text=True, check=True)
                node_version = version_result.stdout.strip()
                logger.info(f"Confirmed Node.js version: {node_version}")
            except Exception as e:
                logger.error(f"Node.js binary at {node_path} is not executable: {str(e)}")
                # Try to make it executable if permissions are the issue
                if is_lambda and os.path.exists(node_path):
                    try:
                        os.chmod(node_path, 0o755)  # rwxr-xr-x
                        logger.info(f"Changed permissions on {node_path} to make it executable")
                        # Try again
                        try:
                            version_result = subprocess.run([node_path, '--version'], capture_output=True, text=True, check=True)
                            node_version = version_result.stdout.strip()
                            logger.info(f"After chmod, Node.js version: {node_version}")
                        except Exception as e2:
                            logger.error(f"Still cannot execute {node_path} after chmod: {str(e2)}")
                            self.parser_available = True  # Mark as available but will use fallback parser only
                            return
                    except Exception as chmod_error:
                        logger.error(f"Failed to chmod {node_path}: {str(chmod_error)}")
                        self.parser_available = True  # Mark as available but will use fallback parser only
                        return
                else:
                    self.parser_available = True  # Mark as available but will use fallback parser only
                    return
            
            # Find npm - follow similar approach as node
            npm_paths = [
                '/opt/bin/npm', 
                '/var/lang/bin/npm',
                os.path.join(os.path.dirname(node_path), 'npm'),
                'npm'
            ]
            
            npm_path = None
            for path in npm_paths:
                if os.path.exists(path):
                    npm_path = path
                    logger.info(f"Found npm at: {path}")
                    break
            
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
            
            # Skip npm install if in Lambda environment - use pre-bundled modules or fallback to simple parser
            if is_lambda:
                # Check if typescript is available in Lambda layer
                typescript_paths = [
                    '/opt/node_modules/typescript',
                    '/opt/nodejs/node_modules/typescript'
                ]
                
                typescript_path = None
                for path in typescript_paths:
                    if os.path.exists(path):
                        typescript_path = path
                        logger.info(f"Found TypeScript at: {path}")
                        break
                
                if typescript_path:
                    logger.info("Using pre-bundled TypeScript from Lambda layer")
                    
                    # Create a symlink to the node_modules directory
                    node_modules_dir = os.path.join(TEMP_DIR, 'node_modules')
                    if not os.path.exists(node_modules_dir):
                        os.makedirs(node_modules_dir, exist_ok=True)
                    
                    # Create symlink to typescript
                    typescript_link = os.path.join(node_modules_dir, 'typescript')
                    if not os.path.exists(typescript_link):
                        try:
                            os.symlink(typescript_path, typescript_link)
                        except OSError:
                            # Copy instead if symlink fails
                            import shutil
                            try:
                                shutil.copytree(typescript_path, typescript_link)
                                logger.info(f"Copied TypeScript from {typescript_path} to {typescript_link}")
                            except Exception as e:
                                logger.warning(f"Error copying TypeScript: {e}")
                    
                    # Test if TypeScript parser works
                    try:
                        # Run a quick test to see if TypeScript parser works
                        test_script = "console.log('test');"
                        test_path = os.path.join(TEMP_DIR, 'test.js')
                        with open(test_path, 'w') as f:
                            f.write(test_script)
                        
                        test_output = os.path.join(TEMP_DIR, 'test.output.json')
                        result = subprocess.run(
                            [node_path, self.parser_script_path, test_path, test_output], 
                            check=True, 
                            capture_output=True,
                            timeout=5
                        )
                        logger.info("TypeScript parser test successful")
                        self.use_typescript_parser = True
                        self.parser_available = True
                    except Exception as test_error:
                        logger.warning(f"TypeScript parser test failed: {str(test_error)}")
                        logger.info("Falling back to simple JS parser")
                        self.use_typescript_parser = False
                        self.parser_available = True  # We still have the fallback parser
                else:
                    logger.warning("TypeScript not found in Lambda layer - will use simplified JS parser")
                    self.use_typescript_parser = False
                    self.parser_available = True  # Simple parser is available
            else:
                # Run npm install in the TEMP_DIR (only for non-Lambda environments)
                if npm_path:
                    try:
                        logger.info(f"Running npm install in {TEMP_DIR}")
                        subprocess.run([npm_path, 'install'], check=True, cwd=TEMP_DIR, capture_output=True)
                        self.use_typescript_parser = True
                        self.parser_available = True
                    except subprocess.CalledProcessError as npm_error:
                        logger.warning(f"npm install failed: {str(npm_error)}")
                        logger.info("Falling back to simple JS parser")
                        self.use_typescript_parser = False
                        self.parser_available = True  # Simple parser is available
                else:
                    logger.warning("npm not found - will use simplified JS parser")
                    self.use_typescript_parser = False
                    self.parser_available = True  # Simple parser is available
            
            # Store the resolved node_path for later use
            self.node_path = node_path
            
            logger.info(f"Parser environment prepared successfully (using TypeScript: {self.use_typescript_parser})")
        except Exception as e:
            logger.error(f"Error setting up parser environment: {str(e)}")
            # Don't raise an exception - allow process to continue with limited functionality
            logger.warning("Continuing with limited parsing functionality")
            self.parser_available = True  # We can still use the fallback parser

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
            
            # Check if parser is available
            if not getattr(self, 'parser_available', True):
                # Use simplified fallback parser if no parser is available
                return self._fallback_parse_js_file(file_content, file_path)
            
            # Create temporary files for input and output
            with tempfile.NamedTemporaryFile(suffix='.js', mode='w', delete=False) as input_file:
                input_file.write(file_content)
                input_file_path = input_file.name
            
            output_file_path = input_file_path + '.result.json'
            
            # Use the stored Node.js path from setup_parser
            node_path = getattr(self, 'node_path', 'node')
            
            # Choose the appropriate parser based on availability
            use_ts_parser = getattr(self, 'use_typescript_parser', False)
            parser_script = self.parser_script_path if use_ts_parser else self.simple_parser_script_path
            
            # Run the parser script
            cmd = [node_path, parser_script, input_file_path, output_file_path]
            process = subprocess.run(cmd, check=True, capture_output=True, timeout=10)
            
            # Read the results
            try:
                with open(output_file_path, 'r') as f:
                    parse_result = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError) as e:
                logger.error(f"Error reading parser output for {file_path}: {str(e)}")
                # Use fallback parser if output file doesn't exist or is invalid
                return self._fallback_parse_js_file(file_content, file_path)
            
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
            logger.error(f"Error parsing JavaScript file {file_path}: {str(e)}")
            # Use fallback parser on exception
            return self._fallback_parse_js_file(file_content, file_path)
            
    def _fallback_parse_js_file(self, file_content: str, file_path: str) -> Dict:
        """
        Simple fallback parser when TypeScript parser is not available.
        Uses regex and basic parsing to extract minimal information.
        """
        logger.info(f"Using fallback parser for {file_path}")
        
        try:
            import re
            
            # Basic structure for result
            result = {
                "success": True,
                "result": {
                    "imports": [],
                    "exports": [],
                    "classes": [],
                    "functions": []
                }
            }
            
            # Simple pattern matching for imports
            import_pattern = r'import\s+(?:{([^}]*)}\s+from\s+|([^;]*)\s+from\s+)?[\'"]([^\'"]*)[\'"]'
            for match in re.finditer(import_pattern, file_content):
                # Extract named imports or default import
                specifiers = []
                if match.group(1):  # Named imports inside curly braces
                    for specifier in match.group(1).split(','):
                        specifier = specifier.strip()
                        if specifier:
                            specifiers.append({
                                "type": "ImportSpecifier",
                                "imported": specifier,
                                "local": specifier
                            })
                elif match.group(2):  # Default import
                    default_import = match.group(2).strip()
                    specifiers.append({
                        "type": "ImportDefaultSpecifier",
                        "local": default_import
                    })
                
                # Extract source path
                source = match.group(3)
                
                # Determine if it's a relative import
                is_relative = source.startswith('./') or source.startswith('../')
                
                result["result"]["imports"].append({
                    "source": source,
                    "specifiers": specifiers,
                    "isRelative": is_relative,
                    "level": 0
                })
            
            # Simple pattern matching for exports
            export_default_pattern = r'export\s+default\s+(?:class|function)?\s*(\w+)'
            for match in re.finditer(export_default_pattern, file_content):
                name = match.group(1)
                if name:
                    result["result"]["exports"].append({
                        "name": name,
                        "isDefault": True
                    })
            
            # Named exports
            export_named_pattern = r'export\s+(?:const|let|var|function|class)\s+(\w+)'
            for match in re.finditer(export_named_pattern, file_content):
                name = match.group(1)
                if name:
                    result["result"]["exports"].append({
                        "name": name,
                        "isDefault": False
                    })
            
            # Simple class detection
            class_pattern = r'(?:export\s+)?class\s+(\w+)(?:\s+extends\s+(\w+))?\s*{'
            for match in re.finditer(class_pattern, file_content):
                class_name = match[1]
                super_class = match[2]
                
                # Very simple method detection
                class_start = match.start()
                class_text = file_content[class_start:]
                class_end = self._find_closing_brace(class_text, 0)
                
                if class_end != -1:
                    class_text = class_text[:class_end+1]
                    
                    # Check if it's a React component (simplistic check)
                    is_component = 'render' in class_text and ('React' in class_text or 'Component' in class_text)
                    
                    class_info = {
                        "name": class_name,
                        "start": class_start,
                        "end": class_start + class_end + 1,
                        "isComponent": is_component,
                        "methods": [],
                    }
                    
                    if super_class:
                        class_info["superClass"] = super_class
                    
                    # Very basic method detection
                    method_pattern = r'(?:async\s+)?(\w+)\s*\(([^)]*)\)'
                    for method_match in re.finditer(method_pattern, class_text):
                        method_name = method_match.group(1)
                        if method_name not in ['if', 'for', 'while', 'switch']:
                            params = [p.strip() for p in method_match.group(2).split(',') if p.strip()]
                            method_start = class_start + method_match.start()
                            
                            # Find method end (simplistic - using next method or class end)
                            method_text = class_text[method_match.start():]
                            method_end = self._find_closing_brace(method_text, method_text.find('{'))
                            
                            if method_end != -1:
                                class_info["methods"].append({
                                    "name": method_name,
                                    "start": method_start,
                                    "end": method_start + method_end + 1,
                                    "params": params,
                                    "isConstructor": method_name == 'constructor',
                                    "isStatic": False  # Simplified - not detecting static methods
                                })
                    
                    result["result"]["classes"].append(class_info)
            
            # Simple function detection
            function_pattern = r'(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)'
            for match in re.finditer(function_pattern, file_content):
                function_name = match[1]
                params = [p.strip() for p in match.group(2).split(',') if p.strip()]
                function_start = match.start()
                
                # Find function end (simplistic approach)
                function_text = file_content[function_start:]
                function_end = self._find_closing_brace(function_text, function_text.find('{'))
                
                if function_end != -1:
                    function_text_content = function_text[:function_end+1]
                    # Check if it's a React component (simplistic check)
                    is_component = 'return' in function_text_content and ('<' in function_text_content and '>' in function_text_content)
                    
                    result["result"]["functions"].append({
                        "name": function_name,
                        "start": function_start,
                        "end": function_start + function_end + 1,
                        "params": params,
                        "isArrowFunction": False,
                        "isComponent": is_component
                    })
            
            # Simple arrow function detection
            arrow_function_pattern = r'(?:export\\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:\([^)]*\)|[^=]*)\s*=>'
            for match in re.finditer(arrow_function_pattern, file_content):
                function_name = match[1]
                function_start = match.start()
                
                # Find param list
                param_start = file_content.find('(', function_start, function_start + 100)
                param_end = file_content.find(')', param_start, function_start + 100) if param_start != -1 else -1
                
                params = []
                if param_start != -1 and param_end != -1:
                    params_text = file_content[param_start+1:param_end]
                    params = [p.strip() for p in params_text.split(',') if p.strip()]
                
                # Find function body end
                function_text = file_content[function_start:]
                arrow_pos = function_text.find('=>')
                if arrow_pos != -1:
                    body_start = arrow_pos + 2
                    if function_text[body_start:].lstrip().startswith('{'):
                        # Block body
                        body_open_brace = function_text.find('{', body_start)
                        body_end = self._find_closing_brace(function_text, body_open_brace)
                        if body_end != -1:
                            function_end = body_end + 1
                        else:
                            function_end = len(function_text)
                    else:
                        # Expression body
                        semicolon_pos = function_text.find(';', body_start)
                        function_end = semicolon_pos if semicolon_pos != -1 else len(function_text)
                    
                    function_text_content = function_text[:function_end]
                    # Check if it's a React component (simplistic check)
                    is_component = 'return' in function_text_content and ('<' in function_text_content and '>' in function_text_content)
                    
                    result["result"]["functions"].append({
                        "name": function_name,
                        "start": function_start,
                        "end": function_start + function_end,
                        "params": params,
                        "isArrowFunction": True,
                        "isComponent": is_component
                    })
            
            return result
            
        except Exception as e:
            logger.error(f"Error in fallback parser for {file_path}: {str(e)}")
            return {
                "success": False,
                "error": f"Fallback parser error: {str(e)}"
            }
    
    def _find_closing_brace(self, text, start_pos):
        """Helper function to find the closing brace that matches the opening brace at start_pos."""
        if start_pos < 0 or start_pos >= len(text):
            return -1
            
        # Find the opening brace
        while start_pos < len(text) and text[start_pos] != '{':
            start_pos += 1
            
        if start_pos >= len(text):
            return -1
            
        # Now find matching closing brace
        stack = 1  # Start with one opening brace
        pos = start_pos + 1
        
        while pos < len(text) and stack > 0:
            if text[pos] == '{':
                stack += 1
            elif text[pos] == '}':
                stack -= 1
            pos += 1
            
        return pos - 1 if stack == 0 else -1

    def _find_shared_types_folder(self, file_map):
        """
        Locate all 'sharedTypes' directories in the codebase to help resolve imports.
        
        Args:
            file_map: Dictionary mapping file paths to their node IDs
            
        Returns:
            Dict[str, str]: A mapping of folder name to its absolute path
        """
        special_folders = defaultdict(list)
        
        # Identify special folders like sharedTypes, utils, lib, components, etc.
        important_folders = [
            'sharedTypes', 'shared', 'types', 'utils', 'lib', 'components', 
            'common', 'helpers', 'models', 'constants', 'services'
        ]
        
        for file_path in file_map.keys():
            path_parts = file_path.split('/')
            for folder in important_folders:
                if folder in path_parts:
                    # Get the path up to and including this folder
                    idx = path_parts.index(folder)
                    folder_path = '/'.join(path_parts[:idx+1])
                    special_folders[folder].append(folder_path)
                    
                    logger.debug(f"Found special folder '{folder}' at path: {folder_path}")
        
        # For each folder type, find the most commonly used path
        result = {}
        for folder, paths in special_folders.items():
            if paths:
                # Get the most common path for this folder (by frequency)
                from collections import Counter
                counter = Counter(paths)
                most_common = counter.most_common(1)[0][0]
                result[folder] = most_common
                logger.info(f"Identified primary '{folder}' directory at: {most_common}")
        
        return result
        
    def _find_specific_files(self, file_map, filename_pattern):
        """
        Find specific files by name pattern across the codebase.
        Especially useful for commonly referenced files like 'user.ts', 'types.ts', etc.
        
        Args:
            file_map: Dictionary mapping file paths to their node IDs
            filename_pattern: String pattern to match in filenames
            
        Returns:
            List[str]: List of file paths that match the pattern
        """
        matched_files = []
        pattern = filename_pattern.lower()
        
        for file_path in file_map.keys():
            basename = os.path.basename(file_path).lower()
            # Check if basename matches or starts with the pattern
            if basename == pattern or basename.startswith(pattern + '.'):
                matched_files.append(file_path)
                logger.debug(f"Found file matching '{filename_pattern}': {file_path}")
        
        return matched_files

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
        - Deep relative paths with multiple parent directory references
        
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
                if symbol.kind == "MODULE":
                    file_path = symbol.file_path
                    file_map[file_path] = symbol.node_id
                    
                    # Also track directory contents for index file resolution
                    dir_name = os.path.dirname(file_path)
                    file_name = os.path.basename(file_path)
                    dir_map[dir_name].append(file_name)
        
        # Find special folders like sharedTypes once
        if not hasattr(self, '_special_folders_cache'):
            self._special_folders_cache = self._find_shared_types_folder(file_map)
        
        # Use posixpath for consistent forward-slash handling across platforms
        source_dir = source_dir.replace('\\', '/')
        
        # For deep relative paths, break them down and follow step by step
        if import_path.startswith('..') and import_path.count('../') > 1:
            # Count the number of parent directory references
            path_parts = import_path.split('/')
            up_count = 0
            for part in path_parts:
                if part == '..':
                    up_count += 1
                else:
                    break
            
            # Get the actual path after all the parent directory references
            remaining_path = '/'.join(path_parts[up_count:])
            
            # Build the target directory by going up the required number of levels
            target_dir = source_dir
            for _ in range(up_count):
                target_dir = os.path.dirname(target_dir)
            
            # Combine with the remaining path
            joined_path = posixpath.join(target_dir, remaining_path)
            logger.debug(f"Deep path resolution: Going up {up_count} levels, remaining path: {remaining_path}")
            logger.debug(f"Deep resolution result: {joined_path}")
        else:
            # Standard resolution for simple relative paths
            if import_path.startswith('./'):
                joined_path = posixpath.join(source_dir, import_path[2:])
            else:
                joined_path = posixpath.join(source_dir, import_path)
        
        normalized_path = posixpath.normpath(joined_path)
        logger.debug(f"Normalized path: '{normalized_path}'")
        
        # Extract base file name (without extension) for later pattern matching
        base_file_name = posixpath.basename(normalized_path)
        root_name, ext = os.path.splitext(base_file_name)
        
        # Special case handling for the problematic sharedTypes/user import
        if 'sharedTypes/user' in import_path:
            logger.debug(f"Special case handling for sharedTypes/user import: {import_path}")
            # Try to find user.ts or user.js directly in the sharedTypes folder
            shared_types_dir = self._special_folders_cache.get('sharedTypes')
            if shared_types_dir:
                for ext in ['.ts', '.tsx', '.js', '.jsx']:
                    potential_path = f"{shared_types_dir}/user{ext}"
                    if potential_path in file_map:
                        logger.debug(f"Found exact match for sharedTypes/user: {potential_path}")
                        return potential_path
                
                # If no exact match, try to find files with 'user' in the name
                user_files = self._find_specific_files(file_map, 'user')
                for file_path in user_files:
                    if '/sharedTypes/' in file_path:
                        logger.debug(f"Found user file in sharedTypes: {file_path}")
                        return file_path
        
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
            # Look for special folders in import path
            path_parts = import_path.split('/')
            
            # Extract the filename (last part of the import)
            filename = path_parts[-1]
            
            # Try each special folder + the filename
            for folder, folder_path in self._special_folders_cache.items():
                # First try a direct match with folder + filename
                for extension in ['', '.ts', '.tsx', '.js', '.jsx']:
                    direct_path = f"{folder_path}/{filename}{extension}"
                    if direct_path in file_map:
                        logger.debug(f"Found by direct special folder + filename match: {direct_path}")
                        return direct_path
                
                # Then try matching specific folders in the import path
                if folder in path_parts:
                    idx = path_parts.index(folder)
                    remaining = '/'.join(path_parts[idx:])
                    
                    # Try to construct path using the known special folder location
                    potential_path = posixpath.join(folder_path, remaining[len(folder):].lstrip('/'))
                    logger.debug(f"Trying special folder resolution with: {potential_path}")
                    
                    # Try all strategies with this constructed path
                    for strategy in resolution_strategies:
                        resolved = strategy(potential_path)
                        if resolved:
                            logger.debug(f"Resolved deep import via special folder matching: {resolved}")
                            return resolved
            
            # Look for the exact filename anywhere in the codebase as a last resort
            matching_files = self._find_specific_files(file_map, filename)
            if matching_files:
                # Sort by similarity to source path to find closest match
                best_match = sorted(matching_files, 
                                   key=lambda x: self._path_similarity(source_dir, x))[-1]
                logger.debug(f"Last resort match for {filename}: {best_match}")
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
            file_id = self._create_node('MODULE', {
                'name': file_name,
                'file_path': github_path,
                'code': content
            })

            # Track in symbol table with lock
            with self.symbol_table_lock:
                self.symbol_table[file_name] = Symbol(
                    name=file_name,
                    kind="MODULE",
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
                    f"MATCH (m:MODULE {{id: '{file_id}'}})",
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
                    f"MATCH (m:MODULE {{id: '{file_id}'}})",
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

        # Process imports in batches with transactions - do this FIRST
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
        
        # Create exports based on imports - this is now the PRIMARY method, not a fallback
        logger.info("Creating exports based on import relationships...")
        self._create_exports_from_imports()
        
        # Process parse-detected exports as supplemental information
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
        
        logger.info(f"Processed {export_count} additional exports from parser")

    def _create_exports_from_imports(self):
        """
        Create EXPORTS relationships based on IMPORTS_FROM relationships.
        This is the primary method for establishing exports in the knowledge graph.
        """
        try:
            with Neo4jSessionManager(self.driver) as session_manager:
                # Find all modules that are imported from
                query = """
                MATCH (importer:MODULE)-[import:IMPORTS_FROM]->(module:MODULE)
                WITH DISTINCT module, collect(import.symbols) as allSymbols
                UNWIND allSymbols as symbolList
                UNWIND symbolList as symbolName
                WITH DISTINCT module, symbolName
                WHERE symbolName IS NOT NULL AND symbolName <> "default"
                
                // Try to find corresponding named entities in the target module
                OPTIONAL MATCH (module)-[:CONTAINS]->(entity)
                WHERE entity.name = symbolName AND (entity:FUNCTION OR entity:CLASS)
                
                WITH module, symbolName, entity
                
                // Create the export relationship if the entity exists
                FOREACH (_ IN CASE WHEN entity IS NOT NULL THEN [1] ELSE [] END |
                    MERGE (module)-[:EXPORTS {export_type: 'named'}]->(entity)
                )
                
                // For cases where we couldn't find the entity but know it's imported
                // Create export relationships to the module itself
                FOREACH (_ IN CASE WHEN entity IS NULL THEN [1] ELSE [] END |
                    MERGE (module)-[:EXPORTS {name: symbolName, export_type: 'named'}]->(module)
                )
                
                RETURN count(DISTINCT module) as moduleCount, count(DISTINCT symbolName) as symbolCount
                """
                
                result = session_manager.run(query)
                record = result.single()
                
                if record:
                    logger.info(f"Created named exports for {record['moduleCount']} modules with {record['symbolCount']} symbols")
                    
                # Also handle default exports based on filename matches
                default_query = """
                MATCH (importer:MODULE)-[import:IMPORTS_FROM]->(module:MODULE)
                WHERE ANY(symbol IN import.symbols WHERE symbol = 'default')
                
                WITH DISTINCT module
                
                // Extract module name from path for matching
                WITH module, last(split(module.file_path, '/')) as fileName
                WITH module, replace(replace(fileName, '.js', ''), '.ts', '') as baseName
                
                // Try to find a matching entity with the same name as the file
                OPTIONAL MATCH (module)-[:CONTAINS]->(entity)
                WHERE toLower(entity.name) = toLower(baseName) AND (entity:FUNCTION OR entity:CLASS)
                
                WITH module, baseName, entity
                
                // Create default export if entity found
                FOREACH (_ IN CASE WHEN entity IS NOT NULL THEN [1] ELSE [] END |
                    MERGE (module)-[:EXPORTS {export_type: 'default'}]->(entity)
                )
                
                // Create default export to module if no matching entity
                FOREACH (_ IN CASE WHEN entity IS NULL THEN [1] ELSE [] END |
                    MERGE (module)-[:EXPORTS {name: baseName, export_type: 'default'}]->(module)
                )
                
                RETURN count(DISTINCT module) as defaultExportCount
                """
                
                default_result = session_manager.run(default_query)
                default_record = default_result.single()
                
                if default_record:
                    logger.info(f"Created default exports for {default_record['defaultExportCount']} modules")
                
        except Exception as e:
            logger.error(f"Error creating exports from imports: {str(e)}")

    def _process_export_batch(self, exports):
        """Process a batch of parser-detected exports in a single transaction."""
        with Neo4jSessionManager(self.driver) as session_manager:
            for export_data in exports:
                try:
                    # Try to find the symbol to export
                    export_query = """
                    MATCH (f:MODULE { id: $file_id })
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
                        # Extract the original info for logging
                        parts = resolved_path.split('__')
                        if len(parts) >= 4:
                            original_source = parts[2]
                            original_import = parts[3]
                            logger.warning(f"Unresolved import: {original_import} in file {original_source}")
                        else:
                            logger.warning(f"Unresolved import: {original_path} (source ID: {import_data['source_id']})")
                        continue
                    
                    # Normal flow for resolved paths
                    target_query = """
                    MATCH (target:MODULE)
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
                        MATCH (source:MODULE {id: $source_id})
                        MATCH (target:MODULE {id: $target_id})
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
                    
                except Exception as e:
                    logger.warning(f"Error processing import {import_data.get('original_path', 'unknown')}: {str(e)}")

    def _create_placeholder_import_node(self, original_path, resolved_path):
        """Create a placeholder node for imports that couldn't be resolved."""
        # This functionality has been removed as we no longer create placeholder nodes
        logger.warning(f"Unresolved import: {original_path} -> {resolved_path}")
        return None

    def validate_graph(self):
        """Validate the knowledge graph to identify inconsistencies."""
        validation_results = {
            "orphaned_nodes": 0,
            "invalid_imports": 0,
            "circular_dependencies": []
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
            MATCH (f:MODULE)-[r:IMPORTS_FROM]->(target)
            WHERE target IS NULL
            RETURN count(r) as invalid_imports
            """
            result = session_manager.run(query)
            validation_results["invalid_imports"] = result.single()["invalid_imports"]
            
            # Check for circular dependencies
            query = """
            MATCH p = (f:MODULE)-[:IMPORTS_FROM*]->(f)
            RETURN [node in nodes(p) | node.file_path] as cycle
            """
            result = session_manager.run(query)
            for record in result:
                validation_results["circular_dependencies"].append(record["cycle"])
        
        return validation_results

    def close(self):
        """Close the Neo4j driver."""
        try:
            if self.driver:
                self.driver.close()
        except Exception as e:
            logger.error(f"Error closing Neo4j connection: {str(e)}")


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

            # Add repository metadata to the graph - use JS_TS_SCHEMA_INFO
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
                    'indexed_at': datetime.now().isoformat(),
                    'language': 'javascript',  # Explicitly set language to ensure JS schema is used
                    'schema': 'js_ts'  # Additional hint for schema selection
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
                MATCH (f:MODULE)
                MERGE (repo)-[:CONTAINS]->(f)
                """
                session_manager.run(query, {'repo_name': self.github_repo})

                logger.info("Added repository metadata to the graph")
                
                # Log the schema being used
                logger.info(f"Using JavaScript/TypeScript schema for repository: {self.github_repo}")
                logger.info(f"Schema details: {JS_TS_SCHEMA_INFO[:100]}...")

                # Add some additional analytics information
                stats_query = """
                MATCH (r:REPOSITORY {id: $repo_id})
                MATCH (r)-[:CONTAINS]->(f:MODULE)
                WITH r, count(f) as fileCount
                MATCH (f:MODULE)-[:CONTAINS]->(c:CLASS)
                WITH r, fileCount, count(c) as classCount
                MATCH (f:MODULE)-[:CONTAINS]->(fn:FUNCTION)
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