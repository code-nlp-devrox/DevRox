import os
import ast
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Set, Optional, List, Any, Union

from github import Github
from github.GithubException import GithubException
from github.ContentFile import ContentFile
from neo4j import GraphDatabase

from codegraph.kg_gen_workflow.github_python_kg.up_workflow.codebase_indexer import CodebaseIndexer

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class GitHubRepoProcessor:
    """
    Processes GitHub repositories and creates a knowledge graph in Neo4j.
    
    This class can:
    1. Process an entire repository
    2. Process specific files changed in a PR
    3. Remove deleted files from the knowledge graph
    """

    def __init__(self, github_repo: str, github_token: str,
                 neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 branch: str = "main", clear_existing: bool = False):
        """
        Initialize the GitHub repository processor.
        
        Args:
            github_repo: GitHub repository name (owner/repo)
            github_token: GitHub API token
            neo4j_uri: Neo4j database URI
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
            branch: Branch to process
            clear_existing: Whether to clear existing data for this repo
        """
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

    def process(self) -> Dict[str, Any]:
        """
        Process the entire GitHub repository and create a knowledge graph.
        
        Returns:
            Dictionary with processing results
        """
        start_time = datetime.now()
        logger.info(f"Starting knowledge graph generation for {self.github_repo}")

        try:
            # Initialize GitHub API client
            g = Github(self.github_token)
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
            self._collect_repo_metadata(repo)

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

    def process_specific_files(self, changed_files: List[str], deleted_files: List[str]) -> Dict[str, Any]:
        """
        Process only specific files that were changed in a PR.
        
        Args:
            changed_files: List of file paths that were added or modified
            deleted_files: List of file paths that were deleted
            
        Returns:
            Dictionary with processing results
        """
        start_time = datetime.now()
        logger.info(f"Processing {len(changed_files)} changed files and {len(deleted_files)} deleted files for {self.github_repo}")

        try:
            # Initialize GitHub API client
            g = Github(self.github_token)
            repo = g.get_repo(self.github_repo)
            
            # Initialize the codebase indexer
            self.indexer = CodebaseIndexer(
                uri=self.neo4j_uri,
                user=self.neo4j_user,
                password=self.neo4j_password,
                project_root=self.github_repo
            )

            # Collect repository metadata if not available yet
            self._collect_repo_metadata(repo)

            # First, remove deleted files from the knowledge graph
            if deleted_files:
                self._remove_deleted_files(deleted_files)

            # Process each changed file
            if changed_files:
                self._process_changed_files(repo, changed_files)

                # Create REEXPORTS and DEPENDS_ON edges
                self.indexer.phase2_complete_edges()

            # Ensure all processed files are connected to the repository
            self._connect_files_to_repository(changed_files)

            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            logger.info(f"Knowledge graph updated successfully in {execution_time:.2f} seconds")

            return {
                "success": True,
                "repository": self.github_repo,
                "files_processed": len(changed_files),
                "files_deleted": len(deleted_files),
                "execution_time_seconds": execution_time
            }

        except Exception as e:
            logger.error(f"Error processing files: {str(e)}", exc_info=True)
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

    def _collect_repo_metadata(self, repo) -> None:
        """
        Collect metadata about the repository.
        
        Args:
            repo: GitHub repository object
        """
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
        logger.info(f"Collected metadata for repository: {repo.full_name}")

    def _process_repository_contents(self, repo) -> None:
        """
        Process all contents of the repository recursively.
        
        Args:
            repo: GitHub repository object
        """
        logger.info(f"Processing repository contents from branch: {self.branch}")
        self._process_directory(repo, "", "/")

    def _process_directory(self, repo, path: str, module_path: str) -> None:
        """
        Recursively process a directory in the repository.
        
        Args:
            repo: GitHub repository object
            path: Directory path
            module_path: Module path in dot notation
        """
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
                    self._process_file(content)

        except GithubException as e:
            logger.error(f"GitHub API error processing directory {path}: {str(e)}")
        except Exception as e:
            logger.error(f"Error processing directory {path}: {str(e)}")

    def _process_file(self, content_file: ContentFile) -> None:
        """
        Process a single file from the repository.
        
        Args:
            content_file: GitHub ContentFile object
        """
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

    def _process_changed_files(self, repo, changed_files: List[str]) -> None:
        """
        Process only the files that were changed in a PR.
        
        Args:
            repo: GitHub repository object
            changed_files: List of file paths that were changed
        """
        logger.info(f"Processing {len(changed_files)} changed files")
        
        for file_path in changed_files:
            try:
                # Skip non-text files and other files we don't want to index
                file_extension = os.path.splitext(file_path)[1].lower()
                if file_extension in ['.pyc', '.so', '.dll', '.exe', '.jpg', '.jpeg', '.png', '.gif']:
                    logger.debug(f"Skipping binary file: {file_path}")
                    continue
                
                # First, remove any existing nodes for this file to avoid duplicates
                self._remove_file_from_graph(file_path)
                
                # Get file content from GitHub
                try:
                    content_file = repo.get_contents(file_path, ref=self.branch)
                except GithubException as e:
                    logger.error(f"GitHub API error getting file {file_path}: {str(e)}")
                    continue
                
                # Skip very large files
                if content_file.size > 1 * 1024 * 1024:  # 1MB
                    logger.info(f"Skipping large file: {file_path} ({content_file.size} bytes)")
                    continue
                
                # Get file content
                try:
                    file_content = content_file.decoded_content.decode('utf-8')
                    
                    # Process based on file type
                    if file_extension == '.py':
                        self.indexer.process_python_file(file_content, file_path)
                    else:
                        self.indexer.process_non_python_file(file_content, file_path)
                        
                    logger.info(f"Processed file: {file_path}")
                    
                except UnicodeDecodeError:
                    logger.info(f"Skipping binary file: {file_path}")
                    
            except Exception as e:
                logger.error(f"Error processing file {file_path}: {str(e)}")

    def _remove_deleted_files(self, deleted_files: List[str]) -> None:
        """
        Remove deleted files from the knowledge graph.
        
        Args:
            deleted_files: List of file paths that were deleted
        """
        logger.info(f"Removing {len(deleted_files)} deleted files from knowledge graph")
        
        for file_path in deleted_files:
            try:
                self._remove_file_from_graph(file_path)
                logger.info(f"Removed deleted file from knowledge graph: {file_path}")
            except Exception as e:
                logger.error(f"Error removing file {file_path}: {e}")

    def _remove_file_from_graph(self, file_path: str) -> None:
        """
        Remove a file and all its nodes from the knowledge graph.
        
        Args:
            file_path: Path to the file
        """
        try:
            # Use the indexer's method to delete the node
            if hasattr(self.indexer, 'delete_node_by_path'):
                if self.indexer.delete_node_by_path(file_path):
                    logger.debug(f"Successfully removed file from graph: {file_path}")
                else:
                    logger.warning(f"Failed to remove file from graph: {file_path}")
            else:
                # Fallback to direct Neo4j queries if method doesn't exist
                with self.indexer.driver.session() as session:
                    # Remove module and its direct children
                    query = """
                    MATCH (m:MODULE {file_path: $file_path})
                    OPTIONAL MATCH (m)-[:CONTAINS]->(node)
                    DETACH DELETE m, node
                    """
                    session.run(query, {'file_path': file_path})
                    
                    # Remove class methods where the class is in this file
                    query = """
                    MATCH (c:CLASS {file_path: $file_path})-[:HAS_METHOD]->(method)
                    DETACH DELETE c, method
                    """
                    session.run(query, {'file_path': file_path})
                    
                    # Remove any orphaned methods
                    query = """
                    MATCH (m:METHOD)
                    WHERE m.file_path = $file_path AND NOT EXISTS((m)<-[:HAS_METHOD]-())
                    DETACH DELETE m
                    """
                    session.run(query, {'file_path': file_path})
                    
                    # Clean up symbol_table if file was known
                    module_name = self._get_module_name(file_path)
                    if module_name in self.indexer.symbol_table:
                        del self.indexer.symbol_table[module_name]
                    
                    # Clean up any keys in the symbol table that start with this module name
                    prefix = module_name + "."
                    for key in list(self.indexer.symbol_table.keys()):
                        if key.startswith(prefix):
                            del self.indexer.symbol_table[key]
                
                logger.debug(f"Removed file from graph using direct queries: {file_path}")
        except Exception as e:
            logger.error(f"Error removing file from graph {file_path}: {e}")
            raise

    def _connect_files_to_repository(self, file_paths: List[str]) -> None:
        """
        Connect processed files to the repository node.
        
        Args:
            file_paths: List of file paths to connect
        """
        try:
            # First, ensure the repository node exists
            repo_id = self._ensure_repository_node()
            
            # Connect each file to the repository
            with self.indexer.driver.session() as session:
                query = """
                MATCH (repo:REPOSITORY {id: $repo_id})
                MATCH (m:MODULE)
                WHERE m.file_path IN $file_paths
                MERGE (repo)-[:CONTAINS]->(m)
                """
                session.run(query, {'repo_id': repo_id, 'file_paths': file_paths})
                
                logger.info(f"Connected {len(file_paths)} files to repository node")
                
        except Exception as e:
            logger.error(f"Error connecting files to repository: {e}")
            raise

    def _ensure_repository_node(self) -> str:
        """
        Ensure the repository node exists and return its ID.
        
        Returns:
            Repository node ID
        """
        try:
            with self.indexer.driver.session() as session:
                # Check if repository node exists
                query = """
                MATCH (repo:REPOSITORY {name: $repo_name})
                RETURN repo.id as id
                """
                result = session.run(query, {'repo_name': self.github_repo})
                record = result.single()
                
                if record:
                    # Repository node exists
                    return record['id']
                else:
                    # Create repository node
                    return self._add_repo_metadata()
                    
        except Exception as e:
            logger.error(f"Error ensuring repository node: {e}")
            raise

    def _add_repo_metadata(self) -> str:
        """
        Add repository metadata to the graph.
        
        Returns:
            Repository node ID
        """
        try:
            # Create a unique ID for the repository
            repo_id = str(uuid.uuid4())
            
            # Add additional metadata from GitHub API
            properties = {
                'id': repo_id,
                'name': self.github_repo,
                'url': f"https://github.com/{self.github_repo}",
                'branch': self.branch,
                'indexed_at': datetime.now().isoformat()
            }
            
            # Add additional metadata from GitHub API
            properties.update(self.repo_metadata)
            
            # Create repository node
            with self.indexer.driver.session() as session:
                query = """
                MERGE (repo:REPOSITORY {name: $repo_name})
                ON CREATE SET repo = $props
                ON MATCH SET repo += $update_props
                RETURN repo.id as id
                """
                result = session.run(query, {
                    'repo_name': self.github_repo,
                    'props': properties,
                    'update_props': {
                        'indexed_at': properties['indexed_at'],
                        'branch': properties['branch']
                    }
                })
                record = result.single()
                
                if record:
                    repo_id = record['id']
                
                # Connect all modules to the repository
                query = """
                MATCH (repo:REPOSITORY {name: $repo_name})
                MATCH (m:MODULE)
                MERGE (repo)-[:CONTAINS]->(m)
                """
                session.run(query, {'repo_name': self.github_repo})
                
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
                
                logger.info(f"Added repository metadata to the graph for {self.github_repo}")
                return repo_id
                
        except Exception as e:
            logger.error(f"Error adding repository metadata: {e}")
            raise

    def _clear_existing_data(self) -> None:
        """
        Clear existing data for this repository in Neo4j.
        """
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

    def _get_module_name(self, file_path: str) -> str:
        """
        Convert GitHub file path to module name.
        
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


# For local testing
if __name__ == "__main__":
    import sys
    import argparse
    
    # Configure basic logging
    logging.basicConfig(level=logging.INFO)
    
    parser = argparse.ArgumentParser(description='Process GitHub repository into knowledge graph')
    parser.add_argument('repo', help='GitHub repository (owner/repo)')
    parser.add_argument('--token', help='GitHub token')
    parser.add_argument('--branch', default='main', help='Branch to process')
    parser.add_argument('--neo4j-uri', default='bolt://localhost:7687', help='Neo4j URI')
    parser.add_argument('--neo4j-user', default='neo4j', help='Neo4j username')
    parser.add_argument('--neo4j-password', default='password', help='Neo4j password')
    parser.add_argument('--clear', action='store_true', help='Clear existing data')
    args = parser.parse_args()
    
    # Get GitHub token from environment if not provided
    github_token = args.token or os.environ.get('GITHUB_API_TOKEN')
    if not github_token:
        print("GitHub token not provided. Use --token or set GITHUB_API_TOKEN environment variable.")
        sys.exit(1)
    
    try:
        # Process repository
        processor = GitHubRepoProcessor(
            github_repo=args.repo,
            github_token=github_token,
            neo4j_uri=args.neo4j_uri,
            neo4j_user=args.neo4j_user,
            neo4j_password=args.neo4j_password,
            branch=args.branch,
            clear_existing=args.clear
        )
        
        result = processor.process()
        
        if result['success']:
            print(f"Successfully processed repository {args.repo}")
            print(f"Total symbols indexed: {result['symbols_indexed']}")
            print(f"Execution time: {result['execution_time_seconds']:.2f} seconds")
        else:
            print(f"Error processing repository: {result['error']}")
            sys.exit(1)
    
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)