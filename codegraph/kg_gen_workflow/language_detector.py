import os
import sys
import logging
import argparse
import json
from github import Github
from github.GithubException import GithubException
import subprocess
import time
import boto3
from dotenv import load_dotenv
from typing import Dict, Any, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class LanguageDetector:
    """
    Detects the primary language of a GitHub repository and initiates the appropriate knowledge graph creation.
    This serves as the entry point for the entire documentation workflow.
    
    Workflow:
    1. Detect primary language using GitHub's API
    2. Based on the detected language, trigger the appropriate knowledge graph generator:
       - JavaScript/TypeScript: github_js_kg.py
       - Python: github_knowledge_graph.py
    3. Store language information in S3 for subsequent steps
    4. Trigger the filewise documentation workflow
    
    All downstream processes (filewise_documentation, hi_docs_workflow, topicwise_documentation)
    will use the detected language information to customize their processing.
    """
    
    def __init__(self, github_repo: str, github_token: str, 
                 neo4j_uri: str = None, neo4j_user: str = None, neo4j_password: str = None,
                 branch: str = "main", clear_existing: bool = False):
        """
        Initialize the language detector.
        
        Args:
            github_repo: GitHub repository in format owner/repo
            github_token: GitHub API token
            neo4j_uri: Neo4j URI (default: from environment)
            neo4j_user: Neo4j username (default: from environment)
            neo4j_password: Neo4j password (default: from environment)
            branch: GitHub branch to analyze (default: main)
            clear_existing: Whether to clear existing data
        """
        # Validate inputs
        if not github_repo or '/' not in github_repo:
            raise ValueError("Invalid GitHub repository format. Expected 'owner/repo'")

        if not github_token:
            raise ValueError("GitHub token is required")
            
        # Set attributes
        self.github_repo = github_repo
        self.github_token = github_token
        self.branch = branch
        self.clear_existing = clear_existing
        
        # Set Neo4j connection details (from args or environment)
        self.neo4j_uri = neo4j_uri or os.environ.get("NEO4J_URI")
        self.neo4j_user = neo4j_user or os.environ.get("NEO4J_USER")
        self.neo4j_password = neo4j_password or os.environ.get("NEO4J_PASSWORD")
        
        # Validate Neo4j connection details
        if not self.neo4j_uri:
            raise ValueError("Neo4j URI is required (either as argument or NEO4J_URI environment variable)")
            
        # Track metadata
        self.repo_metadata = {}
        self.primary_language = None
        
    def detect_language(self) -> str:
        """
        Detect the primary language of the GitHub repository.
        
        Returns:
            str: The primary language of the repository
        """
        logger.info(f"Detecting primary language for repository: {self.github_repo}")
        
        try:
            # Initialize GitHub API client
            g = Github(self.github_token)
            
            # Get the repository
            repo = g.get_repo(self.github_repo)
            logger.info(f"Successfully connected to GitHub repository: {self.github_repo}")
            
            # Get repository language statistics
            languages = repo.get_languages()
            
            if not languages:
                logger.warning(f"No languages detected for repository: {self.github_repo}")
                return "unknown"
            
            # Determine primary language (one with the most bytes)
            primary_language = max(languages.items(), key=lambda x: x[1])[0]
            
            # Store repository metadata for later use
            self.repo_metadata = {
                'name': repo.name,
                'full_name': repo.full_name,
                'description': repo.description,
                'default_branch': repo.default_branch,
                'stars': repo.stargazers_count,
                'forks': repo.forks_count,
                'language': primary_language,
                'created_at': repo.created_at.isoformat() if repo.created_at else None,
                'updated_at': repo.updated_at.isoformat() if repo.updated_at else None,
                'all_languages': languages
            }
            
            # Store primary language
            self.primary_language = primary_language
            
            logger.info(f"Detected primary language: {primary_language}")
            logger.info(f"All languages: {languages}")
            
            return primary_language
            
        except GithubException as e:
            logger.error(f"GitHub API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Error detecting language: {e}")
            raise
            
    def generate_knowledge_graph(self) -> Dict[str, Any]:
        """
        Generate the knowledge graph based on the detected primary language.
        
        Returns:
            Dict[str, Any]: Result of the knowledge graph generation
        """
        if not self.primary_language:
            self.detect_language()
            
        # Map repository language to broader categories for KG generation
        js_languages = ["JavaScript", "TypeScript", "Vue", "React", "Node", "JSX"]
        python_languages = ["Python", "Jupyter Notebook"]
        
        if any(lang in self.primary_language for lang in js_languages):
            language_category = "javascript"
        elif any(lang in self.primary_language for lang in python_languages):
            language_category = "python"
        else:
            # Default to Python if language is not explicitly supported
            logger.warning(f"Language '{self.primary_language}' not explicitly supported. Defaulting to Python parser.")
            language_category = "python"
            
        # Set up environment variables for subsequent steps
        os.environ["PRIMARY_LANGUAGE"] = self.primary_language
        os.environ["LANGUAGE_CATEGORY"] = language_category
        os.environ["REPO_NAME"] = self.repo_metadata.get('name', '')
        os.environ["REPO_OWNER"] = self.github_repo.split('/')[0] if '/' in self.github_repo else ''
        os.environ["REPO_DESCRIPTION"] = self.repo_metadata.get('description', '')
        
        # Run the appropriate knowledge graph generation script
        if language_category == "javascript":
            return self._generate_js_knowledge_graph()
        else:
            return self._generate_python_knowledge_graph()
    
    def _generate_js_knowledge_graph(self) -> Dict[str, Any]:
        """Generate JavaScript/TypeScript knowledge graph."""
        logger.info("Generating JavaScript/TypeScript knowledge graph...")
        
        try:
            from codegraph.kg_gen_workflow.github_js_kg.github_js_kg import GitHubJsRepoProcessor
            
            # Initialize the processor
            processor = GitHubJsRepoProcessor(
                github_repo=self.github_repo,
                github_token=self.github_token,
                neo4j_uri=self.neo4j_uri,
                neo4j_user=self.neo4j_user,
                neo4j_password=self.neo4j_password,
                branch=self.branch,
                clear_existing=self.clear_existing
            )
            
            # Process the repository
            result = processor.process()
            
            # Store some metadata about the knowledge graph
            if result.get('success'):
                logger.info(f"JavaScript knowledge graph created successfully. "
                           f"Symbols indexed: {result.get('symbols_indexed')}")
                
                # Save language info to S3 for later steps
                self._store_language_info()
                
                return result
            else:
                logger.error(f"Error processing repository: {result.get('error')}")
                raise RuntimeError(f"Failed to create knowledge graph: {result.get('error')}")
                
        except Exception as e:
            logger.error(f"Error generating JavaScript knowledge graph: {e}", exc_info=True)
            raise
    
    def _generate_python_knowledge_graph(self) -> Dict[str, Any]:
        """Generate Python knowledge graph."""
        logger.info("Generating Python knowledge graph...")
        
        try:
            from codegraph.kg_gen_workflow.github_python_kg.github_knowledge_graph import GitHubRepoProcessor
            
            # Initialize the processor
            processor = GitHubRepoProcessor(
                github_repo=self.github_repo,
                github_token=self.github_token,
                neo4j_uri=self.neo4j_uri,
                neo4j_user=self.neo4j_user,
                neo4j_password=self.neo4j_password,
                branch=self.branch,
                clear_existing=self.clear_existing
            )
            
            # Process the repository
            result = processor.process()
            
            # Store some metadata about the knowledge graph
            if result.get('success'):
                logger.info(f"Python knowledge graph created successfully. "
                           f"Symbols indexed: {result.get('symbols_indexed')}")
                
                # Save language info to S3 for later steps
                self._store_language_info()
                
                return result
            else:
                logger.error(f"Error processing repository: {result.get('error')}")
                raise RuntimeError(f"Failed to create knowledge graph: {result.get('error')}")
                
        except Exception as e:
            logger.error(f"Error generating Python knowledge graph: {e}", exc_info=True)
            raise
            
    def _store_language_info(self) -> None:
        """Store language information in S3 for later steps."""
        try:
            # Prepare language info data
            language_info = {
                "primary_language": self.primary_language,
                "language_category": os.environ.get("LANGUAGE_CATEGORY"),
                "repo_metadata": self.repo_metadata
            }
            
            # Get S3 bucket from environment variables
            s3_bucket = os.environ.get("S3_BUCKET_NAME")
            if not s3_bucket:
                logger.warning("S3_BUCKET_NAME not set, skipping language info storage")
                return
                
            # Store in S3
            repo_name = self.repo_metadata.get('name', '')
            repo_owner = self.github_repo.split('/')[0] if '/' in self.github_repo else ''
            s3_key = f"{repo_name}/{repo_owner}/language_info.json"
            
            s3_client = boto3.client("s3")
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=s3_key,
                Body=json.dumps(language_info, indent=2).encode('utf-8'),
                ContentType='application/json'
            )
            
            logger.info(f"Stored language information at s3://{s3_bucket}/{s3_key}")
            
        except Exception as e:
            logger.error(f"Error storing language information: {e}")
            # Non-critical error, continue without failing
    
    def trigger_next_steps(self) -> None:
        """
        Trigger the next steps in the workflow:
        1. Filewise documentation
        2. Overall documentation
        3. Topicwise documentation
        """
        try:
            # Import workflow modules
            from codegraph.filewise_documentation.filewise_documentation_workflow import main as filewise_main
            
            # Run filewise documentation
            logger.info("Starting filewise documentation generation...")
            filewise_main()
            
            # Wait briefly to ensure filewise docs are completed
            time.sleep(5)
            
            logger.info("Filewise documentation completed. High-level documentation will be triggered by Lambda.")
            # Note: Lambda will trigger high-level documentation automatically
            
        except Exception as e:
            logger.error(f"Error triggering next steps: {e}", exc_info=True)
            raise

def main():
    """Main entry point for language detection and knowledge graph generation."""
    parser = argparse.ArgumentParser(
        description='Detect primary language and generate appropriate knowledge graph for a GitHub repository'
    )
    
    # Required arguments
    parser.add_argument('--repo', help='GitHub repository in format owner/repo', required=True)
    parser.add_argument('--github_token', help='GitHub API token', required=True)
    
    # Optional arguments
    parser.add_argument('--branch', help='GitHub branch to analyze', default='main')
    parser.add_argument('--clear', help='Clear existing data for this repository', action='store_true')
    parser.add_argument('--neo4j_uri', help='Neo4j URI', default=os.environ.get('NEO4J_URI'))
    parser.add_argument('--neo4j_user', help='Neo4j username', default=os.environ.get('NEO4J_USER'))
    parser.add_argument('--neo4j_password', help='Neo4j password', default=os.environ.get('NEO4J_PASSWORD'))
    
    args = parser.parse_args()
    
    try:
        # Initialize the language detector
        detector = LanguageDetector(
            github_repo=args.repo,
            github_token=args.github_token,
            neo4j_uri=args.neo4j_uri,
            neo4j_user=args.neo4j_user,
            neo4j_password=args.neo4j_password,
            branch=args.branch,
            clear_existing=args.clear
        )
        
        # Detect language and generate knowledge graph
        detector.detect_language()
        kg_result = detector.generate_knowledge_graph()
        
        if kg_result.get('success'):
            # Trigger next steps in the workflow
            detector.trigger_next_steps()
            logger.info("Workflow completed successfully")
            return 0
        else:
            logger.error(f"Knowledge graph generation failed: {kg_result.get('error')}")
            return 1
            
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main()) 