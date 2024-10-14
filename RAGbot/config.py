import os
from dotenv import load_dotenv

# Load environment variables from .env file (if running locally)
load_dotenv()

# OpenAI API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# GitHub Repository URL
GITHUB_REPO_URL = ''  # Replace with your repo URL

# Directory to clone the repository
CLONE_DIR = './cloned_repo'

# Embedding model name
EMBEDDING_MODEL = 'text-embedding-ada-002'

# Supported file extensions
SUPPORTED_EXTENSIONS = ['.py', '.java', '.cs', '.js', '.swift']

# Maximum chunk size for code snippets
MAX_CHUNK_SIZE = 500

# Number of relevant code snippets to retrieve
TOP_K = 5

# Paths for FAISS index and data
FAISS_INDEX_PATH = 'faiss_index.index'
TEXTS_PATH = 'texts.npy'
METADATA_PATH = 'metadata.npy'
