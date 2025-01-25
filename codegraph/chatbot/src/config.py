import os
from dotenv import load_dotenv

# Load .env file for local development
load_dotenv()

# Configuration
NEO4J_URI = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
NEO4J_USER = os.getenv('NEO4J_USER', 'neo4j')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD')
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY')

def validate_env():
    """Validate required environment variables"""
    required = ['NEO4J_PASSWORD', 'ANTHROPIC_API_KEY']
    missing = [var for var in required if not os.getenv(var)]
    if missing:
        raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")

# Validate on import
validate_env()