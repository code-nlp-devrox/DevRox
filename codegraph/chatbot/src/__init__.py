import sys
import os
from pathlib import Path

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent.parent.parent
sys.path.append(str(parent_dir))