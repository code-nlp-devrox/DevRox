import git
import os
from config import GITHUB_REPO_URL, CLONE_DIR

def clone_repo():
    if os.path.exists(CLONE_DIR):
        print(f"Repository already cloned at {CLONE_DIR}.")
    else:
        print(f"Cloning repository from {GITHUB_REPO_URL} to {CLONE_DIR}...")
        git.Repo.clone_from(GITHUB_REPO_URL, CLONE_DIR)
        print("Repository cloned successfully.")

if __name__ == "__main__":
    clone_repo()
