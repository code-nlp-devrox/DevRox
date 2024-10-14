from github import Github
import os
import fnmatch
from config import GITHUB_ACCESS_TOKEN

def clone_repository(username, repo_name, repo_path):
    g = Github(GITHUB_ACCESS_TOKEN)
    repo = g.get_repo(f"{username}/{repo_name}")
    clone_url = repo.clone_url
    os.system(f"git clone {clone_url}")

def list_python_files(repo_path):
    python_files = []
    for root, dirs, files in os.walk(repo_path):
        for file in files:
            if fnmatch.fnmatch(file, '*.py'):
                file_path = os.path.relpath(os.path.join(root, file), repo_path)
                python_files.append(file_path)
    return python_files
