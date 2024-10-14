import subprocess
import sys
import logging

def clone_repo(git_url, clone_dir):
    try:
        subprocess.check_call(['git', 'clone', git_url, clone_dir])
        print(f"Cloned repository to {clone_dir}")
        logging.info(f"Cloned repository to {clone_dir}")
    except subprocess.CalledProcessError as e:
        print(f"Error cloning repository: {e}")
        logging.error(f"Error cloning repository: {e}")
        sys.exit(1)
