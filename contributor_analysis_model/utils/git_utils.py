# utils/git_utils.py

import os
import requests
import time
from datetime import datetime, timedelta
from collections import defaultdict
from git import Repo
from config import GITHUB_TOKEN

GITHUB_API_URL = 'https://api.github.com'

def map_contributions(repo_path):
    """
    Use git blame to map code lines to contributors and collect their code segments.
    """
    repo = Repo(repo_path)
    contributions = defaultdict(lambda: defaultdict(lambda: {'percentage': 0.0, 'lines': []}))
    contributors_set = set()

    for filepath in repo.git.ls_files().split('\n'):
        full_path = os.path.join(repo.working_tree_dir, filepath)
        if os.path.isfile(full_path) and filepath.endswith('.py'):
            try:
                blame_info = repo.git.blame('--line-porcelain', filepath)
            except Exception as e:
                print(f"Error running git blame on {filepath}: {e}")
                continue
            author_name = None
            author_email = None
            total_lines = 0
            file_contributions = defaultdict(lambda: {'lines': [], 'loc': 0})
            lines = blame_info.split('\n')
            i = 0
            while i < len(lines):
                line = lines[i]
                if line.startswith('author '):
                    author_name = line[7:].strip()
                elif line.startswith('author-mail '):
                    author_email = line[12:].strip('<>').lower()
                elif line.startswith('\t'):
                    code_line = line[1:]  # Remove leading tab
                    if author_email:
                        # Use email as the unique key
                        key = author_email
                        file_contributions[key]['lines'].append(code_line)
                        file_contributions[key]['loc'] += 1
                        total_lines += 1
                        contributors_set.add((author_name, author_email))
                    else:
                        # Fallback to author name if email not available
                        key = author_name.lower()
                        file_contributions[key]['lines'].append(code_line)
                        file_contributions[key]['loc'] += 1
                        total_lines += 1
                        contributors_set.add((author_name, None))
                i += 1
            for author_key, data in file_contributions.items():
                loc = data['loc']
                percentage = (loc / total_lines) * 100 if total_lines > 0 else 0
                contributions[author_key][full_path]['percentage'] = percentage
                contributions[author_key][full_path]['lines'] = data['lines']
    # Create a mapping of emails to names
    email_to_name = {}
    for name, email in contributors_set:
        if email:
            email_to_name[email] = name.strip()
        else:
            email_to_name[name.lower()] = name.strip()
    print(f"Contributors found: {email_to_name}")
    return contributions, email_to_name

def get_pull_requests(owner, repo, months):
    """
    Fetch pull requests merged in the last T months.
    """
    headers = {'Authorization': f'token {GITHUB_TOKEN}'}
    prs = []
    page = 1
    since_date = datetime.utcnow() - timedelta(days=months * 30)
    while True:
        url = f"{GITHUB_API_URL}/repos/{owner}/{repo}/pulls"
        params = {
            'state': 'closed',
            'sort': 'updated',
            'direction': 'desc',
            'per_page': 100,
            'page': page,
        }
        response = requests.get(url, headers=headers, params=params)
        data = response.json()
        if not data or 'message' in data:
            break
        for pr in data:
            if pr.get('merged_at'):
                merged_at = datetime.strptime(pr['merged_at'], '%Y-%m-%dT%H:%M:%SZ')
                if merged_at >= since_date:
                    prs.append(pr)
        if len(data) < 100:
            break
        page += 1
        time.sleep(1)  # Respect rate limits
    return prs
