import os
import logging

def detect_languages(repo_dir):
    languages = set()
    extensions = {
        '.py': 'Python',
        '.java': 'Java',
        '.js': 'JavaScript',
        '.ts': 'TypeScript',
        '.cpp': 'C++',
        '.cc': 'C++',
        '.cxx': 'C++',
        '.hpp': 'C++',
        '.hxx': 'C++',
        '.c': 'C',
        '.cs': 'C#',
        '.rb': 'Ruby',
        '.go': 'Go',
        '.php': 'PHP',
        '.swift': 'Swift',
        '.kt': 'Kotlin',
        '.kts': 'Kotlin',
        '.r': 'R',
        '.R': 'R',
        '.sh': 'Shell',
        '.bash': 'Shell',
        '.zsh': 'Shell',
        '.rs': 'Rust',
        '.scala': 'Scala',
        # Add more extensions as needed
    }
    for root, _, files in os.walk(repo_dir):
        for file in files:
            ext = os.path.splitext(file)[1]
            if ext in extensions:
                languages.add(extensions[ext])
    logging.info(f"Languages detected: {languages}")
    return list(languages)
