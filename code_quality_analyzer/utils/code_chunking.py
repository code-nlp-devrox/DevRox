import os
import logging

def code_chunking(repo_dir):
    code_chunks = []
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
            file_path = os.path.join(root, file)
            ext = os.path.splitext(file)[1]
            if ext in extensions:
                language = extensions[ext]
                code_chunks.append({'file_path': file_path, 'language': language})
    logging.info(f"Code chunks created: {len(code_chunks)}")
    return code_chunks
