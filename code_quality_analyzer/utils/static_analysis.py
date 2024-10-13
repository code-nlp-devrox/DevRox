import subprocess
import logging

def run_static_analysis(file_path, language):
    issues = []
    if language == 'Python':
        # Run Pycodestyle for PEP8 compliance
        result = subprocess.run(['pycodestyle', '--config=config/python/pycodestyle.cfg', file_path],
                                capture_output=True, text=True)
        if result.stdout:
            issues.extend([{'type': 'Pycodestyle', 'details': line} for line in result.stdout.strip().split('\n')])

        # Run Pylint for static analysis
        result = subprocess.run(['pylint', '--rcfile=config/python/pylintrc', file_path],
                                capture_output=True, text=True)
        if result.stdout:
            issues.extend([{'type': 'Pylint', 'details': line} for line in result.stdout.strip().split('\n')])
    elif language == 'JavaScript' or language == 'TypeScript':
        # Run ESLint
        eslint_config = 'config/javascript/.eslintrc.json'
        result = subprocess.run(['eslint', '-c', eslint_config, file_path],
                                capture_output=True, text=True)
        if result.stdout:
            issues.extend([{'type': 'ESLint', 'details': line} for line in result.stdout.strip().split('\n')])
    # Add static analysis for other languages as needed
    logging.info(f"Static analysis completed for {file_path}")
    return issues
