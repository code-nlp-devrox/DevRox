import os
import json


def run_codeql_analysis(repo_path, file_path):
    # Assuming CodeQL is installed and added to the PATH
    codeql_db_path = os.path.join(repo_path, 'codeql-db')
    if not os.path.exists(codeql_db_path):
        # Initialize CodeQL database
        os.system(f"codeql database create {codeql_db_path} --language=python --source-root={repo_path}")

    # Run CodeQL analysis on the specific file
    os.system(
        f"codeql database analyze {codeql_db_path} python-security-and-quality.qls --format=sarifv2.1.0 --output=codeql-results.sarif --rerun --include={file_path}")


def parse_codeql_results(sarif_file):
    # Load the SARIF results
    if not os.path.exists(sarif_file):
        return []
    with open(sarif_file, 'r') as f:
        sarif = json.load(f)

    # Extract issues
    issues = []
    for run in sarif['runs']:
        for result in run['results']:
            issue = {
                'message': result['message']['text'],
                'ruleId': result['ruleId'],
                'location': result['locations'][0]['physicalLocation']['artifactLocation']['uri'],
                'startLine': result['locations'][0]['physicalLocation']['region']['startLine'],
                'endLine': result['locations'][0]['physicalLocation']['region'].get('endLine', result['locations'][0][
                    'physicalLocation']['region']['startLine']),
            }
            issues.append(issue)
    return issues
