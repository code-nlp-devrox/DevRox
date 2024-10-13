import sys
import tempfile
import logging
from utils.clone_repo import clone_repo
from utils.detect_languages import detect_languages
from utils.code_chunking import code_chunking
from utils.dependency_analysis import generate_dependency_graphs
from utils.contextual_analysis import contextualize_code_chunks
from utils.calculate_complexity import calculate_complexity
from utils.static_analysis import run_static_analysis
from utils.llm_integration import analyze_with_llm
from utils.prioritize_issues import prioritize_issues
from utils.generate_report import generate_report

def main(git_url):
    # Setup logging
    logging.basicConfig(filename='logs/analysis.log', level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info(f"Starting analysis for repository: {git_url}")

    with tempfile.TemporaryDirectory() as temp_dir:
        # Step 1: Clone the repository
        logging.info("Cloning repository...")
        clone_repo(git_url, temp_dir)

        # Step 2: Detect programming languages
        logging.info("Detecting programming languages...")
        languages = detect_languages(temp_dir)
        print(f"Detected languages: {languages}")
        logging.info(f"Detected languages: {languages}")

        # Step 3: Code chunking
        logging.info("Chunking code...")
        code_chunks = code_chunking(temp_dir)

        # Step 4: Generate dependency graphs
        logging.info("Generating dependency graphs...")
        dependency_graphs = generate_dependency_graphs(temp_dir, languages)

        # Step 5: Contextualize code chunks
        logging.info("Contextualizing code chunks...")
        contextualized_chunks = contextualize_code_chunks(code_chunks, dependency_graphs)

        # Initialize issues dictionary
        issues_dict = {}

        # Step 6-8: Analyze each code chunk
        for chunk in contextualized_chunks:
            file_path = chunk['file_path']
            language = chunk['language']
            context = chunk['context']

            print(f"Analyzing {file_path} ({language})")
            logging.info(f"Analyzing {file_path} ({language})")

            # Step 6: Calculate complexity
            complexity = calculate_complexity(file_path, language)

            # Step 7: Run static analysis
            static_issues = run_static_analysis(file_path, language)

            # Step 8: Analyze with LLM
            llm_issues = analyze_with_llm(file_path, language, context, static_issues)

            # Combine issues
            issues = static_issues + llm_issues

            # Calculate score for prioritization
            score = len(issues) + complexity.get('cyclomatic_complexity', 0)

            issues_dict[file_path] = {
                'issues': issues,
                'complexity': complexity,
                'context': context,
                'score': score
            }

        # Step 9: Prioritize issues
        logging.info("Prioritizing issues...")
        prioritized_issues = prioritize_issues(issues_dict)

        # Step 10: Generate report
        logging.info("Generating report...")
        report_path = generate_report(prioritized_issues)
        print(f"Code quality assessment complete. Report saved to {report_path}")
        logging.info(f"Analysis complete. Report saved to {report_path}")

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python main.py <git_repo_url>")
        sys.exit(1)
    git_repo_url = sys.argv[1]
    main(git_repo_url)
