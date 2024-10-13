import streamlit as st
import os
from utils.github_utils import clone_repository, list_python_files
from utils.openai_utils import generate_code_revision, rank_revision
from utils.prompt_utils import construct_proposer_prompt, construct_ranker_prompt
from static_analysis.run_codeql import run_codeql_analysis, parse_codeql_results

# Load configuration
from config import GITHUB_USERNAME, GITHUB_REPO_NAME


def main():
    st.title("Automated Code Quality Improvement with GPT")

    # Step 1: Clone the repository
    repo_path = f"./{GITHUB_REPO_NAME}"
    if not os.path.exists(repo_path):
        st.info(f"Cloning repository {GITHUB_USERNAME}/{GITHUB_REPO_NAME}...")
        clone_repository(GITHUB_USERNAME, GITHUB_REPO_NAME, repo_path)
        st.success("Repository cloned successfully.")
    else:
        st.info("Repository already cloned.")

    # Step 2: List Python files in the repository
    python_files = list_python_files(repo_path)
    selected_file = st.selectbox("Select a Python file to analyze:", python_files)

    if st.button("Analyze Selected File"):
        file_path = os.path.join(repo_path, selected_file)
        st.write(f"Analyzing {selected_file}...")

        # Step 3: Run static analysis using CodeQL
        run_codeql_analysis(repo_path, file_path)
        issues = parse_codeql_results('codeql-results.sarif')

        if not issues:
            st.success("No code quality issues found in the selected file.")
            return

        # Display issues
        for issue in issues:
            st.subheader(f"Issue: {issue['ruleId']}")
            st.write(issue['message'])
            st.write(f"Location: {issue['location']}")

            # Step 4: Construct prompt for the Proposer LLM
            with open(file_path, 'r') as f:
                source_code = f.read()
            proposer_prompt = construct_proposer_prompt(issue, source_code)

            # Step 5: Generate code revision using the Proposer LLM
            revised_code = generate_code_revision(proposer_prompt)
            if not revised_code:
                st.error("Failed to generate a code revision.")
                continue

            # Step 6: Validate the revision using static analysis
            with open(file_path, 'w') as f:
                f.write(revised_code)
            run_codeql_analysis(repo_path, file_path)
            new_issues = parse_codeql_results('codeql-results.sarif')

            if any(i['ruleId'] == issue['ruleId'] for i in new_issues):
                st.error("Revised code did not resolve the issue.")
                continue
            else:
                st.success("Issue resolved in revised code.")

            # Step 7: Rank the revision using the Ranker LLM
            ranker_prompt = construct_ranker_prompt(issue, source_code, revised_code)
            ranker_response = rank_revision(ranker_prompt)
            score, explanation = ranker_response

            st.write(f"Ranker Score: {score}")
            st.write(f"Explanation: {explanation}")

            # Step 8: Display the revised code
            st.code(revised_code, language='python')


if __name__ == "__main__":
    main()
