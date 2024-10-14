# models/model1.py

from utils.code_parser import parse_codebase, build_code_graph, get_file_structure
from utils.git_utils import map_contributions
from utils.analysis import (
    generate_code_summaries,
    evaluate_semantic_importance,
    run_static_analysis,
    evaluate_code_with_llm,
    analyze_contributor_impact,
    generate_overall_code_summary,
    generate_contributor_code_summary,
    generate_contributor_descriptions,
)
from config import REPO_PATH
import json

def run_model1():
    # Parse the codebase to include functions, classes, and methods
    print("Parsing codebase...")
    code_elements = parse_codebase(REPO_PATH)

    # Build the code graph
    print("Building code graph...")
    code_graph = build_code_graph(code_elements)

    # Get file system/structure
    print("Getting file system structure...")
    file_structure = get_file_structure(REPO_PATH)

    # Generate code summaries (used for overall summary)
    print("Generating code summaries...")
    code_summaries = generate_code_summaries(code_elements)

    # Generate overall code summary
    print("Generating overall codebase summary...")
    overall_summary = generate_overall_code_summary(code_summaries, file_structure)

    # Save overall summary for later use
    with open('overall_codebase_summary.txt', 'w', encoding='utf-8') as f:
        f.write(overall_summary)

    # Map contributions using git blame
    print("Mapping contributions...")
    contributions, email_to_name = map_contributions(REPO_PATH)

    # Evaluate semantic importance
    print("Evaluating semantic importance...")
    semantic_scores = evaluate_semantic_importance(code_summaries)

    # Run static code analysis
    print("Running static code analysis...")
    static_scores = run_static_analysis(REPO_PATH)

    # Evaluate code with LLM
    print("Evaluating code with LLM...")
    llm_scores, llm_feedback = evaluate_code_with_llm(REPO_PATH)

    # Analyze contributor impact
    print("Analyzing contributor impact...")
    impact_scores, contributor_metrics = analyze_contributor_impact(
        contributions, code_graph, static_scores, llm_scores, semantic_scores
    )

    # Generate per-contributor descriptions
    print("Generating contributor descriptions...")
    contributor_descriptions = {}
    for contributor_key, files_dict in contributions.items():
        contributor_name = email_to_name.get(contributor_key, contributor_key)
        print(f"Contributor: {contributor_name}, Number of files: {len(files_dict)}")

        # Generate contributor code summary using chunking strategy
        contributor_summary = generate_contributor_code_summary(contributor_name, files_dict, overall_summary, file_structure)

        # Generate high-level and low-level descriptions
        high_level_desc, low_level_desc = generate_contributor_descriptions(
            contributor_name, contributor_summary, overall_summary
        )

        contributor_descriptions[contributor_name] = {
            'high_level_description': high_level_desc,
            'low_level_description': low_level_desc
        }

    # Store metrics and descriptions
    print("Storing metrics and descriptions...")
    with open('model1_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(contributor_metrics, f, indent=4)
    with open('model1_descriptions.json', 'w', encoding='utf-8') as f:
        json.dump(contributor_descriptions, f, indent=4)
    print("Model 1 analysis complete.")
