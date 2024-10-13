# utils/analysis.py

import os
import re
import time
import requests
import networkx as nx
from collections import defaultdict
from pylint import epylint as lint
from config import OPENAI_API_KEY, GITHUB_TOKEN, MAX_TOKENS, CHUNK_SIZE, OPENAI_MODEL
import openai

openai.api_key = OPENAI_API_KEY
GITHUB_API_URL = 'https://api.github.com'

def generate_code_summaries(code_elements):
    """
    Generate summaries for each code file using OpenAI's GPT-4 model.
    """
    summaries = {}
    for filepath in code_elements.keys():
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                code = f.read()
            # No need to truncate code due to larger context window
            prompt = f"""
            Summarize the following code file, explaining its functionality and role within the application.

            Code:
            {code}

            Focus on the most relevant aspects and discard less important details.
            """
            response = openai.ChatCompletion.create(
                model=OPENAI_MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=1000,
                temperature=0,
            )
            summary = response['choices'][0]['message']['content'].strip()
            summaries[filepath] = summary
            time.sleep(1)  # Respect rate limits
        except Exception as e:
            print(f"Error summarizing {filepath}: {e}")
            summaries[filepath] = "An error occurred while summarizing this file."
    return summaries

def generate_overall_code_summary(code_summaries, file_structure):
    """
    Generate a high-level summary of the overall codebase using chunking strategy.
    """
    try:
        summary_chunks = []
        code_summary_items = list(code_summaries.items())

        # Chunk the code summaries
        for i in range(0, len(code_summary_items), CHUNK_SIZE):
            chunk_items = code_summary_items[i:i+CHUNK_SIZE]
            concatenated_summaries = "\n".join(summary for _, summary in chunk_items)
            prompt = f"""
            Based on the following code summaries and file system structure, provide a concise and comprehensive summary of the entire application. Highlight key functionalities, modules, architecture, and evaluate overall code quality.

            File System Structure:
            {file_structure}

            Code Summaries:
            {concatenated_summaries}

            Focus on the most relevant topics and discard less important details.
            """
            response = openai.ChatCompletion.create(
                model=OPENAI_MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=2000,
                temperature=0,
            )
            chunk_summary = response['choices'][0]['message']['content'].strip()
            summary_chunks.append(chunk_summary)
            time.sleep(1)  # Respect rate limits

        # Aggregate chunk summaries
        concatenated_chunk_summaries = "\n".join(summary_chunks)
        final_prompt = f"""
        Aggregate the following summaries into a comprehensive overview of the entire application, highlighting key functionalities, modules, architecture, and code quality.

        Summaries:
        {concatenated_chunk_summaries}

        Focus on the most relevant topics and discard less important details.
        """
        final_response = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[{'role': 'user', 'content': final_prompt}],
            max_tokens=3000,
            temperature=0,
        )
        overall_summary = final_response['choices'][0]['message']['content'].strip()
        time.sleep(1)  # Respect rate limits
        return overall_summary
    except Exception as e:
        print(f"Error generating overall code summary: {e}")
        return "An error occurred while generating the overall code summary."

def generate_contributor_code_summary(contributor, contributions, overall_summary, file_structure, is_code_strings=False):
    """
    Generate a summary of a contributor's code contributions using an LLM, with overall codebase summary and file structure as context.
    """
    try:
        code_contents = []
        total_tokens = 0
        max_tokens = MAX_TOKENS  # Adjust as needed to stay within LLM context limits

        if not is_code_strings:
            # contributions is a dict with file paths and code lines
            for filepath, data in contributions.items():
                code_lines = data['lines']
                code = '\n'.join(code_lines)
                code_tokens = len(code.split())
                if code_tokens == 0:
                    continue
                code_contents.append((filepath, code))
                total_tokens += code_tokens
        else:
            # contributions is a list of code strings
            for code in contributions:
                code_tokens = len(code.split())
                if code_tokens == 0:
                    continue
                code_contents.append(('', code))
                total_tokens += code_tokens

        if not code_contents:
            print(f"No code samples available for contributor {contributor}")
            return "No code available."

        # Chunk the code contributions
        code_texts = [code for _, code in code_contents]
        code_text = "\n".join(code_texts)
        code_chunks = chunk_text(code_text, chunk_size=CHUNK_SIZE)

        # Generate summaries for each chunk with overall summary and file structure as context
        chunk_summaries = []
        for chunk in code_chunks:
            prompt = f"""
            Using the overall application summary and file system structure as context, summarize the following code contributions by {contributor}. Describe functionalities, modules worked on, impact on the application, include relevant code snippets, and evaluate the code quality.

            Overall Application Summary:
            {overall_summary}

            File System Structure:
            {file_structure}

            Code Contributions:
            {chunk}

            Focus on the most relevant topics and discard less important details.
            """
            response = openai.ChatCompletion.create(
                model=OPENAI_MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=2000,
                temperature=0,
            )
            chunk_summary = response['choices'][0]['message']['content'].strip()
            chunk_summaries.append(chunk_summary)
            time.sleep(1)  # Respect rate limits

        # Aggregate chunk summaries
        concatenated_chunk_summaries = "\n".join(chunk_summaries)
        final_prompt = f"""
        Aggregate the following summaries into a comprehensive summary of {contributor}'s code contributions. Highlight key functionalities, modules, impact on the application, include relevant code snippets, and evaluate overall code quality.

        Summaries:
        {concatenated_chunk_summaries}

        Focus on the most relevant topics and discard less important details.
        """
        final_response = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[{'role': 'user', 'content': final_prompt}],
            max_tokens=3000,
            temperature=0,
        )
        contributor_summary = final_response['choices'][0]['message']['content'].strip()
        time.sleep(1)  # Respect rate limits
        return contributor_summary
    except Exception as e:
        print(f"Error generating code summary for {contributor}: {e}")
        return f"An error occurred while generating the code summary for {contributor}."

def generate_contributor_descriptions(contributor, contributor_summary, overall_summary):
    """
    Generate high-level and low-level descriptions of the contributor's contributions compared to the overall code structure.
    """
    try:
        if "No code available." in contributor_summary:
            return ("No code available for high-level description.",
                    "No code available for low-level description.")

        # High-Level Description
        high_level_prompt = f"""
        Based on the overall application summary and the contributor's code summary, provide a high-level description of {contributor}'s contributions. Explain how their work fits into the overall application.

        Overall Application Summary:
        {overall_summary}

        Contributor's Code Summary:
        {contributor_summary}

        Focus on the most relevant topics and discard less important details.
        """
        high_level_response = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[{'role': 'user', 'content': high_level_prompt}],
            max_tokens=1500,
            temperature=0,
        )
        high_level_description = high_level_response['choices'][0]['message']['content'].strip()

        # Low-Level Description
        low_level_prompt = f"""
        Provide a detailed, low-level description of the specific code components contributed by {contributor}. Include relevant code snippets, explain their functionalities, how they work, their significance in the application, and evaluate the code quality.

        Contributor's Code Summary:
        {contributor_summary}

        Focus on the most relevant topics and discard less important details.
        """
        low_level_response = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[{'role': 'user', 'content': low_level_prompt}],
            max_tokens=2500,
            temperature=0,
        )
        low_level_description = low_level_response['choices'][0]['message']['content'].strip()

        time.sleep(1)  # Respect rate limits
        return high_level_description, low_level_description
    except Exception as e:
        print(f"Error generating descriptions for {contributor}: {e}")
        return ("An error occurred while generating the high-level description.",
                "An error occurred while generating the low-level description.")

def chunk_text(text, chunk_size):
    """
    Split the text into chunks that fit within the chunk_size limit.
    """
    words = text.split()
    chunks = []
    current_chunk = []
    current_tokens = 0

    for word in words:
        word_tokens = len(word.split())
        if current_tokens + word_tokens <= chunk_size:
            current_chunk.append(word)
            current_tokens += word_tokens
        else:
            chunks.append(' '.join(current_chunk))
            current_chunk = [word]
            current_tokens = word_tokens
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    return chunks


def evaluate_semantic_importance(summaries):
    """
    Evaluate the semantic importance of each code file.
    """
    semantic_scores = {}
    for filepath, summary in summaries.items():
        prompt = f"""
        Based on the following summary, rate the importance of this code file to the overall application on a scale from 1 to 10, where 10 is critically important.

        Summary:
        {summary}
        """
        try:
            response = openai.ChatCompletion.create(
                model='chatgpt-4o-latest',
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=50,
                temperature=0,
            )
            evaluation = response['choices'][0]['message']['content'].strip()
            match = re.search(r'(\d+)/10', evaluation)
            if not match:
                match = re.search(r'(\d+)', evaluation)
            importance_score = float(match.group(1)) if match else 5.0  # Default to 5.0 if not found
            semantic_scores[filepath] = importance_score
            time.sleep(1)  # Respect rate limits
        except Exception as e:
            print(f"Error evaluating semantic importance for {filepath}: {e}")
            semantic_scores[filepath] = 5.0  # Default value
    return semantic_scores

def run_static_analysis(repo_path):
    """
    Run Pylint on each Python file to get code quality scores.
    """
    scores = {}
    for root, _, files in os.walk(repo_path):
        for file in files:
            if file.endswith('.py'):
                filepath = os.path.join(root, file)
                pylint_command = f'pylint "{filepath}" --score=y'
                try:
                    (pylint_stdout, _) = lint.py_run(pylint_command, return_std=True)
                    output = pylint_stdout.getvalue()
                    match = re.search(r'Your code has been rated at ([\d\.]+)/10', output)
                    if match:
                        score = float(match.group(1))
                        scores[filepath] = score
                    else:
                        scores[filepath] = 5.0  # Default if no score found
                except Exception as e:
                    print(f"Error running pylint on {filepath}: {e}")
                    scores[filepath] = 5.0  # Default value
    return scores

def llm_code_evaluation(filepath, code):
    """
    Use OpenAI's GPT model to evaluate code quality.
    """
    truncated_code = code[:3000]  # Limit code size to avoid token limits
    prompt = f"""
    Analyze the following code for quality, readability, and adherence to best practices. Provide a score out of 10 and a brief explanation.

    Code:
    {truncated_code}
    """
    try:
        response = openai.ChatCompletion.create(
            model='chatgpt-4o-latest',
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=2000,
            temperature=0,
        )
        evaluation = response['choices'][0]['message']['content'].strip()
        match = re.search(r'(\d+)/10', evaluation)
        if not match:
            match = re.search(r'(\d+)', evaluation)
        score = float(match.group(1)) if match else 5.0  # Default to 5.0 if not found
        return score, evaluation
    except Exception as e:
        print(f"Error evaluating code quality for {filepath}: {e}")
        return 5.0, "Default evaluation due to error."

def evaluate_code_with_llm(repo_path):
    """
    Evaluate each Python file using LLM and aggregate scores.
    """
    llm_scores = {}
    llm_feedback = {}
    for root, _, files in os.walk(repo_path):
        for file in files:
            if file.endswith('.py'):
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        code = f.read()
                        score, feedback = llm_code_evaluation(filepath, code)
                        if score:
                            llm_scores[filepath] = score
                            llm_feedback[filepath] = feedback
                        time.sleep(1)  # Respect rate limits
                except Exception as e:
                    print(f"Error evaluating {filepath} with LLM: {e}")
                    llm_scores[filepath] = 5.0  # Default value
                    llm_feedback[filepath] = "Default feedback due to error."
    return llm_scores, llm_feedback

def analyze_contributor_impact(contributions, code_graph, static_scores, llm_scores, semantic_scores):
    """
    Analyze the impact of each contributor based on multiple factors.
    """
    impact_scores = {}
    contributor_metrics = {}
    centrality = nx.pagerank(code_graph)
    for contributor, files_dict in contributions.items():
        total_structural_importance = 0
        total_code_quality = 0
        total_semantic_importance = 0
        total_weight = 0  # Sum of weights (proportions) for averaging
        for filepath, data in files_dict.items():
            proportion = data['percentage'] / 100  # Convert percentage to fraction
            if proportion == 0:
                continue
            file_centrality = sum(centrality.get(node, 0) for node in code_graph if node.startswith(filepath))
            static_score = static_scores.get(filepath, 5.0)
            llm_score = llm_scores.get(filepath, 5.0)
            quality_score = (static_score + llm_score) / 2
            semantic_score = semantic_scores.get(filepath, 5.0)
            # Weight the scores by the proportion of code contributed to the file
            total_structural_importance += file_centrality * proportion
            total_code_quality += quality_score * proportion
            total_semantic_importance += semantic_score * proportion
            total_weight += proportion
        if total_weight > 0:
            avg_structural_importance = total_structural_importance / total_weight
            avg_code_quality = total_code_quality / total_weight
            avg_semantic_importance = total_semantic_importance / total_weight
            # Composite Impact Score
            composite_score = (
                avg_structural_importance * 0.3 +
                avg_code_quality * 0.3 +
                avg_semantic_importance * 0.4
            )
            contributor_metrics[contributor] = {
                'structural_importance': avg_structural_importance,
                'code_quality': avg_code_quality,
                'semantic_importance': avg_semantic_importance,
                'composite_score': composite_score,
                'total_contribution_weight': total_weight,
            }
    return impact_scores, contributor_metrics

def analyze_pr_code_quality(prs, owner, repo):
    """
    Analyze the code quality of each PR using static analysis and LLMs.
    """
    headers = {'Authorization': f'token {GITHUB_TOKEN}'}
    pr_metrics = {}
    for pr in prs:
        pr_number = pr['number']
        pr_author = pr['user']['login']
        # Get PR files
        url = f"{GITHUB_API_URL}/repos/{owner}/{repo}/pulls/{pr_number}/files"
        response = requests.get(url, headers=headers)
        files = response.json()
        total_static_score = 0
        total_llm_score = 0
        file_count = 0
        for file in files:
            if file['filename'].endswith('.py'):
                # Download the raw file content
                raw_url = file['raw_url']
                file_response = requests.get(raw_url, headers=headers)
                code = file_response.text
                # Static analysis (Placeholder value)
                static_score = 7.5  # Replace with actual analysis if possible
                # LLM evaluation
                llm_score, _ = llm_code_evaluation(file['filename'], code)
                total_static_score += static_score
                total_llm_score += llm_score if llm_score else 0
                file_count += 1
                time.sleep(1)  # Respect rate limits
        if file_count > 0:
            pr_metrics[pr_number] = {
                'author': pr_author,
                'static_score': total_static_score / file_count,
                'llm_score': total_llm_score / file_count if total_llm_score else None,
                'merged_at': pr['merged_at'],
            }
    return pr_metrics

def evaluate_pr_impact(prs, owner, repo):
    """
    Evaluate the impact of each PR based on the files changed and their importance.
    """
    headers = {'Authorization': f'token {GITHUB_TOKEN}'}
    pr_impacts = {}
    for pr in prs:
        pr_number = pr['number']
        pr_author = pr['user']['login']
        # Get PR files
        url = f"{GITHUB_API_URL}/repos/{owner}/{repo}/pulls/{pr_number}/files"
        response = requests.get(url, headers=headers)
        files = response.json()
        impact_score = 0
        for file in files:
            filename = file['filename']
            changes = file['changes']
            # For simplicity, assume each file has equal importance
            file_importance = 1
            impact_score += file_importance * changes
        pr_impacts[pr_number] = {
            'author': pr_author,
            'impact_score': impact_score,
            'merged_at': pr['merged_at'],
        }
        time.sleep(1)  # Respect rate limits
    return pr_impacts

def aggregate_pr_metrics(pr_metrics, pr_impacts):
    """
    Aggregate PR metrics per contributor over time.
    """
    contributor_pr_metrics = defaultdict(lambda: {
        'total_static_score': 0,
        'total_llm_score': 0,
        'total_impact_score': 0,
        'pr_count': 0,
    })
    for pr_number in pr_metrics:
        author = pr_metrics[pr_number]['author']
        contributor_pr_metrics[author]['total_static_score'] += pr_metrics[pr_number]['static_score']
        if pr_metrics[pr_number]['llm_score'] is not None:
            contributor_pr_metrics[author]['total_llm_score'] += pr_metrics[pr_number]['llm_score']
        contributor_pr_metrics[author]['pr_count'] += 1
    for pr_number in pr_impacts:
        author = pr_impacts[pr_number]['author']
        contributor_pr_metrics[author]['total_impact_score'] += pr_impacts[pr_number]['impact_score']
    # Calculate averages
    for author in contributor_pr_metrics:
        pr_count = contributor_pr_metrics[author]['pr_count']
        contributor_pr_metrics[author]['average_static_score'] = contributor_pr_metrics[author]['total_static_score'] / pr_count
        total_llm_score = contributor_pr_metrics[author]['total_llm_score']
        contributor_pr_metrics[author]['average_llm_score'] = (total_llm_score / pr_count) if total_llm_score else None
        contributor_pr_metrics[author]['average_impact_score'] = contributor_pr_metrics[author]['total_impact_score'] / pr_count
    return contributor_pr_metrics
