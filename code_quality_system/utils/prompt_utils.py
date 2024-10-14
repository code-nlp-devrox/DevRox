import json

# Load fix recommendations from a JSON file or define a dictionary
fix_recommendations = {
    'py/unused-import': 'Remove unused imports to clean up the code.',
    # Add more mappings as needed
}

def construct_proposer_prompt(issue, source_code):
    description = f"We are fixing code that has been flagged for the CodeQL warning titled '{issue['ruleId']}' which has the following description:\n{issue['message']}\n\n"
    recommendation = f"The recommended way to fix code flagged for this warning is:\n{fix_recommendations.get(issue['ruleId'], 'Please refer to the official documentation for fix recommendations.')}\n\n"
    code_snippet = f"Here is the code that needs to be fixed:\n```python\n{source_code}\n```\n\n"
    prompt = description + recommendation + code_snippet + "Please provide the fixed code, ensuring you only make necessary changes to resolve the issue."
    return prompt

def construct_ranker_prompt(issue, original_code, revised_code):
    prompt = f"""
    You are an expert code reviewer. The following code has been revised to fix the issue '{issue['ruleId']}' described as: {issue['message']}.
    
    **Original Code:**
    ```python
    {original_code}
    ```
    
    **Revised Code:**
    ```python
    {revised_code}
    ```
    Please evaluate the revised code and provide a score from 0 to 3 based on the following criteria:

    3 (Strong Accept): The revision correctly fixes the issue without introducing any new issues.
    2 (Weak Accept): The revision fixes the issue but may have minor issues.
    1 (Weak Reject): The revision attempts to fix the issue but is incorrect.
    0 (Strong Reject): The revision does not fix the issue or introduces significant new issues.
    Provide the score and a brief explanation. 
    """
    return prompt