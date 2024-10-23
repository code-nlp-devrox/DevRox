# utils/llm_integration.py

import openai
import logging
from utils.helpers import extract_relevant_context
import config  # Import configuration variables

def analyze_with_llm(file_path, language, context, static_issues):
    openai.api_key = config.OPENAI_API_KEY
    llm_issues = []
    try:
        with open(file_path, 'r') as f:
            code_snippet = f.read()

        # Prepare context for LLM
        relevant_context = extract_relevant_context(context)

        # Define the prompt for the LLM
        prompt = (
            f"As an expert {language} developer, analyze the following code snippet in the context provided. "
            "Identify potential bugs, security vulnerabilities, and suggest improvements based on best practices. "
            "Also, consider the issues found by static analysis tools: {static_issues}. "
            "Provide a detailed explanation of any issues found."
        )

        # Create messages for ChatCompletion
        messages = [
            {"role": "system", "content": "You are a senior software engineer performing code review."},
            {"role": "user", "content": prompt.format(static_issues=static_issues)},
            {"role": "user", "content": f"Context:\n{relevant_context}\n\nCode:\n```{code_snippet}```"}
        ]

        # Call the OpenAI API
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=messages,
            max_tokens=1000,
            n=1,
            stop=None,
            temperature=0
        )
        analysis = response.choices[0].message.content.strip()

        # Process the LLM output into issues
        llm_issues.append({'type': 'LLM Analysis', 'details': analysis})
        logging.info(f"LLM analysis completed for {file_path}")

    except Exception as e:
        logging.error(f"LLM analysis failed for {file_path}: {e}")
    return llm_issues
