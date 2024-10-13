import openai
from config import OPENAI_API_KEY

openai.api_key = OPENAI_API_KEY

def generate_code_revision(prompt):
    try:
        response = openai.ChatCompletion.create(
            model='gpt-3.5-turbo',  # Or use 'gpt-4' if available
            messages=[
                {"role": "system", "content": "You are a helpful assistant that fixes code quality issues."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1500,
            temperature=0,
        )
        revised_code = response['choices'][0]['message']['content']
        return extract_code_block(revised_code)
    except Exception as e:
        print(f"Error generating code revision: {e}")
        return None

def rank_revision(prompt):
    try:
        response = openai.ChatCompletion.create(
            model='gpt-4',  # Use GPT-4 for better reasoning if available
            messages=[
                {"role": "system", "content": "You are an expert code reviewer."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=500,
            temperature=0,
        )
        evaluation = response['choices'][0]['message']['content']
        return parse_ranker_response(evaluation)
    except Exception as e:
        print(f"Error ranking revision: {e}")
        return None, None

def extract_code_block(text):
    # Extract the code block from the assistant's response
    import re
    code_match = re.search(r'```python(.*?)```', text, re.DOTALL)
    if code_match:
        return code_match.group(1).strip()
    else:
        return text.strip()

def parse_ranker_response(response_text):
    lines = response_text.strip().split('\n')
    score = None
    explanation = ''
    for line in lines:
        if 'score' in line.lower():
            # Extract score
            score_match = re.search(r'(\d)', line)
            if score_match:
                score = int(score_match.group(1))
        else:
            explanation += line + '\n'
    return score, explanation.strip()
