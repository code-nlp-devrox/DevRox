# utils.py

import numpy as np
import faiss
import openai
from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    TOP_K,
    FAISS_INDEX_PATH,
    TEXTS_PATH,
    METADATA_PATH
)

openai.api_key = OPENAI_API_KEY

def load_embedding_store():
    index = faiss.read_index(FAISS_INDEX_PATH)
    texts = np.load(TEXTS_PATH, allow_pickle=True)
    metadata = np.load(METADATA_PATH, allow_pickle=True)
    return index, texts, metadata

def retrieve_relevant_chunks(query, index, texts, k=TOP_K):
    query_embedding = get_query_embedding(query)
    D, I = index.search(np.array([query_embedding]).astype('float32'), k)
    relevant_texts = [texts[i] for i in I[0]]
    return relevant_texts

def get_query_embedding(query):
    response = openai.Embedding.create(
        input=[query],
        engine=EMBEDDING_MODEL
    )
    query_embedding = response['data'][0]['embedding']
    return query_embedding

def build_prompt(question, code_snippets):
    prompt = (
        "You are an AI assistant that helps with code analysis.\n\n"
        "Here are some relevant code snippets from the codebase:\n"
    )
    for idx, snippet in enumerate(code_snippets):
        prompt += f"Snippet {idx+1}:\n\n{snippet}\n\n"
    prompt += f"Question: {question}\n\n"
    prompt += "Please provide a detailed and helpful answer."
    return prompt

def get_chatgpt_response(prompt):
    response = openai.ChatCompletion.create(
        model='gpt-3.5-turbo',
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=500,
        temperature=0
    )
    answer = response['choices'][0]['message']['content']
    return answer

def read_and_chunk_file(file_path, max_chunk_size=500):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except UnicodeDecodeError:
        # Skip files that can't be decoded
        return []
    chunks = [content[i:i+max_chunk_size] for i in range(0, len(content), max_chunk_size)]
    return chunks
