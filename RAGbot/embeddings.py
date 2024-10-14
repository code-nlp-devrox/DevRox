import os
import glob
import numpy as np
import faiss
import openai
from tqdm import tqdm

from config import (
    OPENAI_API_KEY,
    CLONE_DIR,
    SUPPORTED_EXTENSIONS,
    EMBEDDING_MODEL,
    MAX_CHUNK_SIZE,
    FAISS_INDEX_PATH,
    TEXTS_PATH,
    METADATA_PATH
)

from utils import read_and_chunk_file

openai.api_key = OPENAI_API_KEY

def get_code_files():
    code_files = []
    for ext in SUPPORTED_EXTENSIONS:
        code_files.extend(glob.glob(f"{CLONE_DIR}/**/*{ext}", recursive=True))
    return code_files

def get_embeddings(texts):
    embeddings = []
    for i in tqdm(range(0, len(texts), 100)):
        batch = texts[i:i+100]
        response = openai.Embedding.create(
            input=batch,
            engine=EMBEDDING_MODEL
        )
        batch_embeddings = [data['embedding'] for data in response['data']]
        embeddings.extend(batch_embeddings)
    return embeddings

def create_faiss_index(embeddings):
    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    return index

def create_embedding_store():
    code_files = get_code_files()
    texts = []
    metadata = []
    print("Processing code files...")
    for file_path in tqdm(code_files):
        chunks = read_and_chunk_file(file_path, MAX_CHUNK_SIZE)
        texts.extend(chunks)
        metadata.extend([{'file_path': file_path}] * len(chunks))
    print("Generating embeddings...")
    embeddings = get_embeddings(texts)
    print("Creating FAISS index...")
    index = create_faiss_index(embeddings)
    # Save index and metadata
    faiss.write_index(index, FAISS_INDEX_PATH)
    np.save(TEXTS_PATH, texts)
    np.save(METADATA_PATH, metadata)
    print("Embedding store created successfully.")

if __name__ == "__main__":
    create_embedding_store()
