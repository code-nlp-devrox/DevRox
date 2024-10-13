from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from mangum import Mangum  # AWS Lambda adapter
from utils import (
    load_embedding_store,
    retrieve_relevant_chunks,
    build_prompt,
    get_chatgpt_response
)

app = FastAPI()

# Load embedding store at startup
index, texts, metadata = load_embedding_store()

class Question(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(question: Question):
    if not question.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        code_snippets = retrieve_relevant_chunks(question.question, index, texts)
        prompt = build_prompt(question.question, code_snippets)
        answer = get_chatgpt_response(prompt)
        return {
            "answer": answer,
            "relevant_code_snippets": code_snippets
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# AWS Lambda handler
handler = Mangum(app)

