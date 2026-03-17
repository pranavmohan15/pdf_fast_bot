"""
main.py — FastAPI backend for the RAG chatbot.
"""

import os
import shutil
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag import RAGBot


bot = RAGBot()

DEFAULT_PDF = os.path.join(os.path.dirname(__file__), "data", "knowledge.pdf")


@asynccontextmanager
async def lifespan(app: FastAPI):

    if os.path.exists(DEFAULT_PDF):
        print(f"[Startup] Loading default PDF: {DEFAULT_PDF}")
        bot.load_pdf(DEFAULT_PDF)
    else:
        print("[Startup] No default PDF found.")

    yield


app = FastAPI(
    title="RAG Chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    question: str


class UploadResponse(BaseModel):
    message: str
    chunk_count: int


@app.get("/health")
def health():
    return {"status": "ok", "pdf_loaded": bot.loaded}


@app.post("/upload-pdf", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        count = bot.load_pdf(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)

    return UploadResponse(
        message=f"PDF '{file.filename}' processed successfully.",
        chunk_count=count,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        answer = bot.ask(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(question=req.question, answer=answer)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)