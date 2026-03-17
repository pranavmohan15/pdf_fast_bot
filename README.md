# RAG Chatbot — Full Stack (FastAPI + React + FAISS + OpenAI)

A PDF-grounded customer support chatbot built with:

| Layer | Technology |
|------|-------------|
| Backend framework | FastAPI + Uvicorn |
| PDF reading | pypdf |
| Chunking | tiktoken (token-based + overlap) |
| Embeddings | OpenAI text-embedding-3-small |
| Vector DB | FAISS (local CPU) |
| Answer generation | OpenAI gpt-4o-mini |
| Frontend | React + Vite |

---

# Folder Structure

rag-chatbot/

backend/  
 ├── main.py ← FastAPI app (upload PDF, chat endpoint)  
 ├── rag.py ← Core RAG pipeline  
 ├── make_pdf.py ← Generates sample Insurance FAQ PDF  
 ├── requirements.txt ← Python dependencies  
 └── data/ ← Place your PDFs here  

frontend/  
 ├── src/  
 │ ├── App.jsx  
 │ ├── ChatModal.jsx ← Chat widget UI  
 │ └── main.jsx  
 ├── index.html  
 ├── package.json  
 └── vite.config.js  

---

# Quick Start

## 1. Clone & set up backend

cd backend

python -m venv venv

source venv/bin/activate

# Windows
venv\Scripts\activate

pip install -r requirements.txt

---

## 2. Set OpenAI API Key

Mac / Linux

export OPENAI_API_KEY="sk-..."

Windows

set OPENAI_API_KEY=sk-...

---

## 3. (Optional) Generate a sample PDF

python make_pdf.py

This creates:

backend/data/knowledge.pdf

---

## 4. Start FastAPI server

uvicorn main:app --reload --port 8000

Open Swagger docs:

http://localhost:8000/docs

---

## 5. Start React Frontend

cd ../frontend

npm install

npm run dev

Open:

http://localhost:5173

---

# How the RAG Pipeline Works

User Question  
↓  
Embed question (text-embedding-3-small)  
↓  
FAISS search → Top-4 matching chunks  
↓  
Build prompt (system + context + question)  
↓  
OpenAI chat (gpt-4o-mini)  
↓  
Answer returned to frontend

---

# API Endpoints

| Method | Path | Description |
|------|------|-------------|
| GET | /health | Check if backend is running and PDF loaded |
| POST | /upload-pdf | Upload a PDF to build vector index |
| POST | /chat | Ask a question and get an answer |

---

# Example Chat Request

POST /chat

```json
{
  "question": "What is a deductible?"
}

Response

{
  "question": "What is a deductible?",
  "answer": "A deductible is the amount you pay out of pocket before insurance starts paying."
}