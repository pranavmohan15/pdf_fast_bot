"""
rag.py — Core RAG pipeline
 - PDF reading (pypdf)
 - Chunking (token-based with overlap using tiktoken)
 - Embeddings (OpenAI text-embedding-3-small)
 - Vector store (FAISS)
 - Retrieval (semantic search)
 - Answer gen (OpenAI chat completions)
"""

import os
import numpy as np
import faiss
import tiktoken
from pypdf import PdfReader
from openai import OpenAI

# ─── Config ──────────────────────────────────────────────────────────────────
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", "450"))
OVERLAP_TOKENS = int(os.getenv("OVERLAP_TOKENS", "80"))
TOP_K = int(os.getenv("TOP_K", "4"))

client = OpenAI()  # reads OPENAI_API_KEY from env


# ─── Level-1: PDF Reading ────────────────────────────────────────────────────
def read_pdf(path: str) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


# ─── Level-3: Chunking ───────────────────────────────────────────────────────
def chunk_text(
    text: str,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[str]:
    """Token-based chunking with overlap."""
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + chunk_tokens
        chunk = enc.decode(tokens[start:end])
        chunks.append(chunk)

        start = end - overlap_tokens
        if start < 0:
            start = 0

    return chunks


# ─── Level-4: Embeddings ─────────────────────────────────────────────────────
def embed_texts(texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vectors = [d.embedding for d in resp.data]
    return np.array(vectors, dtype="float32")


def embed_query(query: str) -> np.ndarray:
    return embed_texts([query])


# ─── Level-5: Vector Store (FAISS) ───────────────────────────────────────────
def build_index(vectors: np.ndarray) -> faiss.IndexFlatL2:
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    return index


# ─── Level-5: Retrieval ──────────────────────────────────────────────────────
def retrieve(
    query: str,
    index: faiss.IndexFlatL2,
    chunks: list[str],
    k: int = TOP_K,
) -> list[str]:

    qvec = embed_query(query)
    _scores, ids = index.search(qvec, k)

    results = []

    for i in ids[0]:
        if i == -1:
            continue
        results.append(chunks[i])

    return results


# ─── Level-6: Answer Generation ──────────────────────────────────────────────
def generate_answer(user_question: str, retrieved_chunks: list[str]) -> str:

    context = "\n\n---\n\n".join(retrieved_chunks)

    system_prompt = (
        "You are a helpful customer support assistant. "
        "Use ONLY the provided context to answer the user's question. "
        "If the answer is not in the context, say you don't know. "
        "Keep answers concise and friendly."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {user_question}",
        },
    ]

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        max_tokens=512,
        temperature=0.2,
    )

    return response.choices[0].message.content


# ─── RAGBot Class ────────────────────────────────────────────────────────────
class RAGBot:

    def __init__(self):
        self.chunks: list[str] = []
        self.index: faiss.IndexFlatL2 | None = None
        self.loaded: bool = False

    def load_pdf(self, path: str) -> int:

        print(f"[RAGBot] Reading PDF: {path}")

        text = read_pdf(path)

        print("[RAGBot] Chunking text…")
        self.chunks = chunk_text(text)

        print(f"[RAGBot] Embedding {len(self.chunks)} chunks…")
        vectors = embed_texts(self.chunks)

        print("[RAGBot] Building FAISS index…")
        self.index = build_index(vectors)

        self.loaded = True

        print(f"[RAGBot] Ready. {len(self.chunks)} chunks indexed.")

        return len(self.chunks)

    def ask(self, question: str) -> str:

        if not self.loaded or self.index is None:
            return "No PDF loaded. Please upload a PDF first."

        top_chunks = retrieve(question, self.index, self.chunks)

        answer = generate_answer(question, top_chunks)

        return answer