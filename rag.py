import os
import re

import faiss
import numpy as np
import requests
from docx import Document
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
MIN_SCORE = 0.35  # below this similarity the question is treated as out of scope

SYSTEM = (
    "You answer questions strictly using the provided context. "
    "If the answer is not in the context, reply exactly: "
    "I could not find this in the uploaded documents. "
    "Never use outside knowledge."
)


def read_file(file, name):
    """Return a list of (page_number, text)."""
    if name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    if name.lower().endswith(".docx"):
        text = "\n".join(p.text for p in Document(file).paragraphs)
        return [(1, text)]
    raise ValueError("Only PDF and DOCX files are supported")


def chunk_text(text, size=800, overlap=150):
    """Split on sentence boundaries, with overlap between chunks."""
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    chunks, cur = [], ""
    for s in sentences:
        if len(cur) + len(s) > size and cur:
            chunks.append(cur.strip())
            cur = cur[-overlap:] + " " + s
        else:
            cur += " " + s
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


class DocIndex:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL)
        self.chunks = []
        self.index = None
        self.bm25 = None

    def add(self, name, pages):
        for page, text in pages:
            for c in chunk_text(text):
                self.chunks.append({"doc": name, "page": page, "text": c})
        self._build()

    def _build(self):
        texts = [c["text"] for c in self.chunks]
        emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(np.asarray(emb, dtype="float32"))
        self.bm25 = BM25Okapi([t.lower().split() for t in texts])

    def search(self, query, k=4):
        """Hybrid search: FAISS + BM25 merged with reciprocal rank fusion."""
        if not self.chunks:
            return [], 0.0
        n = min(20, len(self.chunks))
        q = self.model.encode([query], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), n)
        top_sem = float(scores[0][0])
        sem_rank = {int(i): r for r, i in enumerate(ids[0])}
        bm = self.bm25.get_scores(query.lower().split())
        bm_rank = {int(i): r for r, i in enumerate(np.argsort(bm)[::-1][:n])}
        fused = {
            i: 1 / (60 + sem_rank.get(i, n)) + 1 / (60 + bm_rank.get(i, n))
            for i in set(sem_rank) | set(bm_rank)
        }
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.chunks[i] for i in best], top_sem


def ask_llm(prompt):
    key = os.getenv("GEMINI_API_KEY")
    if key:
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        r = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=60)
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    r = requests.post(
        os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate"),
        json={"model": os.getenv("OLLAMA_MODEL", "llama3.2:3b"), "prompt": prompt, "stream": False},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["response"]


def answer(index, question, history):
    """Return (answer_text, [(doc, page), ...])."""
    hits, top = index.search(question)
    if not hits or top < MIN_SCORE:
        return "I could not find this in the uploaded documents.", []
    context = "\n\n".join(f"[{h['doc']} p.{h['page']}]\n{h['text']}" for h in hits)
    convo = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:])
    prompt = (
        f"{SYSTEM}\n\nConversation so far:\n{convo}\n\nContext:\n{context}\n\n"
        f"Question: {question}\nAnswer (cite sources like [doc p.N]):"
    )
    sources = sorted({(h["doc"], h["page"]) for h in hits})
    return ask_llm(prompt), sources
