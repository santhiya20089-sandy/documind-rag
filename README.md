
# DocuMind: Enterprise Document Intelligence Assistant (RAG)

Ask natural-language questions about PDF and Word documents. Answers come only from your documents,
with a source citation (document name and page number) for every answer.

## Problem
A law firm with 500,000+ pages of PDFs loses about 40% of billable hours searching manually.
DocuMind answers questions across many large documents and refuses to guess when the answer is not there.

## Features
- PDF and Word upload, multiple documents at once
- Sentence-aware chunking with overlap
- Embeddings: BAAI/bge-small-en-v1.5
- Hybrid retrieval: FAISS (semantic) + BM25 (keyword), fused with reciprocal rank fusion
- Source citations: document name and page number
- Out-of-scope guard: answers "I could not find this in the uploaded documents."
- Conversational memory (last 3 turns)
- Live CPU/RAM monitor
- Fully offline option with Ollama (Llama 3.2 3B), or Gemini free tier

## Files
| File | Purpose |
|---|---|
| `rag.py` | Loading, chunking, hybrid search, LLM call |
| `app.py` | Streamlit chat interface |
| `requirements.txt` | Python packages |
| `Dockerfile` | Container setup |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Choose an LLM
**Offline (private):** install [Ollama](https://ollama.com), then run `ollama pull llama3.2:3b`.

**Online (Gemini free tier):**
```bash
export GEMINI_API_KEY=your_key
```

## Docker
```bash
docker build -t documind .
docker run -p 8501:8501 -e GEMINI_API_KEY=your_key documind
```

## Test result
On a sample contract, a relevant question scored 0.77 similarity and an unrelated question scored 0.39,
so the out-of-scope threshold is set between them (0.55). Tune it on your own documents.

## AWS free tier
- EC2 t2.micro for the Streamlit app
- S3 for document storage
- CloudWatch Logs for monitoring

## Roadmap
- Cross-encoder re-ranking
- HyDE query expansion
- Voice input and text-to-speech
- Celery + Redis for large-document processing
- Agentic multi-step retrieval

## Limitations
- The index is rebuilt in memory on each upload (fine for hundreds of pages, not 500,000)
- Scanned PDFs without text need OCR first
- Retrieval accuracy has not been formally benchmarked yet
