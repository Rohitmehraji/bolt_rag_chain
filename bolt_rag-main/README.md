# FastAPI RAG App (Upload + Query)

This repository is now a working end-to-end RAG system with:
- document upload (`.pdf`, `.txt`, `.md`, `.csv`)
- chunking + embeddings (`sentence-transformers/all-MiniLM-L6-v2`)
- vector search with FAISS (persisted to disk)
- answer generation via OpenAI-compatible chat completions
- web UI at `/`

## 1) Install

```bash
cd bolt_rag-main
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Environment variables

Create `.env` in `bolt_rag-main/`:

```env
OPENAI_API_KEY=your_openai_key
# Optional
OPENAI_MODEL=gpt-4o-mini
DATABASE_URL=sqlite:///./rag.db
UPLOAD_DIR=app/uploads
```

## 3) Run

```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000`.

## 4) API

- `GET /health`
- `POST /upload` (multipart form key: `files`, supports multiple files)
- `POST /query` with JSON body:
  ```json
  {"question": "What does the document say about ...?"}
  ```
- `POST /ask-question/` (alias to `/query` for backward compatibility)
- `GET /download/{source_name}`

## Notes

- If `OPENAI_API_KEY` is missing, retrieval still works and the app returns a context-preview fallback instead of an LLM-generated answer.
- FAISS index is stored at `app/vector.index`.
- Uploaded files are stored in `app/uploads/`.
