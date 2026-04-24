import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import openai
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import db
from app.models.models import DocumentChunk, Feedback
from app.models.pydantic_models import AnswerOutput, AnswerResponse, QuestionInput, ThumbsAction

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "app" / "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_IDS_PATH = BASE_DIR / "app" / "vector_ids.npy"
VECTOR_EMBEDDINGS_PATH = BASE_DIR / "app" / "vector_embeddings.npy"
FAISS_INDEX_PATH = BASE_DIR / "app" / "vector.index"

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
HASHING_DIM = int(os.getenv("HASHING_EMBEDDING_DIM", "768"))
HASHING_VECTORIZER = HashingVectorizer(n_features=HASHING_DIM, alternate_sign=False, norm=None)

try:
    EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    EMBED_DIM = EMBEDDING_MODEL.get_sentence_embedding_dimension()
    EMBEDDING_BACKEND = "sentence-transformers"
except Exception:
    EMBEDDING_MODEL = None
    EMBED_DIM = HASHING_DIM
    EMBEDDING_BACKEND = "hashing-fallback"

openai.api_key = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.ids: List[str] = []
        self.embeddings = np.empty((0, dim), dtype="float32")
        self.use_faiss = faiss is not None
        self.index = faiss.IndexFlatIP(dim) if self.use_faiss else None

    @property
    def ntotal(self) -> int:
        return len(self.ids)

    def load(self) -> None:
        if VECTOR_IDS_PATH.exists():
            self.ids = np.load(VECTOR_IDS_PATH, allow_pickle=True).tolist()
        if self.use_faiss and FAISS_INDEX_PATH.exists():
            self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        elif VECTOR_EMBEDDINGS_PATH.exists():
            self.embeddings = np.load(VECTOR_EMBEDDINGS_PATH).astype("float32")

    def add(self, ids: List[str], vectors: np.ndarray) -> None:
        self.ids.extend(ids)
        if self.use_faiss:
            self.index.add(vectors)
        else:
            self.embeddings = np.vstack([self.embeddings, vectors])

    def search(self, query_vector: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.ntotal == 0:
            return np.array([[]]), np.array([[]], dtype=int)
        k = min(top_k, self.ntotal)
        if self.use_faiss:
            return self.index.search(query_vector, k)

        sims = np.dot(self.embeddings, query_vector[0])
        top_idx = np.argsort(-sims)[:k]
        return sims[top_idx][None, :], top_idx[None, :]

    def persist(self) -> None:
        np.save(VECTOR_IDS_PATH, np.array(self.ids, dtype=object))
        if self.use_faiss:
            faiss.write_index(self.index, str(FAISS_INDEX_PATH))
        else:
            np.save(VECTOR_EMBEDDINGS_PATH, self.embeddings)


VECTOR_STORE = VectorStore(EMBED_DIM)
VECTOR_STORE.load()

db.Base.metadata.create_all(bind=db.engine)

app = FastAPI(title="RAG Document Intelligence", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def _chunk_text(text: str, chunk_size: int = 900, overlap: int = 180) -> List[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks, start = [], 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def _extract_text(file_path: Path, filename: str) -> str:
    ext = file_path.suffix.lower()
    if ext in {".txt", ".md", ".csv"}:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception as exc:
            raise HTTPException(status_code=500, detail="PDF support requires 'pypdf' dependency.") from exc
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise HTTPException(status_code=400, detail=f"Unsupported file type: {Path(filename).suffix.lower()}")


def _embed_texts(texts: List[str]) -> np.ndarray:
    if EMBEDDING_MODEL is not None:
        vectors = EMBEDDING_MODEL.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype="float32")

    matrix = HASHING_VECTORIZER.transform(texts).astype("float32")
    dense = matrix.toarray()
    dense = normalize(dense, norm="l2", axis=1)
    return np.asarray(dense, dtype="float32")


def _load_existing_vectors(session: Session) -> None:
    if VECTOR_STORE.ntotal > 0:
        return
    rows = session.query(DocumentChunk).order_by(DocumentChunk.uploaded_at.asc()).all()
    if not rows:
        return
    vectors = _embed_texts([r.text for r in rows])
    VECTOR_STORE.add([r.id for r in rows], vectors)
    VECTOR_STORE.persist()


def _generate_answer(question: str, context_chunks: List[str]) -> str:
    if not context_chunks:
        return "The documents don't contain sufficient information to answer this question."
    if not openai.api_key:
        return f"OPENAI_API_KEY missing. Top matching context: {context_chunks[0][:500]}"

    context_text = "\n\n".join(context_chunks)
    prompt = (
        "Answer using only the provided context. If answer is unavailable, say so.\n\n"
        f"Context:\n{context_text}\n\nQuestion:\n{question}"
    )
    response = openai.ChatCompletion.create(
        model=OPENAI_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": "You are a helpful RAG assistant."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=700,
    )
    return response["choices"][0]["message"]["content"].strip()


@app.on_event("startup")
def on_startup() -> None:
    db.Base.metadata.create_all(bind=db.engine)
    session = db.SessionLocal()
    try:
        _load_existing_vectors(session)
    finally:
        session.close()


@app.get("/", response_class=HTMLResponse)
def serve_index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "index_size": VECTOR_STORE.ntotal,
        "vector_backend": "faiss" if VECTOR_STORE.use_faiss else "numpy-fallback",
        "openai_configured": bool(openai.api_key),
        "embedding_backend": EMBEDDING_BACKEND,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...), session: Session = Depends(db.get_db_connection)):
    uploaded = []
    for file in files:
        filename = file.filename or f"upload-{uuid.uuid4().hex}.txt"
        path = UPLOAD_DIR / filename
        path.write_bytes(await file.read())

        text = _extract_text(path, filename)
        chunks = _chunk_text(text)
        if not chunks:
            continue

        chunk_ids = [str(uuid.uuid4()) for _ in chunks]
        vectors = _embed_texts(chunks)
        VECTOR_STORE.add(chunk_ids, vectors)

        for i, (chunk_id, chunk_text) in enumerate(zip(chunk_ids, chunks), start=1):
            session.add(
                DocumentChunk(
                    id=chunk_id,
                    source=Path(filename).stem,
                    text=chunk_text,
                    page_number=i,
                    embedding_dim=EMBED_DIM,
                )
            )

        uploaded.append({"file": filename, "chunks": len(chunks)})

    if not uploaded:
        raise HTTPException(status_code=400, detail="No supported file with readable content was uploaded.")

    session.commit()
    VECTOR_STORE.persist()
    return {"message": "Documents uploaded and indexed.", "files": uploaded}


@app.post("/query", response_model=AnswerResponse)
def query_documents(input_data: QuestionInput, session: Session = Depends(db.get_db_connection)):
    if VECTOR_STORE.ntotal == 0:
        raise HTTPException(status_code=400, detail="No indexed documents. Upload files first.")

    query_vector = _embed_texts([input_data.question])
    scores, indices = VECTOR_STORE.search(query_vector, 6)
    matched_ids = [VECTOR_STORE.ids[i] for i in indices[0] if 0 <= i < len(VECTOR_STORE.ids)]
    if not matched_ids:
        raise HTTPException(status_code=404, detail="No relevant documents found.")

    rows = session.query(DocumentChunk).filter(DocumentChunk.id.in_(matched_ids)).all()
    row_map = {r.id: r for r in rows}

    answers: List[AnswerOutput] = []
    contexts: List[str] = []
    sources = set()
    for pos, chunk_id in enumerate(matched_ids):
        row = row_map.get(chunk_id)
        if not row:
            continue
        score = float(scores[0][pos]) if pos < len(scores[0]) else 0.0
        answers.append(AnswerOutput(content=row.text, source=row.source, source_document=row.source, score=score))
        contexts.append(row.text)
        sources.add(row.source)

    final_answer = _generate_answer(input_data.question, contexts)
    return AnswerResponse(
        question=input_data.question,
        final_answer=final_answer,
        answers=answers,
        source_document=f"Sources: {', '.join(sorted(sources))}" if sources else "Unknown Document",
    )


@app.post("/ask-question/", response_model=AnswerResponse)
def ask_question_alias(input_data: QuestionInput, session: Session = Depends(db.get_db_connection)):
    return query_documents(input_data, session)


@app.get("/download/{source_name}")
async def download_file(source_name: str):
    for ext in [".pdf", ".txt", ".md", ".csv"]:
        fp = UPLOAD_DIR / f"{source_name}{ext}"
        if fp.exists():
            return FileResponse(path=fp, filename=fp.name, media_type="application/octet-stream")
    raise HTTPException(status_code=404, detail="File not found")


@app.post("/feedback/")
async def feedback(payload: ThumbsAction, session: Session = Depends(db.get_db_connection)):
    item = Feedback(
        question=payload.question,
        answer=payload.answer,
        status=payload.comment in (None, ""),
        comments=payload.comment or "",
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    try:
        session.add(item)
        session.commit()
        session.refresh(item)
    except SQLAlchemyError as exc:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"message": "Feedback received", "id": item.id}


@app.get("/feedbacks/")
async def get_feedbacks(status: Optional[bool] = Query(None), session: Session = Depends(db.get_db_connection)):
    query = session.query(Feedback)
    if status is not None:
        query = query.filter(Feedback.status == status)
    rows = query.order_by(Feedback.created_at.desc()).all()
    return {
        "count": len(rows),
        "data": [
            {
                "id": r.id,
                "question": r.question,
                "answer": r.answer,
                "status": r.status,
                "comments": r.comments,
                "created_at": r.created_at,
                "updated_at": r.updated_at,
            }
            for r in rows
        ],
    }
