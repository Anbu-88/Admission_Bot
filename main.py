import os
import re
import shutil
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import settings
from document_loader import load_folder_chunks, scan_folder, UPLOAD_DIR
from rag import answer
from vector_store import add_documents, clear_cache, get_store

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Startup: auto-ingest any .docx in documents/ ─────────────────────────────

def _ingest_new_docs():
    try:
        store = get_store()
        existing = store._collection.get(include=["metadatas"])
        already_indexed: set[str] = {m.get("source", "") for m in existing["metadatas"]}

        new_docs = load_folder_chunks(already_indexed)
        for filename, chunks in new_docs:
            add_documents(chunks)
            logger.info(f"[startup] indexed {len(chunks)} chunks from {filename}")

        if not new_docs:
            logger.info("[startup] no new documents to index")
    except Exception as e:
        logger.warning(f"[startup] document ingestion failed (non-blocking): {e}")
        logger.warning("[startup] app will continue running but RAG may not have indexed documents")


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _ingest_new_docs()
    yield


app = FastAPI(title="Admission Chatbot API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],  # Restrict to specific origins for security
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]
    model: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    try:
        store = get_store()
        total_chunks = store._collection.count()
        return {
            "status": "ok",
            "model": settings.ollama_model,
            "embed_model": settings.ollama_embed_model,
            "ollama_url": settings.ollama_base_url,
            "documents_folder": str(UPLOAD_DIR.resolve()),
            "total_chunks": total_chunks,
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


@app.get("/api/documents")
def list_documents():
    try:
        store = get_store()
        existing = store._collection.get(include=["metadatas"])
        metadatas = existing.get("metadatas", [])
        already_indexed: set[str] = {m.get("source", "") for m in metadatas}

        files = scan_folder()
        return {
            "documents_folder": str(UPLOAD_DIR.resolve()),
            "files": [
                {"name": p.name, "indexed": p.name in already_indexed}
                for p in files
            ],
            "total_chunks": len(metadatas),
        }
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail="Failed to list documents")


@app.post("/api/ingest")
def ingest():
    try:
        store = get_store()
        existing = store._collection.get(include=["metadatas"])
        already_indexed: set[str] = {m.get("source", "") for m in existing["metadatas"]}

        new_docs = load_folder_chunks(already_indexed)
        if not new_docs:
            return {"message": "No new documents found.", "processed": [], "total_chunks_added": 0}

        processed = []
        total = 0
        for filename, chunks in new_docs:
            add_documents(chunks)
            processed.append(filename)
            total += len(chunks)
            logger.info(f"Indexed {len(chunks)} chunks from {filename}")

        return {
            "message": f"Indexed {len(processed)} new document(s).",
            "processed": processed,
            "total_chunks_added": total,
        }
    except Exception as e:
        logger.error(f"Error during ingestion: {e}")
        raise HTTPException(status_code=500, detail="Ingestion failed")


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if len(question) > 1000:
        raise HTTPException(status_code=400, detail="Question is too long. Maximum 1000 characters allowed.")
    question = re.sub(r'<[^>]+>', '', question)
    question = re.sub(r'\s+', ' ', question).strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = answer(question)
        logger.info(f"Answered question: {question[:50]}...")
        return result
    except Exception as exc:
        logger.error(f"RAG pipeline error for question '{question}': {exc}")
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {exc}")


@app.delete("/api/reset")
def reset():
    try:
        clear_cache()
        if os.path.exists(settings.chroma_persist_dir):
            shutil.rmtree(settings.chroma_persist_dir)
            logger.info("Vector store cleared")
        return {"message": "Vector store cleared. Call /api/ingest to re-index documents."}
    except Exception as e:
        logger.error(f"Error resetting store: {e}")
        raise HTTPException(status_code=500, detail="Reset failed")


# ── Frontend static files (must come after all API routes) ────────────────────

@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse("frontend/index.html")

if os.path.exists("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="static")
