import os
import shutil
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import settings
from document_loader import load_folder_chunks, scan_folder, UPLOAD_DIR
from rag import answer
from vector_store import add_documents, get_store


# ── Startup: auto-ingest any .docx in documents/ ─────────────────────────────

def _ingest_new_docs():
    store = get_store()
    existing = store._collection.get(include=["metadatas"])
    already_indexed: set[str] = {m.get("source", "") for m in existing["metadatas"]}

    new_docs = load_folder_chunks(already_indexed)
    for filename, chunks in new_docs:
        add_documents(chunks)
        print(f"[startup] indexed {len(chunks)} chunks from {filename}")

    if not new_docs:
        print("[startup] no new documents to index")


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _ingest_new_docs()
    yield


app = FastAPI(title="Admission Chatbot API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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
    return {
        "status": "ok",
        "model": settings.ollama_model,
        "embed_model": settings.ollama_embed_model,
        "ollama_url": settings.ollama_base_url,
        "documents_folder": str(UPLOAD_DIR.resolve()),
    }


@app.get("/api/documents")
def list_documents():
    """Show files in the folder and whether each is indexed."""
    store = get_store()
    existing = store._collection.get(include=["metadatas"])
    already_indexed: set[str] = {m.get("source", "") for m in existing["metadatas"]}

    files = scan_folder()
    return {
        "documents_folder": str(UPLOAD_DIR.resolve()),
        "files": [
            {"name": p.name, "indexed": p.name in already_indexed}
            for p in files
        ],
        "total_chunks": len(existing["ids"]),
    }


@app.post("/api/ingest")
def ingest():
    """Manually trigger indexing of any new .docx files in the documents/ folder."""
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

    return {
        "message": f"Indexed {len(processed)} new document(s).",
        "processed": processed,
        "total_chunks_added": total,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = answer(req.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {exc}")

    return result


@app.delete("/api/reset")
def reset():
    if os.path.exists(settings.chroma_persist_dir):
        shutil.rmtree(settings.chroma_persist_dir)
    return {"message": "Vector store cleared. Restart the server to re-index documents."}


# ── Frontend static files (must come after all API routes) ────────────────────

@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse("frontend/index.html")

if os.path.exists("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="static")
