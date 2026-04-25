import logging
import os
import re
import shutil
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from config import settings
from document_loader import UPLOAD_DIR, load_folder_chunks, scan_folder
from rag import answer
from vector_store import add_documents, clear_cache, get_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _ingest_new_docs() -> None:
    try:
        store = get_store()
        existing = store._collection.get(include=["metadatas"])
        metadatas = existing.get("metadatas") or []
        already_indexed: set[str] = {metadata.get("source", "") for metadata in metadatas}

        new_docs = load_folder_chunks(already_indexed)
        for filename, chunks in new_docs:
            add_documents(chunks)
            logger.info(f"[startup] indexed {len(chunks)} chunks from {filename}")

        if not new_docs:
            logger.info("[startup] no new documents to index")
    except Exception as exc:
        logger.warning(f"[startup] document ingestion failed (non-blocking): {exc}")
        logger.warning("[startup] app will continue running but RAG may not have indexed documents")


def _verify_admin_access(x_admin_key: str | None) -> None:
    if not settings.protect_admin_endpoints:
        return
    if not settings.admin_api_key:
        logger.error("PROTECT_ADMIN_ENDPOINTS=true but ADMIN_API_KEY is empty.")
        raise HTTPException(status_code=500, detail="Admin API key is not configured.")
    if x_admin_key != settings.admin_api_key:
        raise HTTPException(status_code=401, detail="Invalid admin key.")


def _safe_chroma_dir() -> str:
    target = os.path.abspath(settings.chroma_persist_dir)
    if target in {"", os.path.abspath(os.sep)}:
        raise HTTPException(status_code=500, detail="Unsafe CHROMA_PERSIST_DIR configuration.")
    return target


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Starting app with LLM provider=%s model=%s embedding_model=%s",
        settings.llm_provider,
        settings.llm_model,
        settings.multilingual_embed_model if settings.use_multilingual_embeddings else settings.embedding_model,
    )
    _ingest_new_docs()
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)

cors_origins = settings.parsed_cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

allowed_hosts = settings.parsed_allowed_hosts
if allowed_hosts != ["*"]:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]
    model: str


@app.get("/api/health")
def health():
    try:
        store = get_store()
        total_chunks = store._collection.count()
        return {
            "status": "ok",
            "llm_provider": settings.llm_provider,
            "model": settings.llm_model,
            "embedding_model": settings.multilingual_embed_model
            if settings.use_multilingual_embeddings
            else settings.embedding_model,
            "llm_base_url": settings.llm_base_url or None,
            "documents_folder": str(UPLOAD_DIR.resolve()),
            "total_chunks": total_chunks,
            "protect_admin_endpoints": settings.protect_admin_endpoints,
        }
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        raise HTTPException(status_code=500, detail="Health check failed")


@app.get("/api/documents")
def list_documents():
    try:
        store = get_store()
        existing = store._collection.get(include=["metadatas"])
        metadatas = existing.get("metadatas") or []
        already_indexed: set[str] = {metadata.get("source", "") for metadata in metadatas}

        files = scan_folder()
        return {
            "documents_folder": str(UPLOAD_DIR.resolve()),
            "files": [{"name": path.name, "indexed": path.name in already_indexed} for path in files],
            "total_chunks": len(metadatas),
        }
    except Exception as exc:
        logger.error(f"Error listing documents: {exc}")
        raise HTTPException(status_code=500, detail="Failed to list documents")


@app.post("/api/ingest")
def ingest(x_admin_key: str | None = Header(default=None, alias="X-Admin-Key")):
    _verify_admin_access(x_admin_key)
    try:
        store = get_store()
        existing = store._collection.get(include=["metadatas"])
        metadatas = existing.get("metadatas") or []
        already_indexed: set[str] = {metadata.get("source", "") for metadata in metadatas}

        new_docs = load_folder_chunks(already_indexed)
        if not new_docs:
            return {"message": "No new documents found.", "processed": [], "total_chunks_added": 0}

        processed: list[str] = []
        total_chunks_added = 0
        for filename, chunks in new_docs:
            add_documents(chunks)
            processed.append(filename)
            total_chunks_added += len(chunks)
            logger.info(f"Indexed {len(chunks)} chunks from {filename}")

        return {
            "message": f"Indexed {len(processed)} new document(s).",
            "processed": processed,
            "total_chunks_added": total_chunks_added,
        }
    except Exception as exc:
        logger.error(f"Error during ingestion: {exc}")
        raise HTTPException(status_code=500, detail="Ingestion failed")


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if len(question) > 1000:
        raise HTTPException(status_code=400, detail="Question is too long. Maximum 1000 characters allowed.")

    question = re.sub(r"<[^>]+>", "", question)
    question = re.sub(r"\s+", " ", question).strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = answer(question)
        logger.info(f"Answered question: {question[:50]}...")
        return result
    except Exception as exc:
        logger.error(f"RAG pipeline error for question '{question}': {exc}")
        raise HTTPException(status_code=500, detail="An error occurred while processing your question. Please try again.")


@app.delete("/api/reset")
def reset(x_admin_key: str | None = Header(default=None, alias="X-Admin-Key")):
    _verify_admin_access(x_admin_key)
    try:
        clear_cache()
        chroma_path = _safe_chroma_dir()
        if os.path.exists(chroma_path):
            shutil.rmtree(chroma_path)
            logger.info("Vector store cleared")
        return {"message": "Vector store cleared. Call /api/ingest to re-index documents."}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Error resetting store: {exc}")
        raise HTTPException(status_code=500, detail="Reset failed")


@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse("frontend/index.html")


if os.path.exists("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="static")