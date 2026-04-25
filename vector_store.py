import logging
import os
import shutil

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from chromadb.config import Settings as ChromaSettings
from config import settings

logger = logging.getLogger(__name__)
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
INDEX_SCHEMA_VERSION = "table-rows-v2"

# Global store cache to avoid re-initialization
_store_cache = None
_store_lock = __import__("threading").Lock()

def _get_embedding_model_name():
    if settings.use_multilingual_embeddings:
        return settings.multilingual_embed_model
    return settings.embedding_model

def _embeddings():
    model_name = _get_embedding_model_name()
    logger.info(f"Using Hugging Face embeddings model: {model_name}")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def _chroma_settings() -> ChromaSettings:
    return ChromaSettings(anonymized_telemetry=False)


def _collection_metadata(model_name: str) -> dict:
    return {
        "embedding_model": model_name,
        "index_schema_version": INDEX_SCHEMA_VERSION,
    }


def _build_store(
    persist_dir: str,
    embedding_func,
    model_name: str,
    include_metadata: bool = True,
) -> Chroma:
    params = {
        "persist_directory": persist_dir,
        "embedding_function": embedding_func,
        "collection_name": "admission_docs",
        "client_settings": _chroma_settings(),
    }
    if include_metadata:
        params["collection_metadata"] = _collection_metadata(model_name)
    return Chroma(**params)


def _recreate_collection(store: Chroma, persist_dir: str, embedding_func, model_name: str) -> Chroma:
    try:
        store.delete_collection()
    except Exception as exc:
        logger.warning(f"Failed to delete stale collection cleanly: {exc}. Trying client-level delete.")
        try:
            store._client.delete_collection("admission_docs")
        except Exception as client_exc:
            logger.error(f"Client-level delete failed: {client_exc}")
            raise
    return _build_store(persist_dir, embedding_func, model_name, include_metadata=True)


def get_store() -> Chroma:
    global _store_cache

    with _store_lock:
        if _store_cache is not None:
            try:
                _store_cache._collection.count()
                return _store_cache
            except Exception as exc:
                logger.warning(f"Cached store is unresponsive: {exc}. Reinitializing.")
                _store_cache = None

        # Initialization runs inside the lock to prevent concurrent init races.
        try:
            persist_dir = settings.chroma_persist_dir
            embedding_func = _embeddings()
            model_name = _get_embedding_model_name()

            os.makedirs(persist_dir, exist_ok=True)
            logger.info(f"Ensured chroma_db directory exists at {persist_dir}")

            db_file = os.path.join(persist_dir, "chroma.sqlite3")
            if os.path.exists(db_file):
                try:
                    logger.info("Existing chroma.sqlite3 found, attempting to load store")
                    temp_store = _build_store(persist_dir, embedding_func, model_name, include_metadata=False)
                    temp_store._collection.count()

                    collection = temp_store._collection
                    metadata = collection.metadata or {}
                    stored_model = metadata.get("embedding_model")
                    stored_schema = metadata.get("index_schema_version")
                    if stored_model != model_name or stored_schema != INDEX_SCHEMA_VERSION:
                        logger.warning(
                            "Vector store metadata changed "
                            f"(embedding_model: {stored_model} -> {model_name}, "
                            f"schema: {stored_schema} -> {INDEX_SCHEMA_VERSION}). "
                            "Re-indexing required. Recreating collection."
                        )
                        store = _recreate_collection(temp_store, persist_dir, embedding_func, model_name)
                        logger.info("Stale collection removed and recreated with new metadata.")
                        _store_cache = store
                        return store

                    logger.info("Successfully loaded existing Chroma store")
                    _store_cache = temp_store
                    return temp_store
                except Exception as exc:
                    logger.warning(
                        f"Existing store is corrupted/inaccessible ({type(exc).__name__}: {exc}). Clearing database."
                    )
                    try:
                        shutil.rmtree(persist_dir)
                        os.makedirs(persist_dir, exist_ok=True)
                        logger.info("Corrupted database cleared")
                    except OSError as cleanup_exc:
                        logger.error(
                            f"Failed to remove corrupted database: {cleanup_exc}. "
                            "May have permission issues."
                        )
                        raise

            logger.info(f"Creating new Chroma store at {persist_dir}")
            try:
                store = _build_store(persist_dir, embedding_func, model_name, include_metadata=True)
                logger.info("Chroma store created successfully")
                _store_cache = store
                return store
            except Exception as exc:
                logger.error(f"Failed to create Chroma store: {type(exc).__name__}: {exc}")
                logger.error(
                    "Persist dir permissions: "
                    f"{oct(os.stat(persist_dir).st_mode) if os.path.exists(persist_dir) else 'N/A'}"
                )
                raise
        except Exception as exc:
            logger.error(f"Critical error in get_store: {type(exc).__name__}: {exc}")
            raise


def clear_cache() -> None:
    global _store_cache
    with _store_lock:
        _store_cache = None
    logger.info("Vector store cache cleared")


def add_documents(docs: list[Document]) -> int:
    try:
        store = get_store()
        store.add_documents(docs)
        return len(docs)
    except Exception as e:
        logger.error(f"Error adding documents: {e}")
        raise
