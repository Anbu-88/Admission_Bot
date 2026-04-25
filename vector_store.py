import logging
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from config import settings
import os
import shutil
from chromadb.config import Settings as ChromaSettings

logger = logging.getLogger(__name__)
INDEX_SCHEMA_VERSION = "table-rows-v2"

# Global store cache to avoid re-initialization
_store_cache = None
_store_lock = __import__("threading").Lock()

def _get_embedding_model_name():
    if settings.use_multilingual_embeddings:
        return settings.multilingual_embed_model
    else:
        return settings.ollama_embed_model

def _embeddings():
    if settings.use_multilingual_embeddings:
        logger.info("Using multilingual embeddings")
        return HuggingFaceEmbeddings(model_name=settings.multilingual_embed_model)
    else:
        return OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
        )


def _chroma_settings() -> ChromaSettings:
    return ChromaSettings(anonymized_telemetry=False)


def _collection_metadata(model_name: str) -> dict:
    return {
        "embedding_model": model_name,
        "index_schema_version": INDEX_SCHEMA_VERSION,
    }


def get_store() -> Chroma:
    global _store_cache
    
    with _store_lock:
        # Return cached store if available
        if _store_cache is not None:
            try:
                # Quick validation that store is still responsive
                _store_cache._collection.count()
                return _store_cache
            except Exception as e:
                logger.warning(f"Cached store is unresponsive: {e}. Reinitializing.")
                _store_cache = None
    
    try:
        persist_dir = settings.chroma_persist_dir
        embedding_func = _embeddings()
        model_name = _get_embedding_model_name()

        # Ensure persist directory exists with proper permissions
        os.makedirs(persist_dir, exist_ok=True)
        logger.info(f"Ensured chroma_db directory exists at {persist_dir}")

        # Check if we have existing valid data
        db_file = os.path.join(persist_dir, "chroma.sqlite3")
        if os.path.exists(db_file):
            # Check if database file is valid and not corrupted
            try:
                logger.info(f"Existing chroma.sqlite3 found, attempting to load store")
                temp_store = Chroma(
                    persist_directory=persist_dir,
                    embedding_function=embedding_func,
                    collection_name="admission_docs",
                    client_settings=_chroma_settings(),
                )
                # Validate that collection can be accessed
                temp_store._collection.count()
                
                # Check metadata for model
                collection = temp_store._collection
                metadata = collection.metadata or {}
                stored_model = metadata.get("embedding_model")
                stored_schema = metadata.get("index_schema_version")
                if stored_model != model_name or stored_schema != INDEX_SCHEMA_VERSION:
                    logger.warning(
                        "Vector store metadata changed "
                        f"(embedding_model: {stored_model} -> {model_name}, "
                        f"schema: {stored_schema} -> {INDEX_SCHEMA_VERSION}). "
                        "Re-indexing required."
                    )
                    try:
                        shutil.rmtree(persist_dir)
                        os.makedirs(persist_dir, exist_ok=True)
                        logger.info("Old vector store cleared due to model change.")
                    except OSError as e:
                        logger.error(f"Failed to remove old vector store: {e}. Proceeding with existing store.")
                        with _store_lock:
                            _store_cache = temp_store
                        return temp_store
                else:
                    logger.info("Successfully loaded existing Chroma store")
                    with _store_lock:
                        _store_cache = temp_store
                    return temp_store
            except Exception as e:
                logger.warning(f"Existing store is corrupted/inaccessible ({type(e).__name__}: {e}). Clearing database.")
                try:
                    shutil.rmtree(persist_dir)
                    os.makedirs(persist_dir, exist_ok=True)
                    logger.info("Corrupted database cleared")
                except OSError as e2:
                    logger.error(f"Failed to remove corrupted database: {e2}. May have permission issues.")
                    raise

        # Create new store from scratch
        logger.info(f"Creating new Chroma store at {persist_dir}")
        try:
            store = Chroma(
                persist_directory=persist_dir,
                embedding_function=embedding_func,
                collection_name="admission_docs",
                collection_metadata=_collection_metadata(model_name),
                client_settings=_chroma_settings(),
            )
            logger.info("Chroma store created successfully")
            with _store_lock:
                _store_cache = store
            return store
        except Exception as e:
            logger.error(f"Failed to create Chroma store: {type(e).__name__}: {e}")
            logger.error(f"Persist dir permissions: {oct(os.stat(persist_dir).st_mode) if os.path.exists(persist_dir) else 'N/A'}")
            raise
    except Exception as e:
        logger.error(f"Critical error in get_store: {type(e).__name__}: {e}")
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


def get_retriever():
    try:
        return get_store().as_retriever(search_kwargs={"k": settings.top_k})
    except Exception as e:
        logger.error(f"Error getting retriever: {e}")
        raise
