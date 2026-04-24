from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.schema import Document
from config import settings


def _embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        base_url=settings.ollama_base_url,
        model=settings.ollama_embed_model,
    )


def get_store() -> Chroma:
    return Chroma(
        persist_directory=settings.chroma_persist_dir,
        embedding_function=_embeddings(),
        collection_name="admission_docs",
    )


def add_documents(docs: list[Document]) -> int:
    store = get_store()
    store.add_documents(docs)
    return len(docs)


def get_retriever():
    return get_store().as_retriever(search_kwargs={"k": settings.top_k})
