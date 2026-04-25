from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e2b"
    ollama_embed_model: str = "nomic-embed-text"
    chroma_persist_dir: str = "./chroma_db"
    documents_dir: str = "./documents"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 4
    use_multilingual_embeddings: bool = False
    multilingual_embed_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    max_retries: int = 3
    timeout: int = 30

    model_config = {"env_file": ".env"}


settings = Settings()
