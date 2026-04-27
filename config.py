from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Admission Chatbot API"
    app_version: str = "1.1.0"

    llm_provider: str = Field(default="huggingface", validation_alias=AliasChoices("LLM_PROVIDER"))
    llm_model: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct",
        validation_alias=AliasChoices("LLM_MODEL", "OLLAMA_MODEL"),
    )
    llm_base_url: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_BASE_URL", "OLLAMA_BASE_URL"),
    )
    hf_api_token: str = Field(
        default="",
        validation_alias=AliasChoices("HF_API_TOKEN", "HUGGINGFACEHUB_API_TOKEN"),
    )
    hf_provider: str = Field(default="auto", validation_alias=AliasChoices("HF_PROVIDER"))
    llm_temperature: float = Field(default=0.1, validation_alias=AliasChoices("LLM_TEMPERATURE"))
    llm_max_new_tokens: int = Field(default=700, validation_alias=AliasChoices("LLM_MAX_NEW_TOKENS"))

    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias=AliasChoices("EMBEDDING_MODEL", "OLLAMA_EMBED_MODEL"),
    )
    use_multilingual_embeddings: bool = False
    multilingual_embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    chroma_persist_dir: str = "./chroma_db"
    documents_dir: str = "./documents"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 4
    max_retries: int = 3
    timeout: int = 30

    cors_allow_origins: str = "*"
    allowed_hosts: str = "*"

    protect_admin_endpoints: bool = False
    admin_api_key: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def parsed_cors_origins(self) -> list[str]:
        values = [value.strip() for value in self.cors_allow_origins.split(",") if value.strip()]
        return values or ["*"]

    @property
    def parsed_allowed_hosts(self) -> list[str]:
        values = [value.strip() for value in self.allowed_hosts.split(",") if value.strip()]
        return values or ["*"]


settings = Settings()
