from functools import lru_cache
from pathlib import Path
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Privacy / Air-Gap Mode
    # When True (default), outbound LLM backends (Gemini) and web_scraper are hard-disabled.
    airgap_mode: bool = True
    # Opt-in hybrid mode for non-sensitive queries (ignored/rejected with 403 when airgap_mode=True).
    enable_web_search: bool = False

    # LLM
    model_path: str = "./models/gemma-2-2b-it-Q4_K_M.gguf"
    llm_backend: str = "local"
    llm_api_url: str = "http://localhost:8080/v1"
    model_ctx: int = 4096
    model_threads: int = 8
    max_answer_tokens: int = 512

    # Gemini fallback (blocked when airgap_mode=True)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"

    # HuggingFace
    hf_token: str = ""

    # ChromaDB
    chroma_path: str = "./chroma_db"
    chroma_host: str = "localhost"
    chroma_port: int = 8002

    # Embedding & Reranking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    enable_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retrieval_candidates: int = 20

    # FastAPI
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # RAG
    top_k_retrieval: int = 6
    confidence_threshold: float = 0.45

    @model_validator(mode="after")
    def _enforce_airgap(self) -> "Settings":
        if self.airgap_mode and self.llm_backend.lower() != "local":
            raise ValueError(
                f"AIRGAP_MODE=true forbids outbound llm_backend='{self.llm_backend}'. "
                "Use llm_backend='local' or set AIRGAP_MODE=false."
            )
        return self

    @property
    def effective_web_search_enabled(self) -> bool:
        return (not self.airgap_mode) and self.enable_web_search

    @property
    def uploads_dir(self) -> Path:
        p = Path("./uploads")
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_dir(self) -> Path:
        p = Path("./models")
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
