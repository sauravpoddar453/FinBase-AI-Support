"""Application configuration and dataset category mappings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

PDF_CATEGORY_MAP: dict[str, str] = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}


def _resolve_backend_path(raw_path: str, default_subdir: str) -> Path:
    path = Path(raw_path) if raw_path else Path(default_subdir)
    if not path.is_absolute():
        path = (BACKEND_DIR / path).resolve()
    return path


def _default_vector_db_path() -> Path:
    raw_path = os.getenv("VECTOR_DB_PATH")
    if raw_path:
        return _resolve_backend_path(raw_path, "vector_store")
    if os.getenv("VERCEL"):
        return Path("/tmp/vector_store")
    return _resolve_backend_path("./vector_store", "vector_store")


def _default_embedding_model() -> str:
    raw_model = (os.getenv("EMBEDDING_MODEL") or "").strip()
    if not raw_model or raw_model.startswith("sentence-transformers/"):
        return "gemini-embedding-001"
    return raw_model


class Settings(BaseModel):
    """Typed configuration loaded from environment variables."""

    gemini_api_key: str = Field(
        default_factory=lambda: (os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY", "")).strip()
    )
    gemini_model: str = Field(
        default_factory=lambda: (
            os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
        ).strip()
    )
    embedding_model: str = Field(default_factory=_default_embedding_model)
    embedding_dimensions: int = Field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
    )
    vector_db_path: Path = Field(
        default_factory=_default_vector_db_path
    )
    chroma_collection_name: str = Field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION_NAME", "finbase_knowledge_base")
    )
    data_dir: Path = Field(
        default_factory=lambda: _resolve_backend_path(os.getenv("DATA_DIR", "./data"), "data")
    )
    frontend_url: str = Field(
        default_factory=lambda: os.getenv("FRONTEND_URL", "http://localhost:5173")
    )
    chunk_size: int = Field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "700")))
    chunk_overlap: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "100")))
    retrieval_top_k: int = Field(default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "4")))
    retrieval_similarity_threshold: float = Field(
        default_factory=lambda: float(os.getenv("RETRIEVAL_SIMILARITY_THRESHOLD", "0.60"))
    )
    max_history_turns: int = Field(
        default_factory=lambda: int(os.getenv("MAX_HISTORY_TURNS", "6"))
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
