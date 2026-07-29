from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)) or default)


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    embed_dim: int = _int("EMBED_DIM", 1536)

    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str | None = os.getenv("QDRANT_API_KEY") or None
    collection: str = os.getenv("COLLECTION_NAME", "pdf_rag")

    chunk_size: int = _int("CHUNK_SIZE", 1000)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 150)
    top_k: int = _int("TOP_K", 5)
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "dense").lower()
    search_type: str = os.getenv("SEARCH_TYPE", "similarity").lower()
    mmr_fetch_k: int = _int("MMR_FETCH_K", 20)

    pdf_dir: Path = ROOT / os.getenv("PDF_DIR", "data/pdfs")
    eval_dir: Path = ROOT / "data/eval"


settings = Settings()
