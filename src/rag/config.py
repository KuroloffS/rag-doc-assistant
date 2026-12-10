"""All settings come from environment variables (or a .env file). See .env.example."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # optional convenience: read .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass
class Settings:
    docs_dir: Path
    index_dir: Path
    embeddings_backend: str  # "fastembed" (real model) or "hashing" (offline, for tests)
    embedding_model: str
    reranker_backend: str  # "fastembed" (cross-encoder), "lexical" (offline) or "none"
    reranker_model: str
    qdrant_url: str
    qdrant_api_key: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    price_input_per_m: float  # USD per 1M input tokens, for cost estimates
    price_output_per_m: float

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            docs_dir=Path(_env("DOCS_DIR", str(ROOT / "data" / "docs"))),
            index_dir=Path(_env("INDEX_DIR", str(ROOT / "index"))),
            embeddings_backend=_env("EMBEDDINGS_BACKEND", "fastembed"),
            embedding_model=_env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            reranker_backend=_env("RERANKER_BACKEND", "fastembed"),
            reranker_model=_env("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"),
            qdrant_url=_env("QDRANT_URL"),
            qdrant_api_key=_env("QDRANT_API_KEY"),
            collection=_env("QDRANT_COLLECTION", "docs"),
            chunk_size=int(_env("CHUNK_SIZE", "800")),
            chunk_overlap=int(_env("CHUNK_OVERLAP", "120")),
            llm_base_url=_env("LLM_BASE_URL"),
            llm_api_key=_env("LLM_API_KEY"),
            llm_model=_env("LLM_MODEL"),
            price_input_per_m=float(_env("LLM_PRICE_INPUT_PER_M", "0")),
            price_output_per_m=float(_env("LLM_PRICE_OUTPUT_PER_M", "0")),
        )

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_model and (self.llm_api_key or self.llm_base_url))
