"""Central, env-driven configuration for the Enterprise Financial RAG system.

All tunable knobs referenced across ingestion, routing, retrieval, generation,
and evaluation live here so behavior can be changed without touching code.
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM backend ---
    anthropic_api_key: str = ""
    generation_model: str = "claude-sonnet-4-6"

    # --- Embedding / reranker models ---
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Storage paths ---
    index_dir: Path = Path("./data/index")
    raw_docs_dir: Path = Path("./data/raw")
    cache_dir: Path = Path("./data/cache")

    # --- Chunking ---
    max_chunk_tokens: int = 500          # soft cap; tables are kept atomic regardless
    chunk_overlap_tokens: int = 50

    # --- Retrieval tuning ---
    bm25_top_k: int = 25
    dense_top_k: int = 25
    rerank_top_k: int = 8
    hybrid_alpha: float = 0.5             # 0 = sparse only, 1 = dense only

    # --- Guardrails ---
    min_confidence_to_answer: float = 0.55

    def ensure_dirs(self) -> None:
        for d in (self.index_dir, self.raw_docs_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
