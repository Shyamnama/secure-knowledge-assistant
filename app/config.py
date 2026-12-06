"""Application settings, read from environment variables (and a .env file if present)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Documents and keys
    docs_dir: Path = ROOT / "data" / "docs"
    api_keys_file: Path = ROOT / "config" / "api_keys.json"
    # Server-side secret mixed into key hashes. Override in production.
    key_pepper: str = "demo-pepper-change-me"

    # Audit log
    audit_log_file: Path = ROOT / "logs" / "audit.jsonl"

    # Vector store. Empty qdrant_url means in-memory Qdrant (used by tests and the eval harness).
    qdrant_url: str = ""
    qdrant_collection: str = "knowledge"

    # Retrieval models (fastembed, ONNX, CPU)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-12-v2"
    use_reranker: bool = True
    fastembed_cache_path: str | None = None

    # Retrieval knobs
    chunk_strategy: str = "subsection"  # "subsection" (default) or "chapter" (Part G experiment)
    candidates_per_retriever: int = 20
    rerank_candidates: int = 12   # fused candidates passed to the cross-encoder
    rerank_batch_size: int = 4
    onnx_threads: int | None = 4
    rrf_k: int = 60
    top_k: int = 5
    # Relevance gates on the MiniLM cross-encoder's raw logits, calibrated on the eval set
    # (lowest answerable top-1 = 2.25; 13/17 refusal probes score below 0). See EVALUATION.md.
    min_top_score: float = 0.0    # best hit below this -> nothing relevant, skip the LLM grader
    min_hit_score: float = -5.0   # individual hits below this are not shown to the LLM

    # LLM (agent)
    anthropic_model: str = "claude-opus-5-5"
    llm_effort_fast: str = "low"      # route / grade / rewrite
    llm_effort_answer: str = "medium"  # final cited answer
    llm_max_tokens: int = 4000


@lru_cache
def get_settings() -> Settings:
    return Settings()
