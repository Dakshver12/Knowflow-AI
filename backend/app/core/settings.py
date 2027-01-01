"""Central configuration module. All tunables live here, sourced from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Paths
    # ------------------------------------------------------------------ #
    data_dir: Path = Field(default=Path("data"), description="Root dir for uploads and indexes")
    upload_dir: Path = Field(default=Path("data/uploads"))
    index_dir: Path = Field(default=Path("data/index"))
    db_url: str = Field(default="sqlite:///data/rag.db")

    # ------------------------------------------------------------------ #
    # Chunking
    # ------------------------------------------------------------------ #
    chunk_size: int = Field(default=800, gt=0, description="Target chunk size in characters")
    chunk_overlap: int = Field(default=120, ge=0, description="Overlap between consecutive chunks")

    # ------------------------------------------------------------------ #
    # Embeddings
    # ------------------------------------------------------------------ #
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="HuggingFace sentence-transformers model name",
    )
    embedding_device: str = Field(default="cpu", description="'cpu' or 'cuda'")
    embedding_batch_size: int = Field(default=64, gt=0)

    # ------------------------------------------------------------------ #
    # FAISS
    # ------------------------------------------------------------------ #
    faiss_index_type: Literal["flat", "hnsw"] = Field(
        default="hnsw",
        description="FAISS index type: 'flat' (exact) or 'hnsw' (approximate)",
    )
    hnsw_m: int = Field(default=32, description="HNSW M parameter (connections per node)")
    hnsw_ef_construction: int = Field(default=200, description="HNSW efConstruction")
    hnsw_ef_search: int = Field(default=128, description="HNSW efSearch at query time")

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    retrieval_top_k: int = Field(default=6, gt=0, description="Number of chunks to retrieve")
    context_neighbor_window: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Neighbouring chunks (each side) added to every retrieved chunk "
        "before generation, so answers are not built from isolated fragments. 0 disables.",
    )
    max_context_chars: int = Field(
        default=14000,
        gt=0,
        description="Character budget for all context passages sent to the LLM",
    )
    retrieval_min_score: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity score to include a chunk",
    )

    # ------------------------------------------------------------------ #
    # LLM / Generation
    # ------------------------------------------------------------------ #
    llm_provider: Literal["anthropic", "openai", "groq"] = Field(
        default="anthropic",
        description="LLM provider to use ('anthropic', 'openai', or OpenAI-compatible 'groq')",
    )
    # Anthropic
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    anthropic_model: str = Field(default="claude-3-5-haiku-20241022")
    # OpenAI / OpenAI-compatible (e.g. Groq)
    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(
        default="",
        description="Optional OpenAI-compatible API base URL (e.g. https://api.groq.com/openai/v1)",
    )
    openai_model: str = Field(default="gpt-4o-mini")

    llm_max_tokens: int = Field(
        default=2048,
        gt=0,
        description="Output token cap. Reasoning models spend part of it on thinking.",
    )
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=60, gt=0)

    # ------------------------------------------------------------------ #
    # Quiz generation
    # ------------------------------------------------------------------ #
    quiz_max_questions: int = Field(
        default=15, gt=0, le=50, description="Upper bound on questions per quiz request"
    )
    quiz_min_chunk_chars: int = Field(
        default=200,
        gt=0,
        description="Chunks shorter than this are skipped when sampling quiz passages",
    )
    quiz_min_evidence_chars: int = Field(
        default=20,
        gt=0,
        description="Minimum length of the verbatim evidence quote a question must carry",
    )

    # ------------------------------------------------------------------ #
    # Hybrid retrieval (BM25 + dense, fused with RRF)
    # ------------------------------------------------------------------ #
    hybrid_retrieval: bool = Field(
        default=True,
        description="Enable hybrid BM25 + dense retrieval fused with RRF",
    )
    bm25_index_file: str = Field(default="bm25_index.pkl", description="Filename inside index_dir")
    rrf_k: int = Field(
        default=60,
        gt=0,
        description="RRF constant k — higher values reduce the impact of high-rank differences",
    )
    # Number of candidates to fetch from each retriever before fusion/reranking;
    # should be >= retrieval_top_k
    retrieval_fetch_k: int = Field(
        default=20,
        gt=0,
        description="Candidates fetched per retriever before RRF/reranking",
    )

    # ------------------------------------------------------------------ #
    # Cross-encoder reranker
    # ------------------------------------------------------------------ #
    reranker_enabled: bool = Field(default=False, description="Enable cross-encoder reranking")
    reranker_model: str = Field(
        default="BAAI/bge-reranker-base",
        description="HuggingFace cross-encoder model name",
    )
    reranker_device: str = Field(default="cpu")

    # ------------------------------------------------------------------ #
    # Query result cache
    # ------------------------------------------------------------------ #
    cache_enabled: bool = Field(default=True, description="Cache query results in memory")
    cache_max_size: int = Field(default=256, gt=0, description="Max cached entries (LRU)")
    cache_ttl_seconds: int = Field(default=3600, gt=0, description="Cache entry TTL in seconds")

    # ------------------------------------------------------------------ #
    # Conversation sessions
    # ------------------------------------------------------------------ #
    session_max_history: int = Field(
        default=6,
        gt=0,
        description="Max recent messages kept in context for query rewriting",
    )

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    eval_dataset_path: Path = Field(
        default=Path("../eval/dataset.jsonl"),
        description="Path to the evaluation dataset (JSONL)",
    )
    eval_results_dir: Path = Field(
        default=Path("../eval/results"),
        description="Directory where per-run metric JSON files are written",
    )
    mlflow_tracking_uri: str = Field(
        default="",
        description="MLflow tracking URI — empty means use eval/mlruns/mlflow.db (SQLite)",
    )
    mlflow_experiment_name: str = Field(
        default="knowflow-rag-eval",
        description="MLflow experiment name",
    )
    # Groundedness judge — reuses the main LLM by default; set to a cheaper
    # model if you want to separate eval cost from inference cost.
    groundedness_judge_model: str = Field(
        default="",
        description="Override model for groundedness judge (empty = use anthropic_model)",
    )
    # Optional NLI cross-check for groundedness
    nli_model: str = Field(
        default="cross-encoder/nli-deberta-v3-small",
        description="HuggingFace NLI model for groundedness cross-check",
    )
    nli_enabled: bool = Field(
        default=False,
        description="Enable NLI cross-check on top of LLM-as-judge groundedness",
    )
    # Retrieval eval
    eval_top_k_values: str = Field(
        default="1,3,5",
        description="Comma-separated k values for Recall@k / Precision@k / nDCG@k",
    )

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    max_upload_size_mb: int = Field(default=50, gt=0)
    cors_origins: list[str] | str = Field(
        default=["http://localhost:5173"],
        description="Allowed CORS origins (comma-separated string or JSON list)",
    )

    @field_validator("cors_origins", mode="after")
    @classmethod
    def parse_cors_origins(cls, v: list[str] | str) -> list[str]:
        if isinstance(v, list):
            return [str(origin).strip() for origin in v if str(origin).strip()]
        s = v.strip()
        if not s:
            return []
        if s.startswith("["):
            import json
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(origin).strip() for origin in parsed if str(origin).strip()]
        return [origin.strip() for origin in s.split(",") if origin.strip()]

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_less_than_size(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 512)
        if v >= chunk_size:
            raise ValueError(f"chunk_overlap ({v}) must be less than chunk_size ({chunk_size})")
        return v

    def ensure_dirs(self) -> None:
        """Create required data directories if they don't exist."""
        for d in (self.data_dir, self.upload_dir, self.index_dir):
            d.mkdir(parents=True, exist_ok=True)


# Single shared instance imported everywhere
settings = Settings()
