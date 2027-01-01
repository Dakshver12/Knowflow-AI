"""Eval-time RAG pipeline — no FastAPI, pure Python function calls.

Designed for the evaluation harness to call directly without spinning up a
server. Accepts explicit config overrides so the ablation runner can swap
chunk size, retrieval mode, and reranker without touching the global settings
singleton.

Returns an EvalResult per question containing the retrieved chunk IDs, the
generated answer, latency, and token usage — everything the eval runner needs
to compute retrieval metrics and groundedness.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Result type
# ------------------------------------------------------------------ #

@dataclass
class EvalResult:
    """Everything produced by one RAG call during evaluation."""
    question_id: str
    question: str
    answer: str
    retrieved_chunk_ids: list[int]          # DB chunk IDs, ranked
    retrieved_chunk_texts: list[str]        # parallel texts for groundedness
    retrieved_chunk_scores: list[float]
    is_refusal: bool
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    error: str = ""                          # non-empty when pipeline raised


# ------------------------------------------------------------------ #
# Config override bag (for ablation)
# ------------------------------------------------------------------ #

@dataclass
class PipelineConfig:
    """Subset of settings that the ablation runner may override per run."""
    chunk_size: int = 512
    chunk_overlap: int = 64
    hybrid_retrieval: bool = True
    reranker_enabled: bool = False
    retrieval_top_k: int = 5
    retrieval_min_score: float = 0.0        # keep 0.0 for eval so nothing is filtered
    faiss_index_type: str = "flat"          # flat is deterministic for eval
    embedding_model: str = "BAAI/bge-small-en-v1.5"


# ------------------------------------------------------------------ #
# Document ingestion helper (used by eval runner to load sample docs)
# ------------------------------------------------------------------ #

def ingest_document(
    file_path: Path,
    db_session,
    cfg: PipelineConfig,
    faiss_store,
    bm25_store,
) -> int:
    """Extract, chunk, embed and store one document. Returns doc DB id."""
    from app.db.models import Chunk, Document
    from app.ingestion.chunker import chunk_pages
    from app.ingestion.extractor import extract
    from app.retrieval.embedder import embed_texts

    pages = extract(file_path)

    doc = Document(
        filename=file_path.name,
        original_name=file_path.name,
        file_type=file_path.suffix.lstrip("."),
        total_pages=len(pages),
        total_chunks=0,
    )
    db_session.add(doc)
    db_session.flush()

    chunk_data_list = chunk_pages(
        pages=pages,
        doc_id=doc.id,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    texts = [c.text for c in chunk_data_list]
    embeddings = embed_texts(texts)

    chunk_rows: list[Chunk] = []
    for cd in chunk_data_list:
        row = Chunk(doc_id=doc.id, page=cd.page, chunk_index=cd.chunk_index, text=cd.text)
        db_session.add(row)
        chunk_rows.append(row)
    db_session.flush()

    chunk_db_ids = [c.id for c in chunk_rows]
    faiss_ids = faiss_store.add(embeddings, chunk_db_ids)
    for row, fid in zip(chunk_rows, faiss_ids):
        row.faiss_id = fid

    bm25_store.add(texts, chunk_db_ids)

    doc.total_chunks = len(chunk_rows)
    db_session.commit()

    logger.info(
        "Ingested '%s': %d pages, %d chunks",
        file_path.name, len(pages), len(chunk_rows),
    )
    return doc.id


# ------------------------------------------------------------------ #
# Single-question RAG call
# ------------------------------------------------------------------ #

def run_question(
    question_id: str,
    question: str,
    db_session,
    cfg: PipelineConfig,
    llm,
    faiss_store,
    bm25_store,
) -> EvalResult:
    """Run the full RAG pipeline for one eval question.

    Uses cfg overrides instead of the global settings singleton so multiple
    configurations can be evaluated in the same process without side effects.
    """
    from app.generation.citation_parser import is_refusal
    from app.generation.prompt import SYSTEM_PROMPT, build_user_message
    from app.retrieval.hybrid import hybrid_retrieve
    from app.retrieval.reranker import rerank
    from app.retrieval.retriever import RetrievalError, retrieve

    t0 = time.monotonic()

    try:
        # --- Retrieval ---
        if cfg.hybrid_retrieval:
            chunks = hybrid_retrieve(
                query=question,
                db=db_session,
                top_k=cfg.retrieval_top_k,
                min_score=cfg.retrieval_min_score,
            )
        else:
            chunks = retrieve(
                query=question,
                db=db_session,
                top_k=cfg.retrieval_top_k,
                min_score=cfg.retrieval_min_score,
            )

        # --- Optional reranking ---
        if cfg.reranker_enabled:
            chunks = rerank(question, chunks, top_k=cfg.retrieval_top_k)
        else:
            chunks = chunks[: cfg.retrieval_top_k]

        # --- Context expansion (same as production) ---
        from app.retrieval.context_expansion import expand_context

        chunks = expand_context(chunks, db_session)

        # --- Generation ---
        user_msg = build_user_message(question, chunks)
        llm_resp = llm.complete(system=SYSTEM_PROMPT, user=user_msg)

        latency_ms = int((time.monotonic() - t0) * 1000)

        return EvalResult(
            question_id=question_id,
            question=question,
            answer=llm_resp.text,
            retrieved_chunk_ids=[c.chunk_id for c in chunks],
            retrieved_chunk_texts=[c.context_text or c.text for c in chunks],  # what the LLM saw
            retrieved_chunk_scores=[c.score for c in chunks],
            is_refusal=is_refusal(llm_resp.text),
            input_tokens=llm_resp.input_tokens,
            output_tokens=llm_resp.output_tokens,
            latency_ms=latency_ms,
        )

    except RetrievalError as e:
        latency_ms = int((time.monotonic() - t0) * 1000)
        logger.warning("Retrieval error on %s: %s", question_id, e)
        # Treat as a refusal when index is empty
        return EvalResult(
            question_id=question_id,
            question=question,
            answer="I can't find this in your documents.",
            retrieved_chunk_ids=[],
            retrieved_chunk_texts=[],
            retrieved_chunk_scores=[],
            is_refusal=True,
            latency_ms=latency_ms,
            error=str(e),
        )
    except Exception as e:
        latency_ms = int((time.monotonic() - t0) * 1000)
        logger.error("Pipeline error on %s: %s", question_id, e, exc_info=True)
        return EvalResult(
            question_id=question_id,
            question=question,
            answer="",
            retrieved_chunk_ids=[],
            retrieved_chunk_texts=[],
            retrieved_chunk_scores=[],
            is_refusal=False,
            latency_ms=latency_ms,
            error=str(e),
        )
