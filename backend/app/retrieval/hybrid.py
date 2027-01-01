"""Hybrid retrieval: dense (FAISS) + sparse (BM25) fused with Reciprocal Rank Fusion.

RRF formula:  score(d) = Σ  1 / (k + rank_i(d))
              over each ranked list i that contains document d.

Using RRF (rather than normalising and averaging raw scores) makes fusion
robust across incompatible score scales — BM25 scores are unbounded while
cosine similarities are bounded in [0, 1].

After fusion the top candidates are returned as RetrievedChunk objects,
ready for optional reranking.
"""

from __future__ import annotations

import logging
from collections import defaultdict

from sqlalchemy.orm import Session

from app.core.settings import settings
from app.db.models import Chunk, Document
from app.retrieval.bm25_index import bm25_index
from app.retrieval.embedder import embed_query
from app.retrieval.retriever import RetrievalError, RetrievedChunk
from app.retrieval.vector_store import vector_store

logger = logging.getLogger(__name__)


def hybrid_retrieve(
    query: str,
    db: Session,
    top_k: int | None = None,
    fetch_k: int | None = None,
    min_score: float | None = None,
    rrf_k: int | None = None,
    doc_ids: list[int] | None = None,
) -> list[RetrievedChunk]:
    """Retrieve chunks using dense + BM25 search fused with RRF.

    Args:
        query: User question.
        db: SQLAlchemy session for chunk metadata.
        top_k: Final number of results to return (default: settings.retrieval_top_k).
        fetch_k: Candidates fetched from each retriever (default: settings.retrieval_fetch_k).
        min_score: Dense minimum score threshold (default: settings.retrieval_min_score).
        rrf_k: RRF constant (default: settings.rrf_k).
        doc_ids: Optional list of Document.id values to restrict search to.

    Returns:
        RetrievedChunk list sorted by RRF score descending, length ≤ top_k.

    Raises:
        RetrievalError: If both indexes are empty.
    """
    k = top_k if top_k is not None else settings.retrieval_top_k
    fk = fetch_k if fetch_k is not None else settings.retrieval_fetch_k
    threshold = min_score if min_score is not None else settings.retrieval_min_score
    rk = rrf_k if rrf_k is not None else settings.rrf_k

    dense_empty = vector_store.total_vectors() == 0
    sparse_empty = bm25_index.total_docs() == 0

    if dense_empty and sparse_empty:
        raise RetrievalError(
            "Both vector and BM25 indexes are empty. Upload at least one document first."
        )

    allowed_chunk_ids: set[int] | None = None
    if doc_ids:
        allowed_chunk_ids = {
            row[0]
            for row in db.query(Chunk.id).filter(Chunk.doc_id.in_(doc_ids)).all()
        }
        if not allowed_chunk_ids:
            return []

    # ---- Dense retrieval ------------------------------------------------- #
    dense_results: list[tuple[int, float]] = []
    if not dense_empty:
        qvec = embed_query(query)
        if allowed_chunk_ids is not None:
            raw = vector_store.search(
                qvec, top_k=fk, allowed_chunk_db_ids=allowed_chunk_ids
            )
        else:
            raw = vector_store.search(qvec, top_k=fk)
        dense_results = [(cid, score) for cid, score in raw if score >= threshold]

    # ---- BM25 retrieval -------------------------------------------------- #
    bm25_results: list[tuple[int, float]] = []
    if not sparse_empty:
        if allowed_chunk_ids is not None:
            bm25_results = bm25_index.search(
                query, top_k=fk, allowed_chunk_db_ids=allowed_chunk_ids
            )
        else:
            bm25_results = bm25_index.search(query, top_k=fk)

    # ---- Reciprocal Rank Fusion ------------------------------------------ #
    rrf_scores: dict[int, float] = defaultdict(float)

    for rank, (chunk_id, _) in enumerate(dense_results):
        rrf_scores[chunk_id] += 1.0 / (rk + rank + 1)

    for rank, (chunk_id, _) in enumerate(bm25_results):
        rrf_scores[chunk_id] += 1.0 / (rk + rank + 1)

    if not rrf_scores:
        logger.debug("RRF produced no candidates for query: %r", query)
        return []

    # Sort by RRF score descending, take top fetch_k before DB lookup
    ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:fk]

    # ---- Enrich from SQLite ---------------------------------------------- #
    chunks: list[Chunk] = (
        db.query(Chunk)
        .filter(Chunk.id.in_(ranked_ids))
        .join(Chunk.document)
        .all()
    )
    chunk_by_id = {c.id: c for c in chunks}

    results: list[RetrievedChunk] = []
    for cid in ranked_ids:
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            logger.warning("Chunk id=%d in RRF results but not in SQLite — skipping", cid)
            continue
        doc: Document = chunk.document
        results.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                doc_id=doc.id,
                doc_name=doc.original_name,
                page=chunk.page,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=rrf_scores[cid],
            )
        )

    logger.debug(
        "Hybrid retrieve: dense=%d bm25=%d fused=%d → top_k=%d",
        len(dense_results), len(bm25_results), len(results), k,
    )
    return results[:k]
