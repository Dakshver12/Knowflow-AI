"""Top-k semantic retrieval with minimum score threshold.

Retrieves the nearest-neighbour chunks from FAISS, filters by min_score,
and enriches each result with full chunk metadata from SQLite.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.settings import settings
from app.db.models import Chunk, Document
from app.retrieval.embedder import embed_query
from app.retrieval.vector_store import vector_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk returned by retrieval, fully enriched with metadata."""

    chunk_id: int
    doc_id: int
    doc_name: str
    page: int
    chunk_index: int
    text: str
    score: float
    # Anchor text plus neighbouring chunks (see retrieval/context_expansion.py).
    # None means "use text as-is". Citations always refer to the anchor chunk.
    context_text: str | None = None


class RetrievalError(Exception):
    """Raised when retrieval cannot proceed (e.g., empty index)."""


def retrieve(
    query: str,
    db: Session,
    top_k: int | None = None,
    min_score: float | None = None,
    doc_ids: list[int] | None = None,
) -> list[RetrievedChunk]:
    """Run semantic search and return enriched, filtered results.

    Args:
        query: User question string.
        db: SQLAlchemy session for chunk metadata lookup.
        top_k: Override settings.retrieval_top_k.
        min_score: Override settings.retrieval_min_score.
        doc_ids: Optional list of Document.id values to restrict search to.

    Returns:
        List of RetrievedChunk sorted by score descending.
        May be empty if nothing passes the threshold.

    Raises:
        RetrievalError: If the vector index is empty.
    """
    k = top_k if top_k is not None else settings.retrieval_top_k
    threshold = min_score if min_score is not None else settings.retrieval_min_score

    if vector_store.total_vectors() == 0:
        raise RetrievalError(
            "The vector index is empty. Please upload and index at least one document first."
        )

    allowed_chunk_ids: set[int] | None = None
    if doc_ids:
        allowed_chunk_ids = {
            row[0]
            for row in db.query(Chunk.id).filter(Chunk.doc_id.in_(doc_ids)).all()
        }
        if not allowed_chunk_ids:
            return []

    query_vec = embed_query(query)
    if allowed_chunk_ids is not None:
        raw_results = vector_store.search(
            query_vec, top_k=k, allowed_chunk_db_ids=allowed_chunk_ids
        )
    else:
        raw_results = vector_store.search(query_vec, top_k=k)

    if not raw_results:
        logger.debug("FAISS returned no results for query: %r", query)
        return []

    # Filter by score threshold
    passing = [(chunk_id, score) for chunk_id, score in raw_results if score >= threshold]

    if not passing:
        logger.debug(
            "All %d results fell below min_score=%.3f for query: %r",
            len(raw_results),
            threshold,
            query,
        )
        return []

    # Bulk-load chunk rows + their documents in one query
    chunk_ids = [cid for cid, _ in passing]
    score_map = {cid: score for cid, score in passing}

    chunks: list[Chunk] = (
        db.query(Chunk)
        .filter(Chunk.id.in_(chunk_ids))
        .join(Chunk.document)
        .all()
    )

    # Map chunk.id → Chunk object for ordering
    chunk_by_id = {c.id: c for c in chunks}

    results: list[RetrievedChunk] = []
    for cid in chunk_ids:
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            logger.warning("Chunk id=%d found in FAISS but not in SQLite — skipping", cid)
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
                score=score_map[cid],
            )
        )

    # Already sorted by FAISS score, but re-sort defensively after filtering
    results.sort(key=lambda r: r.score, reverse=True)

    logger.debug(
        "Retrieved %d chunks (threshold=%.3f) for query: %r",
        len(results),
        threshold,
        query,
    )
    return results
