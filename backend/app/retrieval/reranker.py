"""Optional cross-encoder reranker.

When settings.reranker_enabled is True, the top-fetch_k candidates from
retrieval are scored by a cross-encoder (query, chunk) pair and re-sorted.
The final top_k are returned.

The model is loaded lazily and cached for the process lifetime.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from app.core.settings import settings
from app.retrieval.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_cross_encoder():
    """Load the cross-encoder model once."""
    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import]
    except ImportError as e:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: pip install sentence-transformers"
        ) from e

    logger.info(
        "Loading cross-encoder reranker '%s' on device '%s'",
        settings.reranker_model,
        settings.reranker_device,
    )
    return CrossEncoder(settings.reranker_model, device=settings.reranker_device)


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """Re-score chunks with a cross-encoder and return the top_k.

    If the reranker is disabled in settings, returns the first top_k chunks
    unchanged (they are already sorted by RRF/dense score).

    Args:
        query: Original user query.
        chunks: Candidate chunks to rerank (already enriched RetrievedChunk objects).
        top_k: Number of chunks to return after reranking.

    Returns:
        Up to top_k RetrievedChunk objects, re-sorted by cross-encoder score descending.
        Each chunk's .score is replaced with the cross-encoder logit.
    """
    if not settings.reranker_enabled:
        return chunks[:top_k]

    if not chunks:
        return []

    model = _load_cross_encoder()

    pairs = [(query, chunk.text) for chunk in chunks]
    ce_scores: list[float] = model.predict(pairs, show_progress_bar=False).tolist()

    # Zip scores back and re-sort
    scored = sorted(
        zip(ce_scores, chunks),
        key=lambda x: x[0],
        reverse=True,
    )

    reranked: list[RetrievedChunk] = []
    for ce_score, chunk in scored[:top_k]:
        # Replace retrieval score with cross-encoder score for downstream use
        reranked.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_name=chunk.doc_name,
                page=chunk.page,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=float(ce_score),
            )
        )

    logger.debug(
        "Reranker: %d → %d chunks for query: %r (top score=%.4f)",
        len(chunks), len(reranked),
        query,
        reranked[0].score if reranked else 0.0,
    )
    return reranked
