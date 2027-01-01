"""Small-to-big context expansion.

Chunks are kept small so retrieval is precise, but a small chunk is often only a
fragment of the answer: the definition is in one chunk, the list that follows it in the
next, the continuation on the next page. Giving the LLM only the matched fragments is a
common reason for answers that "miss part of the information".

``expand_context`` keeps each retrieved chunk as the *anchor* (citations, scores and
page numbers still point at it) but attaches ``context_text``: the anchor plus its
neighbouring chunks from the same document. Windows that touch or overlap are merged so
the same text is never sent twice, and a character budget bounds the prompt size.
"""

from __future__ import annotations

import logging
from dataclasses import replace

from sqlalchemy.orm import Session

from app.core.settings import settings
from app.db.models import Chunk
from app.retrieval.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

_MIN_OVERLAP_TO_TRIM = 20
# Scan limit for shared text between chunks; larger than any configured chunk_overlap so
# documents ingested with an older overlap setting are still joined cleanly.
_MAX_OVERLAP_SCAN = 500


def join_with_overlap(a: str, b: str, max_overlap: int) -> str:
    """Concatenate two consecutive chunks, removing the text they share.

    The chunker repeats up to ``chunk_overlap`` characters at the start of the next
    chunk. If ``a`` ends with a prefix of ``b`` we drop that prefix from ``b``;
    otherwise (for example across a page boundary) we just join with a newline.
    """
    limit = min(len(a), len(b), max_overlap)
    for k in range(limit, _MIN_OVERLAP_TO_TRIM - 1, -1):
        if a.endswith(b[:k]):
            return a + b[k:]
    return a + "\n" + b


def expand_context(
    chunks: list[RetrievedChunk],
    db: Session,
    window: int | None = None,
    max_chars: int | None = None,
) -> list[RetrievedChunk]:
    """Return ``chunks`` with ``context_text`` filled in from neighbouring chunks.

    Order and anchors are unchanged, so ``[n]`` labels, scores, pages and citations stay
    valid. Anchors from the same document whose windows touch or overlap are clustered
    into ONE passage, attached to the best-ranked anchor of the cluster. The other
    anchors in the cluster get a short pointer to that passage, so no text is sent twice
    and every label still appears in the prompt.
    """
    window = settings.context_neighbor_window if window is None else window
    max_chars = settings.max_context_chars if max_chars is None else max_chars
    if window <= 0 or not chunks:
        return chunks

    # Load every chunk we might need (one query per document).
    by_doc: dict[int, list[int]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c.chunk_index)
    texts: dict[tuple[int, int], str] = {}
    for doc_id, idxs in by_doc.items():
        lo, hi = min(idxs) - window, max(idxs) + window
        rows = (
            db.query(Chunk.chunk_index, Chunk.text)
            .filter(Chunk.doc_id == doc_id, Chunk.chunk_index >= lo, Chunk.chunk_index <= hi)
            .all()
        )
        for chunk_index, text in rows:
            texts[(doc_id, chunk_index)] = text
    # An anchor must always be present, even if its row is not visible in this session.
    for c in chunks:
        texts.setdefault((c.doc_id, c.chunk_index), c.text)

    # Cluster anchors (by position in ``chunks``) whose windows touch or overlap.
    positions_by_doc: dict[int, list[int]] = {}
    for pos, c in enumerate(chunks):
        positions_by_doc.setdefault(c.doc_id, []).append(pos)
    clusters: list[list[int]] = []
    for positions in positions_by_doc.values():
        positions.sort(key=lambda p: chunks[p].chunk_index)
        current = [positions[0]]
        current_hi = chunks[positions[0]].chunk_index + window
        for p in positions[1:]:
            idx = chunks[p].chunk_index
            if idx - window <= current_hi + 1:
                current.append(p)
                current_hi = max(current_hi, idx + window)
            else:
                clusters.append(current)
                current = [p]
                current_hi = idx + window
        clusters.append(current)

    context: dict[int, str | None] = {}
    budget = max_chars
    for cluster in sorted(clusters, key=min):  # best-ranked cluster first
        owner = min(cluster)  # best-ranked anchor owns the merged passage
        doc_id = chunks[owner].doc_id
        idxs = [chunks[p].chunk_index for p in cluster]
        ordered = [
            i for i in range(min(idxs) - window, max(idxs) + window + 1) if (doc_id, i) in texts
        ]
        passage = texts[(doc_id, ordered[0])]
        for i in ordered[1:]:
            passage = join_with_overlap(passage, texts[(doc_id, i)], _MAX_OVERLAP_SCAN)

        if len(passage) <= budget:
            context[owner] = passage if passage != chunks[owner].text else None
            for p in cluster:
                if p != owner:
                    context[p] = f"(This passage is already included in passage [{owner + 1}].)"
            budget -= len(passage)
        else:
            # Over budget: fall back to the bare anchors rather than drop them.
            for p in cluster:
                context[p] = None
            budget -= sum(len(chunks[p].text) for p in cluster)

    out = [replace(c, context_text=context.get(pos)) for pos, c in enumerate(chunks)]
    widened = sum(1 for c in out if c.context_text)
    logger.debug("Context expansion: %d/%d passages widened (window=%d)", widened, len(out), window)
    return out
