"""Parse citation labels from LLM output and map them back to source chunks.

The LLM is instructed to cite using [1], [2], … notation. This module:
1. Finds all [n] references in the answer text.
2. Maps each n back to the corresponding RetrievedChunk (1-indexed).
3. Deduplicates citations and returns them in first-appearance order.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.retrieval.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

# Matches [1], [2], [10], etc. — single integer labels only
_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True, slots=True)
class Citation:
    """A resolved citation mapping a label to its source chunk."""

    label: int        # The [n] number as it appears in the answer
    chunk_id: int
    doc_id: int
    doc_name: str
    page: int
    snippet: str      # First 300 chars of the chunk text


def parse_citations(
    answer: str,
    chunks: list[RetrievedChunk],
) -> list[Citation]:
    """Extract [n] references from answer and resolve them to RetrievedChunk objects.

    Args:
        answer: Raw LLM answer text containing [1], [2], … labels.
        chunks: The ordered list of chunks that was passed to the prompt
                (position 0 → label [1], position 1 → label [2], …).

    Returns:
        Deduplicated list of Citation objects in first-appearance order.
        Labels that are out of range are logged and skipped.
    """
    labels_seen: list[int] = []
    seen_set: set[int] = set()

    for match in _CITATION_RE.finditer(answer):
        n = int(match.group(1))
        if n not in seen_set:
            seen_set.add(n)
            labels_seen.append(n)

    citations: list[Citation] = []
    for label in labels_seen:
        idx = label - 1  # convert 1-indexed label to 0-indexed list position
        if idx < 0 or idx >= len(chunks):
            logger.warning(
                "Citation [%d] out of range (only %d chunks provided) — skipping",
                label,
                len(chunks),
            )
            continue

        chunk = chunks[idx]
        citations.append(
            Citation(
                label=label,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_name=chunk.doc_name,
                page=chunk.page,
                snippet=chunk.text[:300],
            )
        )

    return citations


def is_refusal(answer: str) -> bool:
    """Return True if the LLM answered with the canonical refusal phrase."""
    return "i can't find this in your documents" in answer.lower()
