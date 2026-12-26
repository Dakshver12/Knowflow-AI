"""Recursive character-based chunker with configurable size and overlap.

Design
------
We split on a priority list of separators (paragraph break → newline → space →
character) so chunks respect natural text boundaries whenever possible. When a
segment is still larger than chunk_size after splitting on the first separator,
we recurse with the next separator in the list.

Each output ChunkData carries the originating doc_id, page number, and a
sequential chunk_index so it can be stored and later used as a citation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.ingestion.extractor import PageContent

logger = logging.getLogger(__name__)

# Ordered list of separators tried from coarsest to finest
_SEPARATORS = ["\n\n", "\n", " ", ""]


@dataclass(slots=True)
class ChunkData:
    """A single text chunk with full provenance."""

    doc_id: int
    page: int
    chunk_index: int
    text: str


def chunk_pages(
    pages: list[PageContent],
    doc_id: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkData]:
    """Convert a list of PageContent objects into overlapping text chunks.

    Args:
        pages: Extracted pages from extractor.extract().
        doc_id: Database ID of the parent Document row.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters to repeat at the start of the next chunk.

    Returns:
        Ordered list of ChunkData objects with global chunk_index values.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})"
        )

    all_chunks: list[ChunkData] = []
    global_index = 0

    for page_content in pages:
        raw_chunks = _split_text(page_content.text, chunk_size, chunk_overlap)
        for text in raw_chunks:
            text = text.strip()
            if not text:
                continue
            all_chunks.append(
                ChunkData(
                    doc_id=doc_id,
                    page=page_content.page,
                    chunk_index=global_index,
                    text=text,
                )
            )
            global_index += 1

    logger.debug(
        "Chunked doc_id=%d into %d chunks (size=%d, overlap=%d)",
        doc_id,
        len(all_chunks),
        chunk_size,
        chunk_overlap,
    )
    return all_chunks


# ------------------------------------------------------------------ #
# Internal helpers
# ------------------------------------------------------------------ #

def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Recursively split text into chunks of at most chunk_size characters."""
    return _recursive_split(text, chunk_size, chunk_overlap, _SEPARATORS)


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str],
) -> list[str]:
    """Split text using the first separator that produces manageable pieces.

    If a piece is still too large, recurse with the next separator.
    """
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    separator = separators[0]
    remaining_separators = separators[1:]

    if separator == "":
        # Hard character-level split — last resort
        return _hard_split(text, chunk_size, chunk_overlap)

    splits = text.split(separator)

    # Merge small splits into chunks, respecting size limit
    return _merge_splits(splits, separator, chunk_size, chunk_overlap, remaining_separators)


def _merge_splits(
    splits: list[str],
    separator: str,
    chunk_size: int,
    chunk_overlap: int,
    remaining_separators: list[str],
) -> list[str]:
    """Greedily merge split pieces into chunks with overlap."""
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    sep_len = len(separator)

    for part in splits:
        part_len = len(part)
        # +sep_len for the separator that would be re-inserted between parts
        added_len = part_len + (sep_len if current_parts else 0)

        if current_len + added_len > chunk_size and current_parts:
            # Flush current buffer
            chunk_text = separator.join(current_parts)
            if chunk_text.strip():
                # Recursively split if still oversized (e.g., a giant paragraph)
                if len(chunk_text) > chunk_size and remaining_separators:
                    chunks.extend(
                        _recursive_split(chunk_text, chunk_size, chunk_overlap, remaining_separators)
                    )
                else:
                    chunks.append(chunk_text)

            # Build overlap: keep tail of current_parts that fits in chunk_overlap chars
            overlap_parts: list[str] = []
            overlap_len = 0
            for p in reversed(current_parts):
                p_len = len(p) + (sep_len if overlap_parts else 0)
                if overlap_len + p_len > chunk_overlap:
                    break
                overlap_parts.insert(0, p)
                overlap_len += p_len

            current_parts = overlap_parts
            current_len = overlap_len

        current_parts.append(part)
        current_len += added_len

    # Flush remaining
    if current_parts:
        chunk_text = separator.join(current_parts)
        if chunk_text.strip():
            if len(chunk_text) > chunk_size and remaining_separators:
                chunks.extend(
                    _recursive_split(chunk_text, chunk_size, chunk_overlap, remaining_separators)
                )
            else:
                chunks.append(chunk_text)

    return chunks


def _hard_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Brute-force character-level split when no separator works."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return [c for c in chunks if c.strip()]
