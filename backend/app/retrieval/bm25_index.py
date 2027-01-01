"""BM25 sparse index built on top of rank_bm25.

The index is rebuilt from scratch whenever a document is added or removed
(BM25Plus is used — it handles zero-frequency terms more gracefully than
the original BM25Okapi). The serialised index is persisted to disk with
pickle so the server doesn't re-build on every restart.

The index maps BM25's internal row positions back to Chunk.id values via a
companion id_map list (same pattern as the FAISS vector store).
"""

from __future__ import annotations

import logging
import pickle
import re
import threading
from pathlib import Path

from app.core.settings import settings

logger = logging.getLogger(__name__)

# Simple tokeniser: lowercase, split on non-alphanumeric
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Thread-safe BM25Plus index with disk persistence.

    Internal state:
        _corpus:  list[list[str]]  — tokenised documents, one per chunk
        _id_map:  list[int]        — position i → chunk_db_id
        _bm25:    BM25Plus | None  — the live index (rebuilt on mutation)
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._corpus: list[list[str]] = []
        self._id_map: list[int] = []
        self._bm25 = None
        self._dirty = False  # True when corpus changed but bm25 not rebuilt yet

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def add(self, texts: list[str], chunk_db_ids: list[int]) -> None:
        """Append new documents to the index and persist."""
        if len(texts) != len(chunk_db_ids):
            raise ValueError("texts and chunk_db_ids must have the same length")

        with self._lock:
            for text, cid in zip(texts, chunk_db_ids):
                self._corpus.append(_tokenize(text))
                self._id_map.append(cid)
            self._bm25 = None  # invalidate; rebuilt lazily on next search
            self._save()

    def remove(self, chunk_db_ids: set[int]) -> None:
        """Remove chunks from the index by their SQLite IDs and persist."""
        with self._lock:
            keep = [
                (tokens, cid)
                for tokens, cid in zip(self._corpus, self._id_map)
                if cid not in chunk_db_ids
            ]
            if not keep:
                self._corpus = []
                self._id_map = []
            else:
                self._corpus, self._id_map = map(list, zip(*keep))
            self._bm25 = None
            self._save()

    def search(
        self,
        query: str,
        top_k: int,
        allowed_chunk_db_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return (chunk_db_id, bm25_score) pairs, sorted by score descending.

        Returns an empty list when the index is empty or the query has no hits.
        """
        if allowed_chunk_db_ids is not None and not allowed_chunk_db_ids:
            return []

        with self._lock:
            if not self._corpus:
                return []

            bm25 = self._get_or_build()
            tokens = _tokenize(query)
            if not tokens:
                return []

            scores: list[float] = bm25.get_scores(tokens).tolist()
            id_map_snapshot = list(self._id_map)

        # Filter before slicing top_k so small scoped documents aren't crowded out.
        candidates = (
            (idx, score)
            for idx, score in enumerate(scores)
            if score > 0.0
            and (allowed_chunk_db_ids is None or id_map_snapshot[idx] in allowed_chunk_db_ids)
        )
        ranked = sorted(candidates, key=lambda x: x[1], reverse=True)
        return [(id_map_snapshot[idx], score) for idx, score in ranked[:top_k]]

    def total_docs(self) -> int:
        with self._lock:
            return len(self._corpus)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def _index_path(self) -> Path:
        return settings.index_dir / settings.bm25_index_file

    def _save(self) -> None:
        """Persist corpus and id_map (call while holding lock)."""
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        with open(self._index_path(), "wb") as f:
            pickle.dump({"corpus": self._corpus, "id_map": self._id_map}, f)

    def load(self) -> None:
        """Load from disk at startup. No-op if file doesn't exist."""
        path = self._index_path()
        if not path.exists():
            return
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            with self._lock:
                self._corpus = data["corpus"]
                self._id_map = data["id_map"]
                self._bm25 = None
            logger.info("Loaded BM25 index from disk: %d docs", len(self._corpus))
        except Exception as e:
            logger.error("Failed to load BM25 index: %s — starting fresh", e)

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #

    def _get_or_build(self):
        """Build BM25Plus if not cached (call while holding lock)."""
        if self._bm25 is None:
            try:
                from rank_bm25 import BM25Plus  # type: ignore[import]
            except ImportError as e:
                raise RuntimeError(
                    "rank_bm25 is not installed. Run: pip install rank-bm25"
                ) from e
            self._bm25 = BM25Plus(self._corpus)
            logger.debug("Built BM25Plus index over %d docs", len(self._corpus))
        return self._bm25


# Shared instance used by the application
bm25_index = BM25Index()
