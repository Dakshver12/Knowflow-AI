"""FAISS vector store with Flat and HNSW index support.

The index and a faiss_id→chunk_db_id mapping are persisted to disk so they
survive server restarts. The store is loaded once at startup; writes are
protected by a threading lock.
"""

from __future__ import annotations

import logging
import pickle
import threading
from pathlib import Path
from typing import Literal

import numpy as np

from app.core.settings import settings

logger = logging.getLogger(__name__)

IndexType = Literal["flat", "hnsw"]


class VectorStore:
    """Wraps a FAISS index and maintains a faiss_id → chunk_db_id mapping.

    faiss_id is the sequential integer FAISS uses internally (0, 1, 2 …).
    chunk_db_id is the primary key of the Chunk row in SQLite.

    After adding vectors the store auto-saves to disk.
    """

    _INDEX_FILE = "faiss.index"
    _MAP_FILE = "faiss_id_map.pkl"  # list[int]: position i → chunk_db_id

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._index = None  # faiss index, loaded lazily
        self._id_map: list[int] = []  # faiss_id → chunk_db_id
        self._dim: int | None = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def add(self, embeddings: np.ndarray, chunk_db_ids: list[int]) -> list[int]:
        """Add embeddings to the index and return the assigned faiss_ids.

        Args:
            embeddings: float32 array of shape (n, dim).
            chunk_db_ids: Corresponding SQLite Chunk.id values.

        Returns:
            List of faiss_ids assigned to each vector (sequential ints).
        """
        if len(embeddings) != len(chunk_db_ids):
            raise ValueError("embeddings and chunk_db_ids must have the same length")

        with self._lock:
            index = self._get_or_create_index(embeddings.shape[1])
            start_id = index.ntotal
            index.add(embeddings)  # type: ignore[union-attr]
            faiss_ids = list(range(start_id, start_id + len(chunk_db_ids)))
            self._id_map.extend(chunk_db_ids)
            self._save()
            return faiss_ids

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        allowed_chunk_db_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Search for the top_k nearest neighbours.

        Args:
            query_embedding: float32 array of shape (1, dim).
            top_k: Number of results to return.
            allowed_chunk_db_ids: Optional allow-list of SQLite Chunk.id values.
                When provided, filtering happens before taking top_k so small
                documents are not crowded out by unrelated chunks.

        Returns:
            List of (chunk_db_id, score) tuples, sorted by score descending.
            score is the inner-product (== cosine similarity for normalised vectors).
        """
        if allowed_chunk_db_ids is not None and not allowed_chunk_db_ids:
            return []

        with self._lock:
            index = self._load_if_needed()
            if index is None or index.ntotal == 0:
                return []

            if allowed_chunk_db_ids is not None:
                allowed_positions = [
                    fid
                    for fid, cid in enumerate(self._id_map)
                    if cid in allowed_chunk_db_ids
                ]
                if not allowed_positions:
                    return []

                # Exact inner-product scoring on the allowed subset avoids HNSW
                # missing relevant chunks when the subset is small.
                if hasattr(index, "reconstruct"):
                    try:
                        vecs = np.vstack(
                            [index.reconstruct(fid) for fid in allowed_positions]
                        ).astype(np.float32)
                        q = query_embedding[0].astype(np.float32)
                        scores = vecs @ q
                        order = np.argsort(-scores)[:top_k]
                        return [
                            (self._id_map[allowed_positions[int(i)]], float(scores[int(i)]))
                            for i in order
                        ]
                    except Exception:  # noqa: BLE001
                        logger.debug("Subset reconstruct search failed; falling back to index.search")

                k = index.ntotal
            else:
                k = min(top_k, index.ntotal)

            scores, faiss_ids = index.search(query_embedding, k)  # type: ignore[union-attr]
            id_map_snapshot = list(self._id_map)

        results: list[tuple[int, float]] = []
        for score, fid in zip(scores[0], faiss_ids[0]):
            if fid < 0:  # FAISS returns -1 for padding
                continue
            if fid >= len(id_map_snapshot):
                logger.warning("faiss_id %d out of range (map size %d)", fid, len(id_map_snapshot))
                continue
            cid = id_map_snapshot[fid]
            if allowed_chunk_db_ids is not None and cid not in allowed_chunk_db_ids:
                continue
            results.append((cid, float(score)))
            if len(results) >= top_k:
                break

        return results

    def remove_by_chunk_db_ids(self, chunk_db_ids: set[int]) -> None:
        """Mark vectors as removed and rebuild the index without them.

        FAISS doesn't support in-place deletion for HNSW, so we rebuild.
        For Flat indexes we could use remove_ids, but rebuilding keeps the
        code path identical for both index types.
        """
        with self._lock:
            import faiss  # type: ignore[import]

            index = self._load_if_needed()
            if index is None or not self._id_map:
                return

            # Reconstruct all vectors then filter
            keep_faiss_ids = [
                fid for fid, cid in enumerate(self._id_map) if cid not in chunk_db_ids
            ]
            if not keep_faiss_ids:
                self._index = None
                self._id_map = []
                self._save()
                return

            # Reconstruct kept vectors — requires a Flat index or HNSW with storage
            try:
                kept_vecs = np.vstack(
                    [index.reconstruct(fid) for fid in keep_faiss_ids]
                ).astype(np.float32)
            except Exception as e:
                logger.error("Could not reconstruct vectors for deletion: %s", e)
                raise

            new_id_map = [self._id_map[fid] for fid in keep_faiss_ids]
            dim = kept_vecs.shape[1]

            new_index = _build_index(settings.faiss_index_type, dim)
            new_index.add(kept_vecs)

            self._index = new_index
            self._id_map = new_id_map
            self._save()

    def total_vectors(self) -> int:
        with self._lock:
            index = self._load_if_needed()
            return index.ntotal if index is not None else 0  # type: ignore[return-value]

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def _index_path(self) -> Path:
        return settings.index_dir / self._INDEX_FILE

    def _map_path(self) -> Path:
        return settings.index_dir / self._MAP_FILE

    def _save(self) -> None:
        """Persist the index and id-map to disk (call while holding lock)."""
        import faiss  # type: ignore[import]

        settings.index_dir.mkdir(parents=True, exist_ok=True)
        idx_path = self._index_path()
        if self._index is not None:
            faiss.write_index(self._index, str(idx_path))
        else:
            # Remove stale index file so deleted vectors cannot reappear on restart.
            idx_path.unlink(missing_ok=True)
        with open(self._map_path(), "wb") as f:
            pickle.dump(self._id_map, f)

    def _load_if_needed(self):
        """Load the persisted index from disk if not already in memory."""
        if self._index is not None:
            return self._index

        import faiss  # type: ignore[import]

        idx_path = self._index_path()
        map_path = self._map_path()

        if idx_path.exists() and map_path.exists():
            try:
                index = faiss.read_index(str(idx_path))
                with open(map_path, "rb") as f:
                    id_map = pickle.load(f)
                if index.ntotal != len(id_map):
                    logger.error(
                        "FAISS index/id_map mismatch (%d vectors vs %d IDs) — resetting",
                        index.ntotal,
                        len(id_map),
                    )
                    self._index = None
                    self._id_map = []
                    return None
                self._index = index
                self._id_map = id_map
                logger.info(
                    "Loaded FAISS index from disk: %d vectors", self._index.ntotal
                )
            except Exception as e:
                logger.error("Failed to load FAISS index: %s — starting fresh", e)
                self._index = None
                self._id_map = []

        return self._index

    def _get_or_create_index(self, dim: int):
        """Return existing index or build a new one of the configured type."""
        existing = self._load_if_needed()
        if existing is not None:
            return existing

        self._index = _build_index(settings.faiss_index_type, dim)
        self._dim = dim
        logger.info(
            "Created new FAISS %s index (dim=%d)", settings.faiss_index_type.upper(), dim
        )
        return self._index


def _build_index(index_type: IndexType, dim: int):
    """Construct a FAISS index of the requested type.

    Both types use Inner Product metric (cosine sim for L2-normalised vectors).
    HNSW stores raw vectors so we can reconstruct them for deletion rebuilds.
    """
    import faiss  # type: ignore[import]

    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "hnsw":
        # IndexHNSWFlat stores vectors — needed for reconstruct() during deletion
        index = faiss.IndexHNSWFlat(dim, settings.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = settings.hnsw_ef_construction
        index.hnsw.efSearch = settings.hnsw_ef_search
    else:
        raise ValueError(f"Unknown FAISS index type: {index_type!r}")

    return index


# Single shared instance used by the application
vector_store = VectorStore()
