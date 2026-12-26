"""In-memory LRU query result cache with TTL.

Cache key: SHA-256 of (normalised_query + sorted_doc_ids).
This means the cache is automatically invalidated per document set —
adding or removing a document produces a different key.

The cache stores the full serialisable QueryResponse payload (as a dict)
so the endpoint can return it directly without hitting the LLM again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import threading
from collections import OrderedDict
from typing import Any

from app.core.settings import settings

logger = logging.getLogger(__name__)


def _make_key(query: str, doc_ids: list[int]) -> str:
    """Produce a stable SHA-256 cache key."""
    normalised = query.strip().lower()
    payload = json.dumps({"q": normalised, "docs": sorted(doc_ids)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class QueryCache:
    """Thread-safe LRU cache with per-entry TTL.

    Entries are evicted either when the cache is full (LRU) or when they
    have exceeded their TTL, whichever comes first.
    """

    def __init__(self, max_size: int, ttl_seconds: int) -> None:
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def get(self, query: str, doc_ids: list[int]) -> Any | None:
        """Return cached payload or None if absent / expired."""
        if not settings.cache_enabled:
            return None

        key = _make_key(query, doc_ids)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None

            ts, payload = entry
            if time.monotonic() - ts > self._ttl:
                del self._store[key]
                logger.debug("Cache TTL expired for key %s…", key[:8])
                return None

            # Move to end (most recently used)
            self._store.move_to_end(key)
            logger.debug("Cache hit for key %s…", key[:8])
            return payload

    def set(self, query: str, doc_ids: list[int], payload: Any) -> None:
        """Store payload. Evicts LRU entry when at capacity."""
        if not settings.cache_enabled:
            return

        key = _make_key(query, doc_ids)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (time.monotonic(), payload)
            if len(self._store) > self._max_size:
                evicted_key, _ = self._store.popitem(last=False)
                logger.debug("Cache evicted LRU key %s…", evicted_key[:8])

    def invalidate_all(self) -> None:
        """Clear the entire cache (call after bulk document changes)."""
        with self._lock:
            self._store.clear()
        logger.info("Query cache cleared")

    def size(self) -> int:
        with self._lock:
            return len(self._store)


# Single shared instance
query_cache = QueryCache(
    max_size=settings.cache_max_size,
    ttl_seconds=settings.cache_ttl_seconds,
)
