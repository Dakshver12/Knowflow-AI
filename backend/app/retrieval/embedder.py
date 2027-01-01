"""Sentence-transformers embedding wrapper.

Loads the model once (lazy singleton) and exposes a single encode() call
that returns L2-normalised float32 numpy arrays suitable for cosine similarity
in FAISS inner-product indexes.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from app.core.settings import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_cached_model: "SentenceTransformer | None" = None
_cached_model_key: tuple[str, str] | None = None


def _load_model() -> "SentenceTransformer":
    """Load the embedding model once per process (thread-safe, prefers local cache)."""
    global _cached_model, _cached_model_key
    key = (settings.embedding_model, settings.embedding_device)
    if _cached_model is not None and _cached_model_key == key:
        return _cached_model

    with _model_lock:
        if _cached_model is not None and _cached_model_key == key:
            return _cached_model

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as e:
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install sentence-transformers"
            ) from e

        logger.info(
            "Loading embedding model '%s' on device '%s'",
            settings.embedding_model,
            settings.embedding_device,
        )
        # Prefer the local HF cache first to avoid slow Hub HEAD/GET round-trips.
        try:
            model = SentenceTransformer(
                settings.embedding_model,
                device=settings.embedding_device,
                local_files_only=True,
            )
            logger.info("Loaded embedding model '%s' from local cache", settings.embedding_model)
        except Exception:
            logger.info(
                "Embedding model '%s' not found locally; downloading from Hugging Face",
                settings.embedding_model,
            )
            model = SentenceTransformer(
                settings.embedding_model,
                device=settings.embedding_device,
            )

        _cached_model = model
        _cached_model_key = key
        return model


def is_ready() -> bool:
    """Return True once the embedding model is loaded in memory."""
    return _cached_model is not None


def warmup() -> None:
    """Pre-load the embedding model so the first upload or query doesn't stall."""
    try:
        _load_model()
    except Exception as e:  # noqa: BLE001
        logger.warning("Embedding model warm-up skipped: %s", e)


def embed_texts(
    texts: list[str],
    on_progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Embed a list of strings and return an L2-normalised (n, dim) float32 array.

    L2 normalisation means cosine similarity == inner product, which lets us
    use FAISS IndexFlatIP / HNSW with IP metric and get cosine scores directly.

    Args:
        texts: Non-empty list of strings to embed.
        on_progress: Optional callback invoked as ``on_progress(done, total)``
            after each batch completes.

    Returns:
        numpy array of shape (len(texts), embedding_dim), dtype float32.

    Raises:
        ValueError: If texts is empty.
    """
    if not texts:
        raise ValueError("embed_texts requires at least one text string.")

    model = _load_model()
    batch_size = settings.embedding_batch_size
    total = len(texts)

    if on_progress is None or total <= batch_size:
        embeddings: np.ndarray = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,  # L2 normalise → cosine sim == inner product
            convert_to_numpy=True,
        )
        if on_progress is not None:
            on_progress(total, total)
        return embeddings.astype(np.float32)

    parts: list[np.ndarray] = []
    done = 0
    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        part = model.encode(
            batch,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        parts.append(part.astype(np.float32))
        done += len(batch)
        on_progress(done, total)

    return np.vstack(parts).astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string.

    BGE models perform better with the instruction prefix on queries.
    Returns shape (1, dim) float32 array.
    """
    # BGE models recommend this prefix for retrieval queries
    if "bge" in settings.embedding_model.lower():
        query = f"Represent this sentence for searching relevant passages: {query}"
    return embed_texts([query])


def embedding_dim() -> int:
    """Return the dimensionality of the loaded embedding model."""
    model = _load_model()
    return model.get_sentence_embedding_dimension()  # type: ignore[return-value]
