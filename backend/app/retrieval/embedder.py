"""Sentence-transformers embedding wrapper.

Loads the model once (lazy singleton) and exposes a single encode() call
that returns L2-normalised float32 numpy arrays suitable for cosine similarity
in FAISS inner-product indexes.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from app.core.settings import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model() -> "SentenceTransformer":
    """Load the embedding model exactly once per process."""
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
    model = SentenceTransformer(settings.embedding_model, device=settings.embedding_device)
    return model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of strings and return an L2-normalised (n, dim) float32 array.

    L2 normalisation means cosine similarity == inner product, which lets us
    use FAISS IndexFlatIP / HNSW with IP metric and get cosine scores directly.

    Args:
        texts: Non-empty list of strings to embed.

    Returns:
        numpy array of shape (len(texts), embedding_dim), dtype float32.

    Raises:
        ValueError: If texts is empty.
    """
    if not texts:
        raise ValueError("embed_texts requires at least one text string.")

    model = _load_model()

    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=settings.embedding_batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,  # L2 normalise → cosine sim == inner product
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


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
