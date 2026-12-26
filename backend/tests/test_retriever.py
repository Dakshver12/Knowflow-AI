"""Tests for retrieval: score threshold filtering and result structure.

These tests use a fake VectorStore and fake embedder so they run without
any GPU, model download, or real FAISS index.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, Chunk, Document
from app.retrieval.retriever import RetrievalError, RetrievedChunk, retrieve


# ------------------------------------------------------------------ #
# In-memory SQLite fixture
# ------------------------------------------------------------------ #

@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()

    # Seed one document with three chunks
    doc = Document(
        filename="test.pdf",
        original_name="Test Document.pdf",
        file_type="pdf",
        total_pages=2,
        total_chunks=3,
    )
    session.add(doc)
    session.flush()

    chunks = [
        Chunk(doc_id=doc.id, page=1, chunk_index=0, text="Alpha chunk text.", faiss_id=0),
        Chunk(doc_id=doc.id, page=1, chunk_index=1, text="Beta chunk text.", faiss_id=1),
        Chunk(doc_id=doc.id, page=2, chunk_index=2, text="Gamma chunk text.", faiss_id=2),
    ]
    for c in chunks:
        session.add(c)
    session.commit()

    yield session, doc, chunks
    session.close()


# ------------------------------------------------------------------ #
# Tests
# ------------------------------------------------------------------ #

def test_retrieve_returns_enriched_chunks(db_session):
    session, doc, chunks = db_session
    chunk_ids = [c.id for c in chunks]
    scores = [0.90, 0.75, 0.60]

    with (
        patch("app.retrieval.retriever.embed_query", return_value=np.zeros((1, 384), dtype=np.float32)),
        patch("app.retrieval.retriever.vector_store") as mock_vs,
    ):
        mock_vs.total_vectors.return_value = 3
        mock_vs.search.return_value = list(zip(chunk_ids, scores))

        results = retrieve("What is alpha?", session, top_k=3, min_score=0.0)

    assert len(results) == 3
    assert all(isinstance(r, RetrievedChunk) for r in results)
    # Sorted by score descending
    assert results[0].score >= results[1].score >= results[2].score


def test_min_score_threshold_filters_low_scores(db_session):
    session, doc, chunks = db_session
    chunk_ids = [c.id for c in chunks]
    # Only first chunk passes threshold of 0.80
    scores = [0.90, 0.70, 0.50]

    with (
        patch("app.retrieval.retriever.embed_query", return_value=np.zeros((1, 384), dtype=np.float32)),
        patch("app.retrieval.retriever.vector_store") as mock_vs,
    ):
        mock_vs.total_vectors.return_value = 3
        mock_vs.search.return_value = list(zip(chunk_ids, scores))

        results = retrieve("test query", session, top_k=3, min_score=0.80)

    assert len(results) == 1
    assert results[0].score == 0.90


def test_all_below_threshold_returns_empty(db_session):
    session, doc, chunks = db_session
    chunk_ids = [c.id for c in chunks]
    scores = [0.20, 0.15, 0.10]

    with (
        patch("app.retrieval.retriever.embed_query", return_value=np.zeros((1, 384), dtype=np.float32)),
        patch("app.retrieval.retriever.vector_store") as mock_vs,
    ):
        mock_vs.total_vectors.return_value = 3
        mock_vs.search.return_value = list(zip(chunk_ids, scores))

        results = retrieve("test query", session, top_k=3, min_score=0.50)

    assert results == []


def test_empty_index_raises_retrieval_error(db_session):
    session, _, _ = db_session

    with patch("app.retrieval.retriever.vector_store") as mock_vs:
        mock_vs.total_vectors.return_value = 0

        with pytest.raises(RetrievalError, match="empty"):
            retrieve("test query", session)


def test_retrieved_chunk_has_correct_metadata(db_session):
    session, doc, chunks = db_session
    target = chunks[0]  # Alpha chunk, page 1

    with (
        patch("app.retrieval.retriever.embed_query", return_value=np.zeros((1, 384), dtype=np.float32)),
        patch("app.retrieval.retriever.vector_store") as mock_vs,
    ):
        mock_vs.total_vectors.return_value = 3
        mock_vs.search.return_value = [(target.id, 0.95)]

        results = retrieve("alpha", session, top_k=1, min_score=0.0)

    assert len(results) == 1
    r = results[0]
    assert r.chunk_id == target.id
    assert r.doc_id == doc.id
    assert r.doc_name == doc.original_name
    assert r.page == 1
    assert r.text == "Alpha chunk text."
    assert r.score == pytest.approx(0.95)


def test_faiss_ghost_id_is_skipped(db_session):
    """An ID returned by FAISS that has no matching SQLite row should be silently skipped."""
    session, doc, chunks = db_session
    nonexistent_id = 99999

    with (
        patch("app.retrieval.retriever.embed_query", return_value=np.zeros((1, 384), dtype=np.float32)),
        patch("app.retrieval.retriever.vector_store") as mock_vs,
    ):
        mock_vs.total_vectors.return_value = 1
        mock_vs.search.return_value = [(nonexistent_id, 0.95)]

        results = retrieve("test", session, top_k=1, min_score=0.0)

    assert results == []


def test_top_k_override(db_session):
    session, doc, chunks = db_session
    chunk_ids = [c.id for c in chunks]
    scores = [0.9, 0.8, 0.7]

    with (
        patch("app.retrieval.retriever.embed_query", return_value=np.zeros((1, 384), dtype=np.float32)),
        patch("app.retrieval.retriever.vector_store") as mock_vs,
    ):
        mock_vs.total_vectors.return_value = 3
        # Return only 1 result when top_k=1 is passed through to search
        mock_vs.search.return_value = [(chunk_ids[0], scores[0])]

        results = retrieve("test", session, top_k=1, min_score=0.0)

    assert len(results) == 1
    # Verify search was called with top_k=1
    mock_vs.search.assert_called_once()
    call_kwargs = mock_vs.search.call_args
    assert call_kwargs[1]["top_k"] == 1 or call_kwargs[0][1] == 1
