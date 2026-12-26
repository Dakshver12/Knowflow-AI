"""Tests for hybrid RRF fusion logic.

Hybrid retrieval is tested by injecting fake dense and BM25 results and
verifying that RRF scores are computed correctly and final ranking is as
expected. No real FAISS index or embedding model is used.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, Chunk, Document
from app.retrieval.hybrid import hybrid_retrieve
from app.retrieval.retriever import RetrievalError, RetrievedChunk


# ------------------------------------------------------------------ #
# DB fixture (reused from test_retriever pattern)
# ------------------------------------------------------------------ #

@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()

    doc = Document(
        filename="test.pdf", original_name="Test.pdf",
        file_type="pdf", total_pages=2, total_chunks=4,
    )
    session.add(doc)
    session.flush()

    chunks = [
        Chunk(doc_id=doc.id, page=1, chunk_index=0, text="Alpha text.", faiss_id=0),
        Chunk(doc_id=doc.id, page=1, chunk_index=1, text="Beta text.", faiss_id=1),
        Chunk(doc_id=doc.id, page=2, chunk_index=2, text="Gamma text.", faiss_id=2),
        Chunk(doc_id=doc.id, page=2, chunk_index=3, text="Delta text.", faiss_id=3),
    ]
    for c in chunks:
        session.add(c)
    session.commit()
    yield session, doc, chunks
    session.close()


# ------------------------------------------------------------------ #
# RRF score property tests
# ------------------------------------------------------------------ #

def test_rrf_scores_sum_contributions(db_session):
    """A chunk ranked #1 in both lists should outscore one ranked high in only one."""
    session, doc, chunks = db_session
    cids = [c.id for c in chunks]

    # Dense: cids[0] rank1, cids[1] rank2
    # BM25:  cids[0] rank1, cids[2] rank2
    # → cids[0] gets 2 RRF contributions, cids[1] and cids[2] get 1 each
    with (
        patch("app.retrieval.hybrid.embed_query", return_value=np.zeros((1, 4), dtype=np.float32)),
        patch("app.retrieval.hybrid.vector_store") as mvs,
        patch("app.retrieval.hybrid.bm25_index") as mbm25,
    ):
        mvs.total_vectors.return_value = 4
        mbm25.total_docs.return_value = 4
        mvs.search.return_value = [(cids[0], 0.9), (cids[1], 0.7)]
        mbm25.search.return_value = [(cids[0], 5.0), (cids[2], 3.0)]

        results = hybrid_retrieve("test", session, top_k=4, fetch_k=4, min_score=0.0, rrf_k=60)

    result_ids = [r.chunk_id for r in results]
    # cids[0] must be first
    assert result_ids[0] == cids[0]
    # cids[0] score must be higher than cids[1] and cids[2]
    scores = {r.chunk_id: r.score for r in results}
    assert scores[cids[0]] > scores.get(cids[1], 0.0)
    assert scores[cids[0]] > scores.get(cids[2], 0.0)


def test_rrf_chunk_only_in_bm25_still_returned(db_session):
    """A chunk that appears only in BM25 results (not dense) should still be returned."""
    session, doc, chunks = db_session
    cids = [c.id for c in chunks]

    with (
        patch("app.retrieval.hybrid.embed_query", return_value=np.zeros((1, 4), dtype=np.float32)),
        patch("app.retrieval.hybrid.vector_store") as mvs,
        patch("app.retrieval.hybrid.bm25_index") as mbm25,
    ):
        mvs.total_vectors.return_value = 4
        mbm25.total_docs.return_value = 4
        mvs.search.return_value = [(cids[0], 0.9)]          # only chunk 0 from dense
        mbm25.search.return_value = [(cids[3], 8.0)]         # only chunk 3 from BM25

        results = hybrid_retrieve("test", session, top_k=4, fetch_k=4, min_score=0.0, rrf_k=60)

    result_ids = {r.chunk_id for r in results}
    assert cids[0] in result_ids
    assert cids[3] in result_ids


def test_rrf_top_k_limits_output(db_session):
    session, doc, chunks = db_session
    cids = [c.id for c in chunks]

    with (
        patch("app.retrieval.hybrid.embed_query", return_value=np.zeros((1, 4), dtype=np.float32)),
        patch("app.retrieval.hybrid.vector_store") as mvs,
        patch("app.retrieval.hybrid.bm25_index") as mbm25,
    ):
        mvs.total_vectors.return_value = 4
        mbm25.total_docs.return_value = 4
        mvs.search.return_value = [(cids[i], 0.9 - i * 0.1) for i in range(4)]
        mbm25.search.return_value = [(cids[i], 5.0 - i) for i in range(4)]

        results = hybrid_retrieve("test", session, top_k=2, fetch_k=4, min_score=0.0, rrf_k=60)

    assert len(results) <= 2


def test_hybrid_raises_when_both_indexes_empty(db_session):
    session, _, _ = db_session

    with (
        patch("app.retrieval.hybrid.vector_store") as mvs,
        patch("app.retrieval.hybrid.bm25_index") as mbm25,
    ):
        mvs.total_vectors.return_value = 0
        mbm25.total_docs.return_value = 0

        with pytest.raises(RetrievalError):
            hybrid_retrieve("test", session)


def test_hybrid_works_with_only_dense_results(db_session):
    """When BM25 is empty, only dense results feed into RRF."""
    session, doc, chunks = db_session
    cids = [c.id for c in chunks]

    with (
        patch("app.retrieval.hybrid.embed_query", return_value=np.zeros((1, 4), dtype=np.float32)),
        patch("app.retrieval.hybrid.vector_store") as mvs,
        patch("app.retrieval.hybrid.bm25_index") as mbm25,
    ):
        mvs.total_vectors.return_value = 2
        mbm25.total_docs.return_value = 0
        mvs.search.return_value = [(cids[0], 0.9), (cids[1], 0.7)]
        mbm25.search.return_value = []

        results = hybrid_retrieve("test", session, top_k=2, fetch_k=4, min_score=0.0, rrf_k=60)

    assert len(results) == 2


def test_rrf_k_constant_affects_score_magnitude(db_session):
    """Higher rrf_k → smaller score differences between ranks (flatter distribution)."""
    session, doc, chunks = db_session
    cids = [c.id for c in chunks]

    def _run(rrf_k: int) -> dict[int, float]:
        with (
            patch("app.retrieval.hybrid.embed_query", return_value=np.zeros((1, 4), dtype=np.float32)),
            patch("app.retrieval.hybrid.vector_store") as mvs,
            patch("app.retrieval.hybrid.bm25_index") as mbm25,
        ):
            mvs.total_vectors.return_value = 2
            mbm25.total_docs.return_value = 2
            mvs.search.return_value = [(cids[0], 0.9), (cids[1], 0.5)]
            mbm25.search.return_value = [(cids[0], 5.0), (cids[1], 2.0)]
            results = hybrid_retrieve(
                "test", session, top_k=2, fetch_k=4, min_score=0.0, rrf_k=rrf_k
            )
        return {r.chunk_id: r.score for r in results}

    scores_low_k = _run(1)
    scores_high_k = _run(100)

    # With low k, rank-1 vs rank-2 score gap is larger
    gap_low = scores_low_k[cids[0]] - scores_low_k[cids[1]]
    gap_high = scores_high_k[cids[0]] - scores_high_k[cids[1]]
    assert gap_low > gap_high


def test_hybrid_result_has_correct_metadata(db_session):
    session, doc, chunks = db_session
    target = chunks[0]

    with (
        patch("app.retrieval.hybrid.embed_query", return_value=np.zeros((1, 4), dtype=np.float32)),
        patch("app.retrieval.hybrid.vector_store") as mvs,
        patch("app.retrieval.hybrid.bm25_index") as mbm25,
    ):
        mvs.total_vectors.return_value = 1
        mbm25.total_docs.return_value = 1
        mvs.search.return_value = [(target.id, 0.9)]
        mbm25.search.return_value = [(target.id, 3.0)]

        results = hybrid_retrieve("alpha", session, top_k=1, fetch_k=4, min_score=0.0)

    assert len(results) == 1
    r = results[0]
    assert r.chunk_id == target.id
    assert r.doc_name == doc.original_name
    assert r.page == target.page
    assert r.text == target.text
    assert isinstance(r, RetrievedChunk)
