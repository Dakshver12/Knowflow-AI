"""Tests for per-document scoping (doc_ids) across FAISS, BM25, and POST /query."""

from __future__ import annotations

import pickle
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.cache import query_cache
from app.core.settings import settings
from app.db.models import Base, Chunk, Document
from app.db.session import get_db
from app.generation.llm import LLMResponse
from app.main import app
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_store import VectorStore


class _FakeIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._vecs: list[np.ndarray] = []

    @property
    def ntotal(self) -> int:
        return len(self._vecs)

    def add(self, vecs: np.ndarray) -> None:
        for row in vecs:
            self._vecs.append(np.asarray(row, dtype=np.float32))

    def reconstruct(self, fid: int) -> np.ndarray:
        return self._vecs[fid]

    def search(self, query_embedding: np.ndarray, k: int):
        q = query_embedding[0].astype(np.float32)
        scores = np.array([float(v @ q) for v in self._vecs], dtype=np.float32)
        order = np.argsort(-scores)[:k]
        return scores[order].reshape(1, -1), order.reshape(1, -1)


def test_vector_store_filters_before_top_k(tmp_path, monkeypatch):
    fake = types.ModuleType("faiss")
    fake.METRIC_INNER_PRODUCT = 0
    fake.IndexFlatIP = _FakeIndex
    fake.IndexHNSWFlat = lambda dim, _m, _metric: _FakeIndex(dim)
    fake.write_index = lambda idx, path: pickle.dump(idx, open(path, "wb"))
    fake.read_index = lambda path: pickle.load(open(path, "rb"))
    monkeypatch.setitem(sys.modules, "faiss", fake)
    monkeypatch.setattr(settings, "index_dir", tmp_path)
    monkeypatch.setattr(settings, "faiss_index_type", "flat")

    store = VectorStore()
    vecs = np.array(
        [
            [1.0, 0.0],   # chunk 1 (best global match)
            [0.95, 0.05], # chunk 2 (second global match)
            [0.4, 0.9],   # chunk 3 (only allowed chunk)
        ],
        dtype=np.float32,
    )
    store.add(vecs, [1, 2, 3])
    q = np.array([[1.0, 0.0]], dtype=np.float32)

    hits = store.search(q, top_k=1, allowed_chunk_db_ids={3})
    assert [cid for cid, _ in hits] == [3]


def test_bm25_filters_before_top_k(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "index_dir", tmp_path)
    idx = BM25Index()
    idx.add(
        [
            "risk analysis table risk risk risk",
            "risk analysis mitigation summary",
            "unrelated payroll notes",
        ],
        [1, 2, 3],
    )
    hits = idx.search("risk analysis", top_k=1, allowed_chunk_db_ids={2})
    assert [cid for cid, _ in hits] == [2]


@pytest.fixture()
def scoped_client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    query_cache.invalidate_all()

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with TestingSessionLocal() as db:
        d1 = Document(filename="a.md", original_name="alpha.md", file_type="md", total_pages=1, total_chunks=1)
        d2 = Document(filename="b.md", original_name="beta.md", file_type="md", total_pages=1, total_chunks=1)
        db.add_all([d1, d2])
        db.flush()
        db.add_all([
            Chunk(doc_id=d1.id, page=1, chunk_index=0, text="Alpha document content."),
            Chunk(doc_id=d2.id, page=1, chunk_index=0, text="Beta document content."),
        ])
        db.commit()
        ids = (d1.id, d2.id)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            yield client, ids
    finally:
        app.dependency_overrides.clear()
        query_cache.invalidate_all()
        engine.dispose()


def test_query_returns_404_for_unknown_doc_id(scoped_client):
    client, _ = scoped_client
    r = client.post("/query", json={"query": "anything", "doc_ids": [999]})
    assert r.status_code == 404


def test_query_passes_doc_ids_and_isolates_cache(scoped_client):
    client, (d1_id, d2_id) = scoped_client
    seen_doc_ids = []

    def _fake_retrieve(query, db, top_k=None, min_score=None, doc_ids=None):
        seen_doc_ids.append(doc_ids)
        return []

    class _FakeLLM:
        def complete(self, system, user):
            return LLMResponse(text="I can't find this in your documents.", model="fake")

    with (
        patch("app.api.query.hybrid_retrieve", side_effect=_fake_retrieve),
        patch("app.api.query.get_llm", return_value=_FakeLLM()),
        patch("app.api.query.rewrite_query", side_effect=lambda q, h: q),
    ):
        r1 = client.post("/query", json={"query": "same question", "doc_ids": [d1_id]})
        r2 = client.post("/query", json={"query": "same question", "doc_ids": [d2_id]})
        r3 = client.post("/query", json={"query": "same question", "doc_ids": [d1_id]})

    assert r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200
    assert seen_doc_ids == [[d1_id], [d2_id]]
    assert r2.json()["cache_hit"] is False
    assert r3.json()["cache_hit"] is True
