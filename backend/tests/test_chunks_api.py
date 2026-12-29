"""Tests for GET /chunks/{chunk_id}."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.settings import settings
from app.db.models import Base, Chunk, Document
from app.db.session import get_db
from app.main import app


@pytest.fixture()
def chunk_client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with TestingSessionLocal() as db:
        doc = Document(
            filename="stored.pdf",
            original_name="lecture1.pdf",
            file_type="pdf",
            total_pages=2,
            total_chunks=3,
        )
        db.add(doc)
        db.flush()
        c0 = Chunk(doc_id=doc.id, page=1, chunk_index=0, text="Chunk zero text.")
        c1 = Chunk(doc_id=doc.id, page=1, chunk_index=1, text="Chunk one text.")
        c2 = Chunk(doc_id=doc.id, page=2, chunk_index=2, text="Chunk two text.")
        db.add_all([c0, c1, c2])
        db.commit()
        ids = (c0.id, c1.id, c2.id, doc.id)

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
        engine.dispose()


def test_get_middle_chunk_includes_neighbors(chunk_client):
    client, (c0_id, c1_id, c2_id, doc_id) = chunk_client
    resp = client.get(f"/chunks/{c1_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["chunk_id"] == c1_id
    assert data["doc_id"] == doc_id
    assert data["doc_name"] == "lecture1.pdf"
    assert data["page"] == 1
    assert data["text"] == "Chunk one text."
    assert data["prev_chunk"]["chunk_id"] == c0_id
    assert data["prev_chunk"]["text"] == "Chunk zero text."
    assert data["next_chunk"]["chunk_id"] == c2_id
    assert data["next_chunk"]["text"] == "Chunk two text."


def test_get_boundary_chunks_have_null_missing_neighbor(chunk_client):
    client, (c0_id, _c1_id, c2_id, _doc_id) = chunk_client

    first = client.get(f"/chunks/{c0_id}").json()
    assert first["prev_chunk"] is None
    assert first["next_chunk"] is not None

    last = client.get(f"/chunks/{c2_id}").json()
    assert last["prev_chunk"] is not None
    assert last["next_chunk"] is None


def test_get_missing_chunk_returns_404(chunk_client):
    client, _ = chunk_client
    resp = client.get("/chunks/999999")
    assert resp.status_code == 404
