"""Tests for non-blocking document ingestion, job tracking, and duplicate checks."""

from __future__ import annotations

import time
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import documents as docs_api
from app.core.settings import settings
from app.db.models import Base
from app.db.session import get_db
from app.ingestion.extractor import PageContent
from app.main import app


@pytest.fixture()
def docs_client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    docs_api.clear_jobs_for_tests()

    # A real file database, not an in-memory StaticPool one: the async-ingestion worker
    # thread and the request threads must not share a single SQLite connection, which
    # made test_async_upload_creates_and_completes_job fail intermittently.
    engine = create_engine(
        f"sqlite:///{tmp_path / 'docs_test.db'}",
        connect_args={"check_same_thread": False, "timeout": 15},
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def _fake_embed(texts, on_progress=None):
        if on_progress is not None:
            on_progress(len(texts), len(texts))
        return np.ones((len(texts), 4), dtype=np.float32)

    def _fake_add(embeddings, chunk_db_ids):
        return list(range(len(chunk_db_ids)))

    app.dependency_overrides[get_db] = override_get_db
    with (
        patch("app.api.documents.embed_texts", side_effect=_fake_embed),
        patch("app.api.documents.vector_store.add", side_effect=_fake_add),
        patch("app.api.documents.bm25_index.add"),
    ):
        try:
            with TestClient(app) as client:
                yield client
        finally:
            app.dependency_overrides.clear()
            docs_api.clear_jobs_for_tests()
            engine.dispose()


def test_duplicate_upload_returns_409(docs_client):
    payload = b"Hello KnowFlow duplicate detection test content."
    r1 = docs_client.post(
        "/documents",
        files={"file": ("notes.txt", payload, "text/plain")},
    )
    assert r1.status_code == 201, r1.text

    r2 = docs_client.post(
        "/documents",
        files={"file": ("notes_copy.txt", payload, "text/plain")},
    )
    assert r2.status_code == 409
    assert "already indexed" in r2.json()["detail"].lower()


def test_async_upload_creates_and_completes_job(docs_client):
    payload = b"Async ingestion test content that creates searchable chunks."
    r = docs_client.post(
        "/documents/async",
        files={"file": ("async_notes.txt", payload, "text/plain")},
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]

    deadline = time.monotonic() + 5.0
    final = None
    while time.monotonic() < deadline:
        poll = docs_client.get(f"/documents/jobs/{job_id}")
        assert poll.status_code == 200
        body = poll.json()
        if body["stage"] in ("done", "error"):
            final = body
            break
        time.sleep(0.05)

    assert final is not None
    assert final["stage"] == "done", final
    assert final["document"]["original_name"] == "async_notes.txt"
    assert final["chunks_done"] == final["chunks_total"] >= 1

    jobs = docs_client.get("/documents/jobs").json()
    assert any(j["job_id"] == job_id for j in jobs)


def test_empty_pages_surface_warning(docs_client):
    with patch(
        "app.api.documents.extract_with_meta",
        return_value=([PageContent(page=1, text="Readable page text.")], 2),
    ):
        r = docs_client.post(
            "/documents",
            files={"file": ("mixed.pdf", b"%PDF-fake", "application/pdf")},
        )
    assert r.status_code == 201, r.text
    assert r.json()["warning"] is not None
    assert "2 of 3 pages" in r.json()["warning"]


def test_missing_job_returns_404(docs_client):
    r = docs_client.get("/documents/jobs/does-not-exist")
    assert r.status_code == 404
