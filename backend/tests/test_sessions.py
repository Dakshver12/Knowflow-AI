"""Tests for sessions, citations persistence, auto-title, rename, and SQLite migration."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.query import _auto_title_from_query
from app.core.cache import query_cache
from app.core.settings import settings
from app.db.models import Base, Document
from app.db.session import _migrate_sqlite, get_db
from app.generation.llm import LLMResponse
from app.main import app
from app.retrieval.retriever import RetrievedChunk


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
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

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    query_cache.invalidate_all()
    try:
        with TestClient(app) as client:
            yield client, TestingSessionLocal
    finally:
        app.dependency_overrides.clear()
        query_cache.invalidate_all()
        engine.dispose()


def test_sqlite_migration_adds_citations_json_column(tmp_path):
    db_file = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{db_file}")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    role VARCHAR(16) NOT NULL,
                    content TEXT NOT NULL,
                    rewritten_query TEXT,
                    citation_chunk_ids TEXT,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        conn.execute(
            text(
                "INSERT INTO chat_messages (session_id, role, content) "
                "VALUES (1, 'assistant', 'Legacy answer')"
            )
        )

    # Running twice must be safe and idempotent
    _migrate_sqlite(engine)
    _migrate_sqlite(engine)

    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(chat_messages)")).fetchall()}
        assert "citations_json" in cols
        row = conn.execute(text("SELECT content, citations_json FROM chat_messages")).fetchone()
        assert row == ("Legacy answer", None)

    engine.dispose()


def test_auto_title_truncation():
    assert _auto_title_from_query("Short question?") == "Short question?"
    long_q = "How does multi-head self-attention compare to single-head attention in transformer encoders?"
    title = _auto_title_from_query(long_q, max_len=60)
    assert len(title) <= 60
    assert title.endswith("…")


def test_session_rename_and_404(api_client):
    client, _ = api_client
    created = client.post("/sessions", json={}).json()
    assert created["title"] == "New conversation"

    renamed = client.patch(f"/sessions/{created['id']}", json={"title": "  Transformers Study  "})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Transformers Study"

    bad = client.patch(f"/sessions/{created['id']}", json={"title": "   "})
    assert bad.status_code == 422

    missing = client.patch("/sessions/999999", json={"title": "Nope"})
    assert missing.status_code == 404


def test_reopen_session_returns_persisted_citations_and_auto_title(api_client):
    client, SessionLocal = api_client
    with SessionLocal() as db:
        db.add(Document(filename="doc.md", original_name="attention.md", file_type="md", total_pages=1, total_chunks=1))
        db.commit()

    sess = client.post("/sessions", json={}).json()
    chunks = [
        RetrievedChunk(
            chunk_id=7,
            doc_id=1,
            doc_name="attention.md",
            page=3,
            chunk_index=0,
            text="Scaled dot-product attention divides by sqrt(d_k) before softmax.",
            score=0.95,
        )
    ]
    fake_llm = type(
        "FakeLLM",
        (),
        {
            "complete": lambda self, system, user: LLMResponse(
                text="It divides dot products by sqrt(d_k) [1].",
                input_tokens=30,
                output_tokens=12,
                model="mock-model",
            )
        },
    )()

    long_question = "Can you explain in detail why scaled dot-product attention divides by sqrt of d_k?"
    with (
        patch("app.api.query.hybrid_retrieve", return_value=chunks),
        patch("app.api.query.get_llm", return_value=fake_llm),
        patch("app.api.query.rewrite_query", side_effect=lambda q, h: q),
    ):
        q_resp = client.post("/query", json={"query": long_question, "session_id": sess["id"]})

    assert q_resp.status_code == 200

    reopened = client.get(f"/sessions/{sess['id']}")
    assert reopened.status_code == 200
    body = reopened.json()
    assert body["title"] != "New conversation"
    assert len(body["title"]) <= 60
    assert len(body["messages"]) == 2

    assistant_msg = body["messages"][1]
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["is_refusal"] is False
    assert len(assistant_msg["citations"]) == 1
    assert assistant_msg["citations"][0] == {
        "label": 1,
        "chunk_id": 7,
        "doc_id": 1,
        "doc_name": "attention.md",
        "page": 3,
        "snippet": "Scaled dot-product attention divides by sqrt(d_k) before softmax.",
    }
