"""Tests for real SSE streaming (POST /query/stream) and LLM stream() wrappers."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.cache import query_cache
from app.core.settings import Settings, settings
from app.db.models import Base, ChatMessage, ChatSession, Document
from app.db.session import get_db
from app.generation.llm import AnthropicLLM, LLMStreamEvent, OpenAILLM
from app.main import app
from app.retrieval.retriever import RetrievedChunk


def _parse_sse(raw: str) -> list[dict]:
    events = []
    for block in raw.split("\n\n"):
        line = block.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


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


class _FakeStreamLLM:
    def __init__(self, events: list[LLMStreamEvent] | None = None, error: Exception | None = None):
        self._events = events or []
        self._error = error

    def complete(self, system: str, user: str):
        raise NotImplementedError

    def stream(self, system: str, user: str) -> Iterator[LLMStreamEvent]:
        for ev in self._events:
            yield ev
        if self._error is not None:
            raise self._error


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=101,
            doc_id=1,
            doc_name="notes.md",
            page=1,
            chunk_index=0,
            text="Gradient descent iteratively moves parameters opposite the gradient to minimize loss.",
            score=0.91,
        ),
        RetrievedChunk(
            chunk_id=102,
            doc_id=1,
            doc_name="notes.md",
            page=2,
            chunk_index=1,
            text="The learning rate controls the step size taken in each update.",
            score=0.77,
        ),
    ]


def test_query_stream_emits_metadata_tokens_done_and_persists(api_client):
    client, SessionLocal = api_client
    with SessionLocal() as db:
        db.add(Document(filename="a.md", original_name="notes.md", file_type="md", total_pages=2, total_chunks=2))
        sess = ChatSession(title="New conversation")
        db.add(sess)
        db.commit()
        session_id = sess.id

    fake_llm = _FakeStreamLLM(
        events=[
            LLMStreamEvent(type="token", text="Gradient "),
            LLMStreamEvent(type="token", text="descent minimizes "),
            LLMStreamEvent(type="token", text="loss [1]."),
            LLMStreamEvent(type="done", input_tokens=42, output_tokens=11, model="mock-stream"),
        ]
    )

    with (
        patch("app.api.query.hybrid_retrieve", return_value=_sample_chunks()),
        patch("app.api.query.get_llm", return_value=fake_llm),
        patch("app.api.query.rewrite_query", side_effect=lambda q, h: q),
    ):
        resp = client.post(
            "/query/stream",
            json={"query": "What does gradient descent do?", "session_id": session_id},
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)

    assert events[0]["type"] == "metadata"
    assert events[0]["rewritten_query"] == "What does gradient descent do?"
    assert events[0]["session_id"] == session_id
    assert len(events[0]["citations"]) == 2  # candidate citations

    token_events = [e for e in events if e["type"] == "token"]
    assert [e["text"] for e in token_events] == ["Gradient ", "descent minimizes ", "loss [1]."]

    done = events[-1]
    assert done["type"] == "done"
    assert done["input_tokens"] == 42
    assert done["output_tokens"] == 11
    assert done["model"] == "mock-stream"
    assert done["is_refusal"] is False
    assert done["cache_hit"] is False
    assert len(done["citations"]) == 1
    assert done["citations"][0]["label"] == 1
    assert done["citations"][0]["chunk_id"] == 101
    assert done["latency_ms"] >= 0

    # Verify DB persistence of citations and auto-title
    with SessionLocal() as db:
        sess = db.get(ChatSession, session_id)
        assert sess is not None
        assert sess.title == "What does gradient descent do?"
        msgs = db.query(ChatMessage).filter_by(session_id=session_id).order_by(ChatMessage.id).all()
        assert len(msgs) == 2
        assert msgs[0].role == "user"
        assert msgs[1].role == "assistant"
        assert msgs[1].content == "Gradient descent minimizes loss [1]."
        stored_cits = json.loads(msgs[1].citations_json or "[]")
        assert len(stored_cits) == 1
        assert stored_cits[0]["doc_name"] == "notes.md"


def test_query_stream_emits_error_event_on_llm_failure(api_client):
    client, SessionLocal = api_client
    with SessionLocal() as db:
        sess = ChatSession(title="New conversation")
        db.add(sess)
        db.commit()
        session_id = sess.id

    fake_llm = _FakeStreamLLM(
        events=[LLMStreamEvent(type="token", text="Partial ")],
        error=RuntimeError("Upstream LLM failed"),
    )

    with (
        patch("app.api.query.hybrid_retrieve", return_value=_sample_chunks()),
        patch("app.api.query.get_llm", return_value=fake_llm),
        patch("app.api.query.rewrite_query", side_effect=lambda q, h: q),
    ):
        resp = client.post(
            "/query/stream",
            json={"query": "Trigger error", "session_id": session_id},
        )

    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert events[0]["type"] == "metadata"
    assert events[1] == {"type": "token", "text": "Partial "}
    assert events[2] == {"type": "error", "message": "Upstream LLM failed"}

    # Failed stream should not persist messages or overwrite title
    with SessionLocal() as db:
        sess = db.get(ChatSession, session_id)
        assert sess is not None
        assert sess.title == "New conversation"
        assert db.query(ChatMessage).filter_by(session_id=session_id).count() == 0


def test_query_stream_stops_on_client_disconnect(api_client):
    client, SessionLocal = api_client
    with SessionLocal() as db:
        sess = ChatSession(title="New conversation")
        db.add(sess)
        db.commit()
        session_id = sess.id

    fake_llm = _FakeStreamLLM(
        events=[
            LLMStreamEvent(type="token", text="One "),
            LLMStreamEvent(type="token", text="Two "),
            LLMStreamEvent(type="done", input_tokens=5, output_tokens=5, model="mock"),
        ]
    )

    with (
        patch("app.api.query.hybrid_retrieve", return_value=_sample_chunks()),
        patch("app.api.query.get_llm", return_value=fake_llm),
        patch("app.api.query.rewrite_query", side_effect=lambda q, h: q),
        patch("starlette.requests.Request.is_disconnected", return_value=True),
    ):
        resp = client.post(
            "/query/stream",
            json={"query": "Stop early", "session_id": session_id},
        )

    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert [e["type"] for e in events] == ["metadata"]

    with SessionLocal() as db:
        assert db.query(ChatMessage).filter_by(session_id=session_id).count() == 0


def test_anthropic_stream_wrapper_yields_tokens_and_usage(monkeypatch):
    fake_anthropic = types.ModuleType("anthropic")
    fake_anthropic.APIError = type("APIError", (Exception,), {})
    fake_anthropic.APITimeoutError = type("APITimeoutError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic)

    final_msg = MagicMock()
    final_msg.usage.input_tokens = 15
    final_msg.usage.output_tokens = 7
    final_msg.model = "claude-test"

    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__enter__.return_value.text_stream = iter(["Hello", " ", "world"])
    mock_stream_ctx.__enter__.return_value.get_final_message.return_value = final_msg

    llm = AnthropicLLM.__new__(AnthropicLLM)
    llm._client = MagicMock()
    llm._client.messages.stream.return_value = mock_stream_ctx
    llm._model = "claude-test"

    events = list(llm.stream("sys", "usr"))
    assert [e.text for e in events if e.type == "token"] == ["Hello", " ", "world"]
    assert events[-1] == LLMStreamEvent(
        type="done",
        input_tokens=15,
        output_tokens=7,
        model="claude-test",
    )


def test_openai_stream_wrapper_yields_tokens_and_usage(monkeypatch):
    fake_openai = types.ModuleType("openai")
    fake_openai.APIError = type("APIError", (Exception,), {})
    fake_openai.APITimeoutError = type("APITimeoutError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    c1 = MagicMock()
    c1.model = "gpt-test"
    c1.choices = [MagicMock(delta=MagicMock(content="Hi"))]
    c1.usage = None

    c2 = MagicMock()
    c2.model = "gpt-test"
    c2.choices = [MagicMock(delta=MagicMock(content=" there"))]
    c2.usage = None

    c3 = MagicMock()
    c3.model = "gpt-test"
    c3.choices = []
    c3.usage = MagicMock(prompt_tokens=21, completion_tokens=9)

    llm = OpenAILLM.__new__(OpenAILLM)
    llm._client = MagicMock()
    llm._client.chat.completions.create.return_value = iter([c1, c2, c3])
    llm._model = "gpt-test"

    events = list(llm.stream("sys", "usr"))
    assert [e.text for e in events if e.type == "token"] == ["Hi", " there"]
    assert events[-1] == LLMStreamEvent(
        type="done",
        input_tokens=21,
        output_tokens=9,
        model="gpt-test",
    )


def test_cors_default_origin(monkeypatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    assert Settings(_env_file=None).cors_origins == ["http://localhost:5173"]
