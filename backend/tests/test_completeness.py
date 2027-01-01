"""Tests for answer-completeness improvements:

* small-to-big context expansion
* truncation (output-token limit) detection and cache bypass
* completeness-oriented prompt
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import sys
import types

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.cache import query_cache
from app.db.models import Base, Chunk, Document
from app.generation.llm import AnthropicLLM, LLMResponse, LLMStreamEvent, OpenAILLM
from app.generation.prompt import SYSTEM_PROMPT, build_user_message
from app.retrieval.context_expansion import expand_context, join_with_overlap
from app.retrieval.retriever import RetrievedChunk

from .test_streaming import _FakeStreamLLM, _parse_sse, _sample_chunks, api_client  # noqa: F401


# ------------------------------------------------------------------ #
# join_with_overlap
# ------------------------------------------------------------------ #

def test_join_trims_shared_overlap():
    a = "The mitochondria produce ATP through cellular respiration in the cell."
    b = "through cellular respiration in the cell. They also regulate calcium."
    joined = join_with_overlap(a, b, 200)
    assert joined == (
        "The mitochondria produce ATP through cellular respiration in the cell. "
        "They also regulate calcium."
    ) or joined.count("through cellular respiration") == 1


def test_join_falls_back_to_newline_without_overlap():
    assert join_with_overlap("first page text", "second page text", 200) == (
        "first page text\nsecond page text"
    )


# ------------------------------------------------------------------ #
# expand_context
# ------------------------------------------------------------------ #

TEXTS = [
    "Chunk zero is the introduction to the topic of photosynthesis in plants.",
    "Chunk one defines photosynthesis as light energy converted to chemical energy.",
    "Chunk two lists the three stages: light reactions, electron transport, Calvin cycle.",
    "Chunk three explains the Calvin cycle fixes carbon dioxide into sugars.",
    "Chunk four covers limiting factors such as light intensity and temperature.",
]


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    with Session() as session:
        for doc_no in (1, 2):
            session.add(
                Document(
                    filename=f"d{doc_no}.md", original_name=f"d{doc_no}.md", file_type="md",
                    total_pages=1, total_chunks=len(TEXTS),
                )
            )
        session.flush()
        for doc_id in (1, 2):
            for i, t in enumerate(TEXTS):
                session.add(Chunk(doc_id=doc_id, page=1 + i // 3, chunk_index=i, text=f"[d{doc_id}] {t}"))
        session.commit()
        yield session
    engine.dispose()


def _rc(doc_id: int, idx: int, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=doc_id * 100 + idx,
        doc_id=doc_id,
        doc_name=f"d{doc_id}.md",
        page=1 + idx // 3,
        chunk_index=idx,
        text=f"[d{doc_id}] {TEXTS[idx]}",
        score=score,
    )


def test_expansion_adds_neighbours_in_order_and_keeps_anchor(db):
    out = expand_context([_rc(1, 2)], db, window=1, max_chars=10_000)
    c = out[0]
    assert c.chunk_id == 102 and c.page == 1 and c.text == f"[d1] {TEXTS[2]}"  # anchor intact
    assert c.context_text is not None
    pos = [c.context_text.index(f"[d1] {TEXTS[i]}") for i in (1, 2, 3)]
    assert pos == sorted(pos)
    assert TEXTS[0] not in c.context_text and TEXTS[4] not in c.context_text


def test_window_zero_is_a_noop(db):
    chunks = [_rc(1, 2)]
    assert expand_context(chunks, db, window=0) is chunks


def test_expansion_never_crosses_documents(db):
    c = expand_context([_rc(2, 1)], db, window=1, max_chars=10_000)[0]
    assert "[d1]" not in c.context_text


def test_adjacent_anchors_do_not_duplicate_text(db):
    out = expand_context([_rc(1, 2), _rc(1, 3)], db, window=1, max_chars=10_000)
    combined = "\n".join((c.context_text or c.text) for c in out)
    for i in range(1, 5):  # chunk 4 (neighbour of the second anchor) must not be lost
        assert combined.count(TEXTS[i]) == 1, f"chunk {i} sent {combined.count(TEXTS[i])}x"
    assert [c.chunk_id for c in out] == [102, 103]  # order and ids preserved
    assert "already included in passage [1]" in out[1].context_text


def test_best_ranked_anchor_owns_the_merged_passage(db):
    # Rank 0 is chunk 3, rank 1 is chunk 2: the higher-ranked one (label [1]) owns it.
    out = expand_context([_rc(1, 3), _rc(1, 2)], db, window=1, max_chars=10_000)
    assert TEXTS[1] in out[0].context_text and TEXTS[4] in out[0].context_text
    assert "already included in passage [1]" in out[1].context_text


def test_distant_anchors_are_expanded_separately(db):
    out = expand_context([_rc(1, 0), _rc(1, 4)], db, window=1, max_chars=10_000)
    assert TEXTS[1] in out[0].context_text and TEXTS[3] not in out[0].context_text
    assert TEXTS[3] in out[1].context_text and TEXTS[1] not in out[1].context_text


def test_budget_falls_back_to_anchor_text(db):
    out = expand_context([_rc(1, 2)], db, window=1, max_chars=10)
    assert out[0].context_text is None  # too big to expand, still returned


def test_anchor_missing_from_db_is_still_returned(db):
    ghost = RetrievedChunk(999, 1, "d1.md", 1, 42, "ghost text", 0.5)
    out = expand_context([ghost], db, window=1, max_chars=10_000)
    assert out[0].text == "ghost text"


# ------------------------------------------------------------------ #
# Prompt
# ------------------------------------------------------------------ #

def test_prompt_uses_expanded_context_but_labels_stay_per_anchor():
    a = RetrievedChunk(1, 1, "a.md", 1, 0, "anchor A", 0.9, context_text="anchor A plus neighbours")
    b = RetrievedChunk(2, 1, "a.md", 2, 5, "anchor B", 0.8)
    msg = build_user_message("q?", [a, b])
    assert "[1] Source: a.md | Page 1\nanchor A plus neighbours" in msg
    assert "[2] Source: a.md | Page 2\nanchor B" in msg


def test_system_prompt_asks_for_complete_answers_not_concise_ones():
    assert "concise" not in SYSTEM_PROMPT.lower()
    assert "Be complete" in SYSTEM_PROMPT
    assert "which part is not covered" in SYSTEM_PROMPT
    assert "I can't find this in your documents." in SYSTEM_PROMPT  # refusal still defined


# ------------------------------------------------------------------ #
# Truncation detection in LLM wrappers
# ------------------------------------------------------------------ #

@pytest.fixture(autouse=True)
def _fake_llm_sdk_modules(monkeypatch):
    """The wrappers import openai/anthropic lazily; provide stand-ins so tests need no install."""
    for mod_name in ("openai", "anthropic"):
        fake = types.ModuleType(mod_name)
        fake.APIError = type("APIError", (Exception,), {})
        fake.APITimeoutError = type("APITimeoutError", (fake.APIError,), {})
        monkeypatch.setitem(sys.modules, mod_name, fake)


def _openai_llm(create):
    llm = OpenAILLM.__new__(OpenAILLM)
    llm._model = "m"
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm


def _oa_response(finish_reason):
    return SimpleNamespace(
        model="m",
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7),
        choices=[SimpleNamespace(message=SimpleNamespace(content="partial"), finish_reason=finish_reason)],
    )


@pytest.mark.parametrize("reason,expected", [("length", True), ("stop", False)])
def test_openai_complete_flags_truncation(reason, expected):
    llm = _openai_llm(lambda **kw: _oa_response(reason))
    assert llm.complete("s", "u").truncated is expected


def test_openai_stream_flags_truncation():
    def create(**kw):
        def chunk(content, finish):
            return SimpleNamespace(
                model="m", usage=None,
                choices=[SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)],
            )
        return iter([chunk("par", None), chunk("tial", "length")])

    events = list(_openai_llm(create).stream("s", "u"))
    assert events[-1].type == "done" and events[-1].truncated is True


def test_anthropic_complete_flags_truncation():
    llm = AnthropicLLM.__new__(AnthropicLLM)
    llm._model = "m"
    resp = SimpleNamespace(
        content=[SimpleNamespace(text="partial")], model="m", stop_reason="max_tokens",
        usage=SimpleNamespace(input_tokens=3, output_tokens=4),
    )
    llm._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: resp))
    assert llm.complete("s", "u").truncated is True
    resp.stop_reason = "end_turn"
    assert llm.complete("s", "u").truncated is False


# ------------------------------------------------------------------ #
# API behaviour: flag is surfaced and truncated answers are never cached
# ------------------------------------------------------------------ #

def _seed_doc(SessionLocal):
    with SessionLocal() as db:
        db.add(Document(filename="a.md", original_name="notes.md", file_type="md", total_pages=2, total_chunks=2))
        db.commit()


class _CountingLLM:
    def __init__(self, response: LLMResponse):
        self.response = response
        self.calls = 0

    def complete(self, system: str, user: str) -> LLMResponse:
        self.calls += 1
        return self.response

    def stream(self, system, user):  # pragma: no cover - not used here
        raise NotImplementedError


def _patches(llm):
    return (
        patch("app.api.query.hybrid_retrieve", return_value=_sample_chunks()),
        patch("app.api.query.get_llm", return_value=llm),
        patch("app.api.query.rewrite_query", side_effect=lambda q, h: q),
    )


def test_query_reports_truncation_and_skips_cache(api_client):  # noqa: F811
    client, SessionLocal = api_client
    _seed_doc(SessionLocal)
    llm = _CountingLLM(LLMResponse(text="Gradient descent [1] is", truncated=True, model="m"))
    p1, p2, p3 = _patches(llm)
    with p1, p2, p3:
        r1 = client.post("/query", json={"query": "Explain gradient descent fully"}).json()
        r2 = client.post("/query", json={"query": "Explain gradient descent fully"}).json()
    assert r1["truncated"] is True and r2["truncated"] is True
    assert r2["cache_hit"] is False and llm.calls == 2  # cut-off answer was not cached


def test_complete_answers_are_still_cached(api_client):  # noqa: F811
    client, SessionLocal = api_client
    _seed_doc(SessionLocal)
    llm = _CountingLLM(LLMResponse(text="Gradient descent minimizes loss [1].", model="m"))
    p1, p2, p3 = _patches(llm)
    with p1, p2, p3:
        r1 = client.post("/query", json={"query": "What is gradient descent?"}).json()
        r2 = client.post("/query", json={"query": "What is gradient descent?"}).json()
    assert r1["truncated"] is False
    assert r2["cache_hit"] is True and llm.calls == 1


def test_stream_done_event_carries_truncated_and_is_not_cached(api_client):  # noqa: F811
    client, SessionLocal = api_client
    _seed_doc(SessionLocal)
    llm = _FakeStreamLLM(
        events=[
            LLMStreamEvent(type="token", text="Gradient descent [1] is"),
            LLMStreamEvent(type="done", input_tokens=5, output_tokens=5, model="m", truncated=True),
        ]
    )
    p1, p2, p3 = _patches(llm)
    with p1, p2, p3:
        done = _parse_sse(client.post("/query/stream", json={"query": "Explain it fully"}).text)[-1]
    assert done["type"] == "done" and done["truncated"] is True
    assert query_cache.get("Explain it fully", [1]) is None
