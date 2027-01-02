"""Tests for the session list: hidden empties, correct UTC timestamps, activity ordering, titles."""

from __future__ import annotations

import datetime

from app.api.query import _auto_title_from_query, _persist_turn
from app.db.models import ChatSession

from .test_streaming import api_client  # noqa: F401


def _new_session(SessionLocal, title: str = "New conversation") -> int:
    with SessionLocal() as db:
        sess = ChatSession(title=title)
        db.add(sess)
        db.commit()
        return sess.id


def _add_turn(SessionLocal, session_id: int, question: str = "What is X?") -> None:
    with SessionLocal() as db:
        _persist_turn(
            db=db, session_id=session_id, user_query=question, standalone_query=question,
            answer="X is Y.", citations=[], input_tokens=1, output_tokens=1, latency_ms=1,
        )


def test_empty_sessions_are_hidden_from_the_list(api_client):  # noqa: F811
    client, SessionLocal = api_client
    empty = _new_session(SessionLocal)
    used = _new_session(SessionLocal)
    _add_turn(SessionLocal, used)

    ids = [s["id"] for s in client.get("/sessions").json()]
    assert ids == [used]
    assert empty not in ids
    # ...but an empty session is still reachable directly (e.g. an open tab)
    assert client.get(f"/sessions/{empty}").status_code == 200


def test_updated_at_is_reported_as_utc_with_timezone(api_client):  # noqa: F811
    client, SessionLocal = api_client
    sid = _new_session(SessionLocal)
    _add_turn(SessionLocal, sid)

    raw = client.get("/sessions").json()[0]["updated_at"]
    parsed = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == datetime.timedelta(0)
    # Recent: within a minute of now, not shifted by a timezone offset
    assert abs(datetime.datetime.now(datetime.timezone.utc) - parsed) < datetime.timedelta(minutes=1)


def test_new_messages_move_a_conversation_to_the_top(api_client):  # noqa: F811
    client, SessionLocal = api_client
    first = _new_session(SessionLocal)
    _add_turn(SessionLocal, first, "Older question")
    second = _new_session(SessionLocal)
    _add_turn(SessionLocal, second, "Newer question")
    assert [s["id"] for s in client.get("/sessions").json()] == [second, first]

    _add_turn(SessionLocal, first, "Follow-up in the older chat")
    assert [s["id"] for s in client.get("/sessions").json()] == [first, second]


def test_title_is_short_and_does_not_end_on_a_dangling_word():
    q = "List any important conclusions or recommendations."
    title = _auto_title_from_query(q)
    assert title == "List any important conclusions…"
    assert len(title) <= 49


def test_short_questions_keep_their_exact_text():
    assert _auto_title_from_query("What does gradient descent do?") == "What does gradient descent do?"


def test_title_from_a_long_unbroken_string_is_still_bounded():
    title = _auto_title_from_query("x" * 200)
    assert len(title) <= 48
    assert title.endswith("…")
