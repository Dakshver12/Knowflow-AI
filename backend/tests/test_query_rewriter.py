"""Tests for the query rewriter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.generation.query_rewriter import rewrite_query


# ------------------------------------------------------------------ #
# No-op when no history
# ------------------------------------------------------------------ #

def test_no_history_returns_original():
    result = rewrite_query("What is photosynthesis?", history=[])
    assert result == "What is photosynthesis?"


def test_empty_history_does_not_call_llm():
    with patch("app.generation.query_rewriter.get_llm") as mock_get_llm:
        rewrite_query("standalone query", history=[])
        mock_get_llm.assert_not_called()


# ------------------------------------------------------------------ #
# LLM rewriting
# ------------------------------------------------------------------ #

def test_with_history_calls_llm():
    history = [{"role": "user", "content": "Tell me about Newton."}]
    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(text="What are Newton's laws of motion?")

    with patch("app.generation.query_rewriter.get_llm", return_value=mock_llm):
        result = rewrite_query("What are his laws?", history=history)

    mock_llm.complete.assert_called_once()
    assert result == "What are Newton's laws of motion?"


def test_rewritten_query_returned():
    history = [
        {"role": "user", "content": "Who invented the telephone?"},
        {"role": "assistant", "content": "Alexander Graham Bell invented the telephone [1]."},
    ]
    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(text="When did Alexander Graham Bell invent the telephone?")

    with patch("app.generation.query_rewriter.get_llm", return_value=mock_llm):
        result = rewrite_query("When did he do it?", history=history)

    assert "Bell" in result or "telephone" in result.lower()


def test_llm_error_falls_back_to_original():
    history = [{"role": "user", "content": "Some context."}]
    mock_llm = MagicMock()
    mock_llm.complete.side_effect = RuntimeError("API down")

    with patch("app.generation.query_rewriter.get_llm", return_value=mock_llm):
        result = rewrite_query("What about it?", history=history)

    # Must fall back gracefully
    assert result == "What about it?"


def test_llm_empty_response_falls_back_to_original():
    history = [{"role": "user", "content": "Some context."}]
    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(text="   ")  # whitespace only

    with patch("app.generation.query_rewriter.get_llm", return_value=mock_llm):
        result = rewrite_query("Original query?", history=history)

    assert result == "Original query?"


def test_history_text_includes_all_turns():
    """The user message sent to the LLM must include all history turns."""
    history = [
        {"role": "user", "content": "Tell me about Mars."},
        {"role": "assistant", "content": "Mars is the fourth planet."},
        {"role": "user", "content": "What about its moons?"},
    ]
    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(text="What are the moons of Mars?")

    with patch("app.generation.query_rewriter.get_llm", return_value=mock_llm):
        rewrite_query("How many are there?", history=history)

    call_args = mock_llm.complete.call_args
    user_msg = call_args[1].get("user") or call_args[0][1]
    # All history content should appear in the prompt
    assert "Mars" in user_msg
    assert "moons" in user_msg.lower()


def test_timeout_error_falls_back_to_original():
    history = [{"role": "user", "content": "Some context."}]
    mock_llm = MagicMock()
    mock_llm.complete.side_effect = TimeoutError("Timeout")

    with patch("app.generation.query_rewriter.get_llm", return_value=mock_llm):
        result = rewrite_query("Follow-up?", history=history)

    assert result == "Follow-up?"
