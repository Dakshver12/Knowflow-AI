"""Conversation-aware query rewriter.

When a user asks a follow-up question like "What about chapter 3?" the
retriever needs a self-contained query to find the right chunks. This
module rewrites ambiguous follow-ups into standalone queries by giving
the LLM recent conversation history as context.

For the first message in a session (no history) or already-standalone
queries, the original query is returned unchanged to avoid unnecessary
API calls.
"""

from __future__ import annotations

import logging

from app.core.settings import settings
from app.generation.llm import get_llm

logger = logging.getLogger(__name__)

_REWRITE_SYSTEM = """\
You are a query reformulation assistant. Your only job is to rewrite a \
follow-up question into a fully self-contained search query that can be \
understood without reading the conversation history.

Rules:
- Output ONLY the rewritten query — no preamble, no explanation, no quotes.
- If the question is already self-contained, return it verbatim.
- Preserve the user's intent exactly; do not add new questions.
- Keep the rewritten query concise (≤ 60 words).
"""


def _build_history_text(history: list[dict[str, str]]) -> str:
    """Format recent messages as a readable transcript."""
    lines: list[str] = []
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def rewrite_query(
    query: str,
    history: list[dict[str, str]],
) -> str:
    """Rewrite query into a standalone form using recent history.

    Args:
        query: The latest user question.
        history: Recent messages as [{"role": "user"|"assistant", "content": str}].
                 Should already be capped to settings.session_max_history entries.

    Returns:
        A standalone query string. Falls back to the original query on any error.
    """
    if not history:
        # No context to resolve — return as-is
        return query

    history_text = _build_history_text(history)
    user_message = (
        f"Conversation so far:\n{history_text}\n\n"
        f"Follow-up question: {query}\n\n"
        f"Rewritten standalone query:"
    )

    try:
        llm = get_llm()
        response = llm.complete(system=_REWRITE_SYSTEM, user=user_message)
        rewritten = response.text.strip()
        if not rewritten:
            return query
        logger.debug("Query rewritten: %r → %r", query, rewritten)
        return rewritten
    except Exception as e:  # noqa: BLE001
        # Rewriting is best-effort — fall back to original on any failure
        logger.warning("Query rewriting failed (%s), using original query", e)
        return query
