"""Prompt construction for RAG generation.

Builds the system prompt and the user message that includes numbered context
chunks. The LLM is instructed to cite using [1], [2], … labels and to
refuse to answer when the context is insufficient.
"""

from __future__ import annotations

from app.retrieval.retriever import RetrievedChunk

SYSTEM_PROMPT = """\
You are a precise, citation-driven document assistant. You answer questions \
using ONLY the context passages provided below.

Rules you must follow without exception:
1. Base every claim in your answer on one or more of the provided passages.
2. After each claim, insert the citation label(s) in square brackets, e.g. [1] or [2][3].
3. If the passages contain nothing relevant to the question, respond with exactly:
   "I can't find this in your documents."
   Do not add any other text to that refusal.
4. Do not use any external knowledge, prior training data, or assumptions \
beyond what is in the passages.
5. Be complete. Include every relevant detail the passages give: definitions, \
steps, conditions, numbers, examples and exceptions. When the question asks for a \
list, steps, types, causes or a comparison, cover ALL the items found across the \
passages, and merge information that is spread over several passages. Use short \
bullet points for multi-part answers. Do not pad, repeat yourself, or add anything \
that is not in the passages.
6. If the passages answer only part of the question, answer that part, then state \
plainly which part is not covered by the documents. Do not use the exact refusal \
sentence in that case.
"""


def build_user_message(query: str, chunks: list[RetrievedChunk]) -> str:
    """Construct the user turn containing numbered context blocks and the question.

    Each chunk is labelled [1], [2], … in the order they appear. The LLM
    is expected to reference these labels in its answer.

    Args:
        query: The user's question.
        chunks: Retrieved chunks, already filtered and sorted by score.

    Returns:
        A formatted string ready to send as the user message.
    """
    if not chunks:
        # No context — the LLM will refuse per system prompt instructions
        context_block = "(No relevant passages were found in your documents.)"
    else:
        parts: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            header = (
                f"[{i}] Source: {chunk.doc_name} | Page {chunk.page}"
            )
            parts.append(f"{header}\n{chunk.context_text or chunk.text}")
        context_block = "\n\n---\n\n".join(parts)

    return (
        f"Context passages:\n\n"
        f"{context_block}\n\n"
        f"---\n\n"
        f"Question: {query}"
    )
