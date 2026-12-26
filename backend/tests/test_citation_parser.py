"""Tests for citation parsing and refusal detection."""

from __future__ import annotations

import pytest

from app.generation.citation_parser import Citation, is_refusal, parse_citations
from app.retrieval.retriever import RetrievedChunk


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def make_chunk(
    n: int,
    doc_name: str = "doc.pdf",
    page: int = 1,
    text: str = "Some chunk text.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=n,
        doc_id=1,
        doc_name=doc_name,
        page=page,
        chunk_index=n - 1,
        text=text,
        score=0.9,
    )


# ------------------------------------------------------------------ #
# parse_citations
# ------------------------------------------------------------------ #

def test_single_citation_parsed():
    chunks = [make_chunk(1)]
    answer = "The answer is found in [1]."
    citations = parse_citations(answer, chunks)
    assert len(citations) == 1
    assert citations[0].label == 1
    assert citations[0].chunk_id == 1


def test_multiple_distinct_citations():
    chunks = [make_chunk(1), make_chunk(2), make_chunk(3)]
    answer = "First point [1]. Second point [2]. Third [3]."
    citations = parse_citations(answer, chunks)
    assert len(citations) == 3
    labels = [c.label for c in citations]
    assert labels == [1, 2, 3]


def test_duplicate_citations_are_deduplicated():
    chunks = [make_chunk(1), make_chunk(2)]
    answer = "This is true [1][1] and also [2] supports it [1]."
    citations = parse_citations(answer, chunks)
    labels = [c.label for c in citations]
    assert labels.count(1) == 1
    assert labels.count(2) == 1
    assert len(citations) == 2


def test_citation_order_is_first_appearance():
    chunks = [make_chunk(1), make_chunk(2), make_chunk(3)]
    answer = "See [3], then [1], and also [2]."
    citations = parse_citations(answer, chunks)
    assert [c.label for c in citations] == [3, 1, 2]


def test_out_of_range_citation_is_skipped():
    chunks = [make_chunk(1)]
    answer = "See [1] and also [5]."  # [5] out of range
    citations = parse_citations(answer, chunks)
    assert len(citations) == 1
    assert citations[0].label == 1


def test_no_citations_returns_empty_list():
    chunks = [make_chunk(1), make_chunk(2)]
    answer = "There are no citation labels in this answer."
    citations = parse_citations(answer, chunks)
    assert citations == []


def test_citation_resolves_correct_doc_name_and_page():
    chunks = [
        make_chunk(1, doc_name="physics.pdf", page=3),
        make_chunk(2, doc_name="chemistry.pdf", page=7),
    ]
    answer = "Physics fact [1]. Chemistry fact [2]."
    citations = parse_citations(answer, chunks)
    assert citations[0].doc_name == "physics.pdf"
    assert citations[0].page == 3
    assert citations[1].doc_name == "chemistry.pdf"
    assert citations[1].page == 7


def test_snippet_truncated_to_300_chars():
    long_text = "X" * 500
    chunks = [make_chunk(1, text=long_text)]
    answer = "See [1]."
    citations = parse_citations(answer, chunks)
    assert len(citations[0].snippet) == 300


def test_snippet_short_text_not_truncated():
    short_text = "Short text."
    chunks = [make_chunk(1, text=short_text)]
    answer = "See [1]."
    citations = parse_citations(answer, chunks)
    assert citations[0].snippet == short_text


def test_empty_chunks_list_with_citation_returns_empty():
    answer = "See [1]."
    citations = parse_citations(answer, [])
    assert citations == []


def test_citation_zero_is_skipped():
    """[0] is not a valid 1-indexed label — should be skipped."""
    chunks = [make_chunk(1)]
    answer = "See [0] and [1]."
    citations = parse_citations(answer, chunks)
    assert all(c.label != 0 for c in citations)
    assert len(citations) == 1


def test_multi_digit_citation():
    chunks = [make_chunk(i) for i in range(1, 11)]  # chunks 1-10
    answer = "See [10]."
    citations = parse_citations(answer, chunks)
    assert len(citations) == 1
    assert citations[0].label == 10
    assert citations[0].chunk_id == 10


# ------------------------------------------------------------------ #
# is_refusal
# ------------------------------------------------------------------ #

def test_is_refusal_canonical_phrase():
    assert is_refusal("I can't find this in your documents.") is True


def test_is_refusal_case_insensitive():
    assert is_refusal("I CAN'T FIND THIS IN YOUR DOCUMENTS.") is True


def test_is_refusal_false_for_normal_answer():
    assert is_refusal("The capital of France is Paris [1].") is False


def test_is_refusal_false_for_empty_string():
    assert is_refusal("") is False


def test_is_refusal_partial_phrase_does_not_match():
    # Should only match the full canonical phrase
    assert is_refusal("I can't find") is False
