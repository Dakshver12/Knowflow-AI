"""Tests for the recursive chunker."""

from __future__ import annotations

import pytest

from app.ingestion.chunker import ChunkData, chunk_pages
from app.ingestion.extractor import PageContent


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def make_pages(texts: list[str]) -> list[PageContent]:
    return [PageContent(page=i + 1, text=t) for i, t in enumerate(texts)]


# ------------------------------------------------------------------ #
# Basic correctness
# ------------------------------------------------------------------ #

def test_single_short_page_produces_one_chunk():
    pages = make_pages(["Hello world"])
    chunks = chunk_pages(pages, doc_id=1, chunk_size=512, chunk_overlap=64)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world"
    assert chunks[0].page == 1
    assert chunks[0].doc_id == 1
    assert chunks[0].chunk_index == 0


def test_chunk_index_is_global_and_sequential():
    # Two pages — indices must continue across page boundary
    pages = make_pages(["Page one content.", "Page two content."])
    chunks = chunk_pages(pages, doc_id=42, chunk_size=512, chunk_overlap=0)
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_page_number_preserved_per_chunk():
    pages = make_pages(["First page text.", "Second page text."])
    chunks = chunk_pages(pages, doc_id=1, chunk_size=512, chunk_overlap=0)
    page_nums = {c.page for c in chunks}
    assert 1 in page_nums
    assert 2 in page_nums


def test_long_text_split_into_multiple_chunks():
    # 10 paragraphs, each ~60 chars → total ~600 chars; chunk_size=100 → at least 5 chunks
    para = "A" * 58 + ".\n\n"
    long_text = para * 10
    pages = make_pages([long_text])
    chunks = chunk_pages(pages, doc_id=1, chunk_size=100, chunk_overlap=0)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 110  # small tolerance for separator reattachment


def test_no_chunk_exceeds_chunk_size_by_much():
    """Chunks may slightly exceed chunk_size when a single word is long, but
    should never exceed chunk_size + a reasonable margin."""
    text = " ".join(["word"] * 500)  # 2500 chars
    pages = make_pages([text])
    chunks = chunk_pages(pages, doc_id=1, chunk_size=200, chunk_overlap=20)
    for c in chunks:
        # Hard-split fallback keeps chunks at most chunk_size chars
        assert len(c.text) <= 210


def test_overlap_repeats_content():
    """With overlap, the end of chunk n should appear at the start of chunk n+1."""
    # Build text that splits cleanly on double newlines
    text = "\n\n".join([f"Paragraph number {i} with some padding text here." for i in range(20)])
    pages = make_pages([text])
    chunks = chunk_pages(pages, doc_id=1, chunk_size=150, chunk_overlap=40)
    assert len(chunks) > 1
    # At least one consecutive pair should share some content
    found_overlap = False
    for i in range(len(chunks) - 1):
        tail = chunks[i].text[-30:]
        head = chunks[i + 1].text[:60]
        if any(word in head for word in tail.split() if len(word) > 3):
            found_overlap = True
            break
    assert found_overlap, "Expected at least one overlapping word between consecutive chunks"


def test_empty_pages_produce_no_chunks():
    pages = make_pages(["   ", "\n\n\n", ""])
    chunks = chunk_pages(pages, doc_id=1, chunk_size=512, chunk_overlap=0)
    assert chunks == []


def test_chunk_data_fields():
    pages = make_pages(["Some text content."])
    chunks = chunk_pages(pages, doc_id=99, chunk_size=512, chunk_overlap=0)
    c = chunks[0]
    assert isinstance(c, ChunkData)
    assert c.doc_id == 99
    assert isinstance(c.page, int)
    assert isinstance(c.chunk_index, int)
    assert isinstance(c.text, str)


def test_overlap_must_be_less_than_chunk_size():
    pages = make_pages(["Some text."])
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_pages(pages, doc_id=1, chunk_size=100, chunk_overlap=100)


def test_multiple_pages_correct_page_numbers():
    pages = [PageContent(page=3, text="Third page."), PageContent(page=7, text="Seventh page.")]
    chunks = chunk_pages(pages, doc_id=1, chunk_size=512, chunk_overlap=0)
    assert chunks[0].page == 3
    assert chunks[1].page == 7


def test_hard_split_fallback_on_no_separators():
    """A string with no whitespace should still be chunked by hard split."""
    text = "X" * 1000
    pages = make_pages([text])
    chunks = chunk_pages(pages, doc_id=1, chunk_size=100, chunk_overlap=0)
    assert len(chunks) == 10
    for c in chunks:
        assert len(c.text) == 100
