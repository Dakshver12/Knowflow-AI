"""Text extraction from PDF, TXT, and MD files.

Each extractor returns a list of PageContent objects — one per page — so that
page numbers are preserved all the way through to citations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True, slots=True)
class PageContent:
    """Text content of a single page (1-indexed)."""

    page: int
    text: str


class ExtractionError(Exception):
    """Raised when a file cannot be parsed."""


def extract(file_path: Path) -> list[PageContent]:
    """Dispatch to the right extractor based on file extension.

    Returns a non-empty list of PageContent objects.
    Raises ExtractionError for unsupported types, corrupt files, or empty docs.
    """
    pages, _empty_pages = extract_with_meta(file_path)
    return pages


def extract_with_meta(file_path: Path) -> tuple[list[PageContent], int]:
    """Extract pages and also return the count of pages with no selectable text.

    For PDFs, non-zero empty pages often indicate scanned images or cover slides.
    """
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".pdf":
        pages, empty_pages = _extract_pdf_with_meta(file_path)
    else:
        pages = _extract_text(file_path)
        empty_pages = 0

    if not pages:
        if suffix == ".pdf" and empty_pages > 0:
            raise ExtractionError(
                f"No selectable text found across {empty_pages} page(s) in '{file_path.name}'. "
                "This PDF may be scanned/image-only (OCR is not supported yet)."
            )
        raise ExtractionError(f"No text content found in '{file_path.name}'.")

    return pages, empty_pages


def _extract_pdf_with_meta(file_path: Path) -> tuple[list[PageContent], int]:
    """Extract text page-by-page from a PDF using PyMuPDF."""
    try:
        import pymupdf as fitz  # type: ignore[import]
    except ImportError:
        try:
            import fitz  # type: ignore[import]
        except ImportError as e:
            raise ExtractionError("PyMuPDF is not installed. Run: pip install pymupdf") from e

    pages: list[PageContent] = []
    empty_pages = 0
    try:
        doc = fitz.open(str(file_path))
    except Exception as e:
        raise ExtractionError(f"Could not open PDF '{file_path.name}': {e}") from e

    with doc:
        if doc.page_count == 0:
            raise ExtractionError(f"PDF '{file_path.name}' has no pages.")

        for page_num in range(doc.page_count):
            try:
                page = doc[page_num]
                text = page.get_text("text")  # plain text extraction
            except Exception as e:  # noqa: BLE001
                logger.warning("Skipping page %d of '%s': %s", page_num + 1, file_path.name, e)
                empty_pages += 1
                continue

            text = text.strip()
            if text:
                pages.append(PageContent(page=page_num + 1, text=text))
            else:
                empty_pages += 1

    return pages, empty_pages


def _extract_text(file_path: Path) -> list[PageContent]:
    """Extract text from a TXT or MD file.

    Plain-text files don't have real pages, so we split on form-feed characters
    (\\f) if present, otherwise treat the whole file as page 1.
    """
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise ExtractionError(f"Could not read file '{file_path.name}': {e}") from e

    if not raw.strip():
        return []

    # Split on form-feed (\f) for documents that use it as a page separator
    raw_pages = raw.split("\f")
    pages: list[PageContent] = []
    for i, page_text in enumerate(raw_pages, start=1):
        stripped = page_text.strip()
        if stripped:
            pages.append(PageContent(page=i, text=stripped))

    return pages
