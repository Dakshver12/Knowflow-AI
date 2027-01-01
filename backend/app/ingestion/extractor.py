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


def _format_table_markdown(rows: list[list[str | None]]) -> str | None:
    """Convert raw extracted table rows into a clean GFM Markdown table.

    Drops all-empty spacer columns (common with merged borders in PDFs) and
    returns ``None`` for single-column layout boxes or degenerate tables so
    plain text extraction handles them instead.
    """
    if not rows:
        return None

    cleaned_rows: list[list[str]] = []
    max_cols = 0
    for row in rows:
        if not row:
            continue
        cleaned = [" ".join((cell or "").split()).replace("|", r"\|") for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)
            max_cols = max(max_cols, len(cleaned))

    if len(cleaned_rows) < 2 or max_cols < 2:
        return None

    for row in cleaned_rows:
        if len(row) < max_cols:
            row.extend([""] * (max_cols - len(row)))

    keep_cols = [
        col for col in range(max_cols) if any(row[col] for row in cleaned_rows)
    ]
    if len(keep_cols) < 2:
        return None

    compact = [[row[col] for col in keep_cols] for row in cleaned_rows]

    # PyMuPDF sometimes pads merged header and body rows with empty cells at
    # different positions. When every row has the same non-empty cell count,
    # strip the staggered padding so columns align cleanly.
    non_empty_rows = [[cell for cell in row if cell] for row in compact]
    row_widths = {len(row) for row in non_empty_rows}
    if len(row_widths) == 1 and next(iter(row_widths)) >= 2:
        compact = non_empty_rows

    header = compact[0]
    separator = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in compact[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _block_inside_bbox(
    block_bbox: tuple[float, float, float, float],
    table_bbox: tuple[float, float, float, float],
    margin: float = 2.0,
) -> bool:
    """Return True if the centre of ``block_bbox`` lies inside ``table_bbox``."""
    cx = (block_bbox[0] + block_bbox[2]) / 2.0
    cy = (block_bbox[1] + block_bbox[3]) / 2.0
    return (
        table_bbox[0] - margin <= cx <= table_bbox[2] + margin
        and table_bbox[1] - margin <= cy <= table_bbox[3] + margin
    )


def _extract_page_text(page) -> str:
    """Extract a PDF page, converting multi-column tables into Markdown."""
    if not hasattr(page, "find_tables"):
        return page.get_text("text")

    # Fast path: pages without vector lines/rects rarely contain bordered tables.
    try:
        if not page.get_drawings():
            return page.get_text("text")
    except Exception:  # noqa: BLE001
        pass

    kept_tables: list[tuple[tuple[float, float, float, float], str]] = []
    try:
        found = page.find_tables()
        for table in getattr(found, "tables", ()):
            md = _format_table_markdown(table.extract())
            if md is not None:
                kept_tables.append((tuple(table.bbox), md))
    except Exception as e:  # noqa: BLE001
        logger.debug("Table detection skipped on page: %s", e)
        return page.get_text("text")

    if not kept_tables:
        return page.get_text("text")

    items: list[tuple[float, float, str]] = []
    for bbox, md in kept_tables:
        items.append((bbox[1], bbox[0], md))

    try:
        blocks = page.get_text("blocks")
    except Exception:  # noqa: BLE001
        return page.get_text("text")

    table_bboxes = [bbox for bbox, _ in kept_tables]
    for block in blocks:
        # block = (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        block_bbox = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        if any(_block_inside_bbox(block_bbox, tb) for tb in table_bboxes):
            continue
        block_text = str(block[4]).strip()
        if block_text:
            items.append((block_bbox[1], block_bbox[0], block_text))

    items.sort(key=lambda item: (item[0], item[1]))
    combined = "\n\n".join(text for _y, _x, text in items).strip()
    return combined or page.get_text("text")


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
                text = _extract_page_text(page)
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
