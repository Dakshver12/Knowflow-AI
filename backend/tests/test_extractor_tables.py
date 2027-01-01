"""Tests for Markdown table extraction in app.ingestion.extractor."""

from __future__ import annotations

from types import SimpleNamespace

from app.ingestion.extractor import _extract_page_text, _format_table_markdown


def test_format_table_markdown_drops_spacer_columns_and_normalises_cells():
    raw = [
        ["", "Risk", "", "Impact", "", "Mitigation"],
        ["Unauthorized\naccess", None, "", "High", "", "JWT | role checks"],
        ["", "", "", "", "", ""],
        ["Expired token", None, "", "Medium", "", "Refresh flow"],
    ]
    md = _format_table_markdown(raw)
    assert md == (
        "| Risk | Impact | Mitigation |\n"
        "| --- | --- | --- |\n"
        "| Unauthorized access | High | JWT \\| role checks |\n"
        "| Expired token | Medium | Refresh flow |"
    )


def test_format_table_markdown_rejects_single_column_box():
    assert _format_table_markdown([["Only one column"], ["line 2"]]) is None


def test_format_table_markdown_rejects_single_row():
    assert _format_table_markdown([["Header A", "Header B"]]) is None


def test_extract_page_text_interleaves_prose_and_table_without_duplicates():
    fake_table = SimpleNamespace(
        bbox=(50.0, 100.0, 500.0, 220.0),
        extract=lambda: [
            ["Risk", "Impact"],
            ["Data leak", "High"],
        ],
    )
    fake_page = SimpleNamespace(
        get_drawings=lambda: [{"rect": (0, 0, 1, 1)}],
        find_tables=lambda: SimpleNamespace(tables=[fake_table]),
        get_text=lambda mode: (
            [
                (50, 40, 400, 60, "2.6 Risk analysis\n", 0, 0),
                (60, 120, 200, 140, "Risk Impact\n", 1, 0),  # inside table bbox → skipped
                (50, 260, 400, 280, "Summary paragraph.\n", 2, 0),
            ]
            if mode == "blocks"
            else "fallback text"
        ),
    )

    out = _extract_page_text(fake_page)
    assert "2.6 Risk analysis" in out
    assert "| Risk | Impact |" in out
    assert "| Data leak | High |" in out
    assert "Summary paragraph." in out
    assert out.index("2.6 Risk analysis") < out.index("| Risk | Impact |") < out.index("Summary paragraph.")
    assert out.count("Risk Impact") == 0


def test_extract_page_text_uses_fast_path_without_drawings():
    called = False

    def _boom():
        nonlocal called
        called = True
        raise AssertionError("find_tables should not run on pages with no drawings")

    fake_page = SimpleNamespace(
        get_drawings=lambda: [],
        find_tables=_boom,
        get_text=lambda mode: "Plain prose page." if mode == "text" else [],
    )
    assert _extract_page_text(fake_page) == "Plain prose page."
    assert not called
