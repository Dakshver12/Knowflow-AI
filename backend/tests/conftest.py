"""Shared pytest configuration.

Sets environment variables required by settings.py before any module is
imported, so tests don't need a real .env file or API keys.
"""

from __future__ import annotations

import os

# Provide dummy values for all required env vars so Settings() doesn't fail
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
os.environ.setdefault("LLM_PROVIDER", "anthropic")
os.environ.setdefault("DB_URL", "sqlite:///:memory:")
os.environ.setdefault("DATA_DIR", "/tmp/rag_test_data")
os.environ.setdefault("UPLOAD_DIR", "/tmp/rag_test_data/uploads")
os.environ.setdefault("INDEX_DIR", "/tmp/rag_test_data/index")
os.environ.setdefault("FAISS_INDEX_TYPE", "flat")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_built_frontend(tmp_path, monkeypatch):
    """Keep tests independent of whether ``frontend/dist`` has been built.

    When a build exists, the app serves index.html for unknown URLs, which would turn
    the 404s several API tests expect into 200s. Tests that exercise SPA serving set
    their own FRONTEND_DIST after this fixture runs.
    """
    import app.main as main_module

    monkeypatch.setattr(main_module, "FRONTEND_DIST", tmp_path / "no-frontend-build")
