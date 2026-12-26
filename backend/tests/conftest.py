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
