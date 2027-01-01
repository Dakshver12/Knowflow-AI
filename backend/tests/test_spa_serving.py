"""Tests for single-server SPA hosting in app.main."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import main as main_mod
from app.core.settings import settings
from app.db.models import Base
from app.db.session import get_db


@pytest.fixture()
def spa_client(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>KnowFlow SPA</title>", encoding="utf-8")
    (assets / "app.js").write_text("console.log('ok')", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("nope", encoding="utf-8")

    monkeypatch.setattr(main_mod, "FRONTEND_DIST", dist)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "data" / "index")

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    main_mod.app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(main_mod.app) as client:
            yield client
    finally:
        main_mod.app.dependency_overrides.clear()
        engine.dispose()


def test_html_navigation_serves_spa_index_even_on_shared_routes(spa_client):
    for path in ("/", "/chat", "/chat/42", "/documents", "/quiz", "/eval"):
        resp = spa_client.get(path, headers={"Accept": "text/html,application/xhtml+xml"})
        assert resp.status_code == 200, path
        assert "KnowFlow SPA" in resp.text


def test_api_requests_still_hit_fastapi_json_endpoints(spa_client):
    root = spa_client.get("/", headers={"Accept": "application/json"})
    assert root.status_code == 200
    assert root.json()["status"] == "ok"

    docs = spa_client.get("/documents", headers={"Accept": "application/json"})
    assert docs.status_code == 200
    assert docs.json() == []

    health = spa_client.get("/health", headers={"Accept": "text/html"})
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert "embedder_ready" in health.json()


def test_static_file_lookup_blocks_path_traversal(spa_client):
    resp = spa_client.get("/../secret.txt", headers={"Accept": "*/*"})
    assert resp.status_code == 404
