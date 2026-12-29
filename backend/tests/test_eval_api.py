"""Tests for GET /eval/runs and GET /eval/runs/{run_id}."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.core.settings import settings
from app.main import app


def _sample_payload(recall_at_5: float, hybrid: bool) -> dict:
    return {
        "config": {
            "chunk_size": 512,
            "chunk_overlap": 64,
            "hybrid_retrieval": hybrid,
            "reranker_enabled": False,
            "retrieval_top_k": 5,
            "embedding_model": "BAAI/bge-small-en-v1.5",
        },
        "retrieval": {
            "mrr": 0.85,
            "recall@5": recall_at_5,
            "ndcg@5": 0.9,
        },
        "groundedness": {"groundedness_score": 0.8, "hallucination_rate": 0.2},
        "abstention": {"abstention_accuracy": 0.7, "false_refusal_rate": 0.1},
        "tokens": {"total_input": 100, "total_output": 50},
        "latency_ms": {"total": 500, "avg_per_question": 50.0},
    }


def test_eval_runs_empty_when_dir_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    monkeypatch.setattr(settings, "eval_results_dir", tmp_path / "does_not_exist")
    with TestClient(app) as client:
        resp = client.get("/eval/runs")
    assert resp.status_code == 200
    assert resp.json() == []


def test_eval_runs_sorted_newest_first_and_detail_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    older = results_dir / "run_20260101_100000_baseline.json"
    newer = results_dir / "run_20260102_120000_hybrid.json"
    older.write_text(json.dumps(_sample_payload(0.75, False)), encoding="utf-8")
    newer.write_text(json.dumps(_sample_payload(0.95, True)), encoding="utf-8")

    monkeypatch.setattr(settings, "eval_results_dir", results_dir)
    with TestClient(app) as client:
        list_resp = client.get("/eval/runs")
        assert list_resp.status_code == 200
        runs = list_resp.json()
        assert len(runs) == 2
        assert runs[0]["run_id"] == "run_20260102_120000_hybrid"
        assert runs[0]["name"] == "hybrid"
        assert runs[0]["timestamp"] == "20260102_120000"
        assert runs[1]["run_id"] == "run_20260101_100000_baseline"

        detail = client.get("/eval/runs/run_20260102_120000_hybrid")
        assert detail.status_code == 200
        assert detail.json()["retrieval"]["recall@5"] == 0.95

        missing = client.get("/eval/runs/run_99999999_000000_none")
        assert missing.status_code == 404

        traversal = client.get("/eval/runs/..%2Fsecret")
        assert traversal.status_code in (400, 404)
