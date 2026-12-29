"""Evaluation results endpoints.

GET /eval/runs           — list evaluation runs (newest first, summary only)
GET /eval/runs/{run_id}  — return full JSON for a single evaluation run
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from app.core.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/eval", tags=["eval"])

_RUN_FILENAME_RE = re.compile(r"^run_(\d{8}_\d{6})_(.+)$")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class EvalRunSummary(BaseModel):
    run_id: str
    name: str
    timestamp: str
    dry_run: bool | None = None
    config: dict[str, Any]
    retrieval: dict[str, float]
    groundedness: dict[str, float]
    abstention: dict[str, Any]
    tokens: dict[str, int]
    latency_ms: dict[str, float]


def _parse_run_meta(run_id: str) -> tuple[str, str]:
    """Extract (timestamp, name) from a run filename stem."""
    match = _RUN_FILENAME_RE.match(run_id)
    if match:
        return match.group(1), match.group(2)
    return "", run_id


def _results_dir() -> Path:
    return Path(settings.eval_results_dir)


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return data


@router.get("/runs", response_model=list[EvalRunSummary])
def list_eval_runs() -> list[EvalRunSummary]:
    """Return summaries of all evaluation runs, newest first."""
    results_dir = _results_dir()
    if not results_dir.exists() or not results_dir.is_dir():
        return []

    run_files = sorted(
        results_dir.glob("run_*.json"),
        key=lambda p: (p.stem, p.stat().st_mtime),
        reverse=True,
    )

    summaries: list[EvalRunSummary] = []
    for path in run_files:
        try:
            data = _read_json(path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Skipping unreadable eval run file %s: %s", path.name, exc)
            continue

        run_id = path.stem
        ts, name = _parse_run_meta(run_id)
        summaries.append(
            EvalRunSummary(
                run_id=run_id,
                name=name,
                timestamp=ts,
                dry_run=data.get("dry_run"),
                config=data.get("config", {}),
                retrieval=data.get("retrieval", {}),
                groundedness=data.get("groundedness", {}),
                abstention=data.get("abstention", {}),
                tokens=data.get("tokens", {}),
                latency_ms=data.get("latency_ms", {}),
            )
        )

    return summaries


@router.get("/runs/{run_id}")
def get_eval_run(run_id: str) -> dict[str, Any]:
    """Return the full JSON payload for a specific evaluation run."""
    if not _SAFE_RUN_ID_RE.match(run_id) or ".." in run_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid run_id.",
        )

    results_dir = _results_dir().resolve()
    if not results_dir.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )

    filename = run_id if run_id.endswith(".json") else f"{run_id}.json"
    candidate = (results_dir / filename).resolve()
    if candidate.parent != results_dir or not candidate.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )

    try:
        data = _read_json(candidate)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to read eval run '{run_id}': {exc}",
        ) from exc

    return {"run_id": candidate.stem, **data}
