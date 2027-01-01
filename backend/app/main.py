"""FastAPI application entry point."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import sys
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.chunks import router as chunks_router
from app.api.documents import router as documents_router
from app.api.eval import router as eval_router
from app.api.query import router as query_router
from app.api.quiz import router as quiz_router
from app.core.settings import settings
from app.db.session import init_db
from app.retrieval.bm25_index import bm25_index
from app.retrieval.embedder import is_ready as embedder_is_ready, warmup as warmup_embedder

# ------------------------------------------------------------------ #
# Logging
# ------------------------------------------------------------------ #
logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    settings.ensure_dirs()
    init_db()
    bm25_index.load()
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        threading.Thread(
            target=warmup_embedder,
            name="embedder-warmup",
            daemon=True,
        ).start()
    logger.info(
        "RAG Study Assistant started — provider=%s embedding=%s index=%s hybrid=%s reranker=%s",
        settings.llm_provider,
        settings.embedding_model,
        settings.faiss_index_type.upper(),
        settings.hybrid_retrieval,
        settings.reranker_enabled,
    )
    yield


# ------------------------------------------------------------------ #
# App
# ------------------------------------------------------------------ #
app = FastAPI(
    title="RAG Study Assistant",
    description=(
        "Upload documents (PDF/TXT/MD) and ask questions answered "
        "exclusively from those documents, with full source citations."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------ #
# Routers
# ------------------------------------------------------------------ #
app.include_router(documents_router)
app.include_router(query_router)
app.include_router(chunks_router)
app.include_router(eval_router)
app.include_router(quiz_router)


@app.get("/", tags=["health"])
def root() -> dict:
    return {"name": "KnowFlow-AI API", "status": "ok", "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["health"])
def health_check() -> dict:
    return {"status": "ok", "embedder_ready": embedder_is_ready()}


# ------------------------------------------------------------------ #
# Optional single-server SPA hosting (serves frontend/dist when built)
# ------------------------------------------------------------------ #
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
_RESERVED_HTML_PREFIXES = ("/docs", "/redoc", "/openapi.json", "/health", "/assets/")


def _spa_index_path() -> Path | None:
    index_file = FRONTEND_DIST / "index.html"
    return index_file if index_file.is_file() else None


def _resolve_static_file(full_path: str) -> Path | None:
    if not full_path or not FRONTEND_DIST.is_dir():
        return None
    root = FRONTEND_DIST.resolve()
    candidate = (root / full_path).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        return None
    return candidate


@app.middleware("http")
async def serve_spa_for_html_navigation(request: Request, call_next):
    """Serve React index.html on browser page loads, even on shared API routes."""
    index_file = _spa_index_path()
    if (
        index_file is not None
        and request.method == "GET"
        and "text/html" in request.headers.get("accept", "").lower()
        and not request.url.path.startswith(_RESERVED_HTML_PREFIXES)
    ):
        static_file = _resolve_static_file(request.url.path.lstrip("/"))
        if static_file is not None:
            return FileResponse(static_file)
        return FileResponse(index_file)
    return await call_next(request)


if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa_fallback(full_path: str):
    static_file = _resolve_static_file(full_path)
    if static_file is not None:
        return FileResponse(static_file)
    index_file = _spa_index_path()
    if index_file is not None and not Path(full_path).suffix:
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="Not Found")
