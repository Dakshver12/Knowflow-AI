"""FastAPI application entry point."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import logging
import os
import sys
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chunks import router as chunks_router
from app.api.documents import router as documents_router
from app.api.eval import router as eval_router
from app.api.query import router as query_router
from app.api.quiz import router as quiz_router
from app.core.settings import settings
from app.db.session import init_db
from app.retrieval.bm25_index import bm25_index
from app.retrieval.embedder import warmup as warmup_embedder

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
    return {"status": "ok"}
