"""Document management endpoints.

POST   /documents              — upload and ingest a PDF/TXT/MD file (non-blocking thread)
POST   /documents/async        — upload and ingest in background with live stage/progress polling
GET    /documents/jobs         — list active and recent background ingestion jobs
GET    /documents/jobs/{id}    — get status for a specific ingestion job
GET    /documents              — list all documents
DELETE /documents/{id}         — delete a document and its chunks/vectors
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session, sessionmaker

from app.core.cache import query_cache
from app.core.settings import settings
from app.db.models import Chunk, Document
from app.db.session import get_db
from app.ingestion.chunker import chunk_pages
from app.ingestion.extractor import ExtractionError, extract_with_meta
from app.retrieval.bm25_index import bm25_index
from app.retrieval.embedder import embed_texts
from app.retrieval.vector_store import vector_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_TYPES = {
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    # browsers sometimes send these for .md / .txt
    "application/octet-stream": None,
    "text/x-markdown": ".md",
}

JobStage = Literal["queued", "extracting", "chunking", "embedding", "indexing", "done", "error"]
_MAX_COMPLETED_JOBS = 25


# ------------------------------------------------------------------ #
# Response schemas
# ------------------------------------------------------------------ #

class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    original_name: str
    file_type: str
    total_pages: int
    total_chunks: int


class IngestResponse(BaseModel):
    document: DocumentOut
    chunks_created: int
    message: str
    warning: str | None = None


class IngestionJobOut(BaseModel):
    job_id: str
    filename: str
    stage: JobStage
    chunks_done: int = 0
    chunks_total: int = 0
    pages_total: int = 0
    empty_pages: int = 0
    document: DocumentOut | None = None
    warning: str | None = None
    error: str | None = None
    elapsed_ms: int = 0
    created_at: float


class DeleteResponse(BaseModel):
    message: str


# ------------------------------------------------------------------ #
# In-memory ingestion job tracker
# ------------------------------------------------------------------ #

_jobs_lock = threading.Lock()
_jobs: dict[str, IngestionJobOut] = {}
_job_start_times: dict[str, float] = {}


def _create_job(filename: str) -> IngestionJobOut:
    job_id = uuid.uuid4().hex
    now = time.time()
    job = IngestionJobOut(
        job_id=job_id,
        filename=filename,
        stage="queued",
        created_at=now,
    )
    with _jobs_lock:
        _jobs[job_id] = job
        _job_start_times[job_id] = time.monotonic()
        _prune_jobs_unlocked()
    return job


def _update_job(job_id: str, **updates) -> None:
    with _jobs_lock:
        current = _jobs.get(job_id)
        if current is None:
            return
        start = _job_start_times.get(job_id)
        if start is not None and "elapsed_ms" not in updates:
            updates["elapsed_ms"] = int((time.monotonic() - start) * 1000)
        _jobs[job_id] = current.model_copy(update=updates)


def _prune_jobs_unlocked() -> None:
    finished = [
        j for j in _jobs.values() if j.stage in ("done", "error")
    ]
    if len(finished) <= _MAX_COMPLETED_JOBS:
        return
    finished.sort(key=lambda j: j.created_at)
    for old in finished[: len(finished) - _MAX_COMPLETED_JOBS]:
        _jobs.pop(old.job_id, None)
        _job_start_times.pop(old.job_id, None)


def clear_jobs_for_tests() -> None:
    """Reset the in-memory job tracker (used by unit tests)."""
    with _jobs_lock:
        _jobs.clear()
        _job_start_times.clear()


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _resolve_extension(upload: UploadFile) -> str:
    """Determine file extension from content-type or filename."""
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix in {".pdf", ".txt", ".md"}:
        return suffix
    ct = (upload.content_type or "").split(";")[0].strip().lower()
    mapped = ALLOWED_TYPES.get(ct)
    if mapped:
        return mapped
    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail="Unsupported file type. Upload PDF, TXT, or MD files.",
    )


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_duplicate(db: Session, content_hash: str) -> Document | None:
    return (
        db.query(Document)
        .filter(Document.content_hash == content_hash)
        .first()
    )


async def _validate_and_save_upload(
    file: UploadFile,
    db: Session,
) -> tuple[str, str, str, Path]:
    """Validate size/type/duplicate, persist file to disk, return metadata."""
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    contents = await file.read()
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    suffix = _resolve_extension(file)
    original_name = file.filename or f"upload{suffix}"
    content_hash = _sha256_hex(contents)

    existing = _check_duplicate(db, content_hash)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"This file is already indexed as '{existing.original_name}' ({existing.total_chunks} chunks).",
        )

    settings.ensure_dirs()
    unique_name = f"{uuid.uuid4().hex}{suffix}"
    save_path = settings.upload_dir / unique_name
    save_path.write_bytes(contents)
    return original_name, unique_name, content_hash, save_path


def _ingest_saved_file(
    *,
    db: Session,
    original_name: str,
    unique_name: str,
    content_hash: str,
    save_path: Path,
    job_id: str | None = None,
) -> tuple[DocumentOut, int, str | None]:
    """Run extraction, chunking, embedding, FAISS and BM25 indexing synchronously.

    Always removes ``save_path`` on failure and updates ``job_id`` if provided.
    """
    suffix = save_path.suffix.lower()

    if job_id:
        _update_job(job_id, stage="extracting")

    try:
        pages, empty_pages = extract_with_meta(save_path)
    except ExtractionError as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))

    total_pdf_pages = len(pages) + empty_pages
    warning: str | None = None
    if empty_pages > 0:
        warning = (
            f"{empty_pages} of {total_pdf_pages} pages had no selectable text "
            "(possibly scanned images or blank slides)."
        )

    if job_id:
        _update_job(
            job_id,
            stage="chunking",
            pages_total=len(pages),
            empty_pages=empty_pages,
            warning=warning,
        )

    doc = Document(
        filename=unique_name,
        original_name=original_name,
        file_type=suffix.lstrip("."),
        content_hash=content_hash,
        total_pages=len(pages),
        total_chunks=0,
    )
    db.add(doc)
    db.flush()  # assigns doc.id without committing

    chunk_data_list = chunk_pages(
        pages=pages,
        doc_id=doc.id,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    if not chunk_data_list:
        db.rollback()
        save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Document produced no text chunks after extraction.",
        )

    texts = [c.text for c in chunk_data_list]
    total_chunks = len(texts)
    if job_id:
        _update_job(job_id, stage="embedding", chunks_done=0, chunks_total=total_chunks)

    def _on_embed_progress(done: int, total: int) -> None:
        if job_id:
            _update_job(job_id, stage="embedding", chunks_done=done, chunks_total=total)

    try:
        embeddings = embed_texts(texts, on_progress=_on_embed_progress if job_id else None)
    except Exception as e:
        db.rollback()
        save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Embedding failed: {e}",
        )

    if job_id:
        _update_job(job_id, stage="indexing", chunks_done=total_chunks, chunks_total=total_chunks)

    # Persist chunks to SQLite first (to get chunk IDs)
    chunk_rows: list[Chunk] = []
    for cd in chunk_data_list:
        row = Chunk(
            doc_id=doc.id,
            page=cd.page,
            chunk_index=cd.chunk_index,
            text=cd.text,
        )
        db.add(row)
        chunk_rows.append(row)
    db.flush()  # assigns chunk IDs

    chunk_db_ids = [c.id for c in chunk_rows]
    try:
        faiss_ids = vector_store.add(embeddings, chunk_db_ids)
        for chunk_row, fid in zip(chunk_rows, faiss_ids):
            chunk_row.faiss_id = fid
        bm25_index.add(texts, chunk_db_ids)
        doc.total_chunks = len(chunk_rows)
        db.commit()
    except Exception as e:
        db.rollback()
        save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Indexing failed: {e}",
        )

    query_cache.invalidate_all()
    doc_out = DocumentOut.model_validate(doc)

    logger.info(
        "Ingested document id=%d '%s': %d pages (%d empty), %d chunks",
        doc.id, original_name, len(pages), empty_pages, len(chunk_rows),
    )
    return doc_out, len(chunk_rows), warning


def _run_background_ingest(
    job_id: str,
    bind,
    original_name: str,
    unique_name: str,
    content_hash: str,
    save_path: Path,
) -> None:
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=bind)
    db = session_factory()
    try:
        doc_out, chunks_created, warning = _ingest_saved_file(
            db=db,
            original_name=original_name,
            unique_name=unique_name,
            content_hash=content_hash,
            save_path=save_path,
            job_id=job_id,
        )
        _update_job(
            job_id,
            stage="done",
            chunks_done=chunks_created,
            chunks_total=chunks_created,
            document=doc_out,
            warning=warning,
        )
    except HTTPException as exc:
        logger.warning("Background ingestion failed for '%s': %s", original_name, exc.detail)
        _update_job(job_id, stage="error", error=str(exc.detail))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error ingesting '%s'", original_name)
        save_path.unlink(missing_ok=True)
        _update_job(job_id, stage="error", error=str(exc))
    finally:
        db.close()


# ------------------------------------------------------------------ #
# Endpoints
# ------------------------------------------------------------------ #

@router.post("/async", response_model=IngestionJobOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document_async(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> IngestionJobOut:
    """Upload a document and ingest it on a background thread with live status."""
    original_name, unique_name, content_hash, save_path = await _validate_and_save_upload(
        file, db
    )
    job = _create_job(original_name)
    bind = db.get_bind()
    threading.Thread(
        target=_run_background_ingest,
        args=(job.job_id, bind, original_name, unique_name, content_hash, save_path),
        name=f"ingest-{job.job_id[:8]}",
        daemon=True,
    ).start()
    return job


@router.get("/jobs", response_model=list[IngestionJobOut])
def list_ingestion_jobs() -> list[IngestionJobOut]:
    """Return active and recent ingestion jobs (newest first)."""
    with _jobs_lock:
        jobs = list(_jobs.values())
    jobs.sort(key=lambda j: j.created_at, reverse=True)
    return jobs


@router.get("/jobs/{job_id}", response_model=IngestionJobOut)
def get_ingestion_job(job_id: str) -> IngestionJobOut:
    """Return the current status of a background ingestion job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingestion job '{job_id}' not found.",
        )
    return job


@router.post("", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> IngestResponse:
    """Upload and ingest a document without blocking the async event loop."""
    original_name, unique_name, content_hash, save_path = await _validate_and_save_upload(
        file, db
    )

    bind = db.get_bind()

    def _run_sync() -> tuple[DocumentOut, int, str | None]:
        session_factory = sessionmaker(autocommit=False, autoflush=False, bind=bind)
        worker_db = session_factory()
        try:
            return _ingest_saved_file(
                db=worker_db,
                original_name=original_name,
                unique_name=unique_name,
                content_hash=content_hash,
                save_path=save_path,
            )
        finally:
            worker_db.close()

    doc_out, chunks_created, warning = await asyncio.to_thread(_run_sync)
    return IngestResponse(
        document=doc_out,
        chunks_created=chunks_created,
        message=f"Successfully ingested '{original_name}'.",
        warning=warning,
    )


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)) -> list[DocumentOut]:
    """Return all ingested documents."""
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return [DocumentOut.model_validate(d) for d in docs]


@router.delete("/{doc_id}", response_model=DeleteResponse)
def delete_document(doc_id: int, db: Session = Depends(get_db)) -> DeleteResponse:
    """Delete a document, its chunks from SQLite, its vectors from FAISS,
    and its uploaded file from disk."""
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id} not found.",
        )

    # Collect chunk faiss IDs before deleting rows
    chunk_db_ids = {c.id for c in doc.chunks}

    # Remove from FAISS (rebuild without these vectors)
    if chunk_db_ids:
        try:
            vector_store.remove_by_chunk_db_ids(chunk_db_ids)
        except Exception as e:
            logger.error("Failed to remove vectors for doc %d: %s", doc_id, e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Vector removal failed: {e}",
            )

    # Remove from BM25 index
    if chunk_db_ids:
        try:
            bm25_index.remove(chunk_db_ids)
        except Exception as e:
            logger.error("Failed to remove BM25 entries for doc %d: %s", doc_id, e)
            # Non-fatal — log but continue

    # Remove uploaded file
    upload_path = settings.upload_dir / doc.filename
    upload_path.unlink(missing_ok=True)

    # Cascade delete chunks via ORM
    db.delete(doc)
    db.commit()

    # Invalidate query cache — doc set has changed
    query_cache.invalidate_all()

    logger.info("Deleted document id=%d '%s'", doc_id, doc.original_name)
    return DeleteResponse(message=f"Document '{doc.original_name}' deleted.")
