"""Document management endpoints.

POST   /documents         — upload and ingest a PDF/TXT/MD file
GET    /documents         — list all documents
DELETE /documents/{id}    — delete a document and its chunks/vectors
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.core.cache import query_cache
from app.core.settings import settings
from app.db.models import Chunk, Document
from app.db.session import get_db
from app.ingestion.chunker import chunk_pages
from app.ingestion.extractor import ExtractionError, extract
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


class DeleteResponse(BaseModel):
    message: str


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
        detail=f"Unsupported file type. Upload PDF, TXT, or MD files.",
    )


# ------------------------------------------------------------------ #
# Endpoints
# ------------------------------------------------------------------ #

@router.post("", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> IngestResponse:
    """Upload and ingest a document.

    Saves the file, extracts text, chunks it, embeds chunks, and stores
    everything in FAISS + SQLite.
    """
    # --- Size check ---
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    contents = await file.read()
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    suffix = _resolve_extension(file)
    original_name = file.filename or f"upload{suffix}"

    # --- Save to disk ---
    settings.ensure_dirs()
    unique_name = f"{uuid.uuid4().hex}{suffix}"
    save_path = settings.upload_dir / unique_name
    save_path.write_bytes(contents)

    # --- Extract text ---
    try:
        pages = extract(save_path)
    except ExtractionError as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))

    # --- Create Document row (get id before chunking) ---
    doc = Document(
        filename=unique_name,
        original_name=original_name,
        file_type=suffix.lstrip("."),
        total_pages=len(pages),
        total_chunks=0,
    )
    db.add(doc)
    db.flush()  # assigns doc.id without committing

    # --- Chunk ---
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

    # --- Embed ---
    texts = [c.text for c in chunk_data_list]
    try:
        embeddings = embed_texts(texts)
    except Exception as e:
        db.rollback()
        save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Embedding failed: {e}",
        )

    # --- Persist chunks to SQLite first (to get chunk IDs) ---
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

    # --- Add to FAISS ---
    chunk_db_ids = [c.id for c in chunk_rows]
    faiss_ids = vector_store.add(embeddings, chunk_db_ids)

    # --- Write faiss_id back to each chunk row ---
    for chunk_row, fid in zip(chunk_rows, faiss_ids):
        chunk_row.faiss_id = fid

    # --- Add to BM25 index ---
    bm25_index.add(texts, chunk_db_ids)

    doc.total_chunks = len(chunk_rows)
    db.commit()

    # Invalidate query cache — doc set has changed
    query_cache.invalidate_all()

    logger.info(
        "Ingested document id=%d '%s': %d pages, %d chunks",
        doc.id, original_name, len(pages), len(chunk_rows),
    )

    return IngestResponse(
        document=DocumentOut.model_validate(doc),
        chunks_created=len(chunk_rows),
        message=f"Successfully ingested '{original_name}'.",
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
