"""Chunk inspection endpoint.

GET /chunks/{chunk_id} — return full chunk text, metadata, and adjacent chunks
                         from the same document for reading context.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.db.session import get_db

router = APIRouter(prefix="/chunks", tags=["chunks"])


class NeighborChunkOut(BaseModel):
    chunk_id: int
    page: int
    chunk_index: int
    text: str


class ChunkDetailOut(BaseModel):
    chunk_id: int
    doc_id: int
    doc_name: str
    page: int
    chunk_index: int
    text: str
    prev_chunk: NeighborChunkOut | None
    next_chunk: NeighborChunkOut | None


@router.get("/{chunk_id}", response_model=ChunkDetailOut)
def get_chunk(chunk_id: int, db: Session = Depends(get_db)) -> ChunkDetailOut:
    """Return a chunk with its document metadata and immediate neighbors."""
    row = (
        db.query(Chunk, Document.original_name)
        .join(Document, Chunk.doc_id == Document.id)
        .filter(Chunk.id == chunk_id)
        .first()
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk {chunk_id} not found.",
        )

    chunk, doc_name = row

    prev_row = (
        db.query(Chunk)
        .filter(Chunk.doc_id == chunk.doc_id, Chunk.chunk_index < chunk.chunk_index)
        .order_by(Chunk.chunk_index.desc())
        .first()
    )
    next_row = (
        db.query(Chunk)
        .filter(Chunk.doc_id == chunk.doc_id, Chunk.chunk_index > chunk.chunk_index)
        .order_by(Chunk.chunk_index.asc())
        .first()
    )

    return ChunkDetailOut(
        chunk_id=chunk.id,
        doc_id=chunk.doc_id,
        doc_name=doc_name,
        page=chunk.page,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        prev_chunk=(
            NeighborChunkOut(
                chunk_id=prev_row.id,
                page=prev_row.page,
                chunk_index=prev_row.chunk_index,
                text=prev_row.text,
            )
            if prev_row is not None
            else None
        ),
        next_chunk=(
            NeighborChunkOut(
                chunk_id=next_row.id,
                page=next_row.page,
                chunk_index=next_row.chunk_index,
                text=next_row.text,
            )
            if next_row is not None
            else None
        ),
    )
