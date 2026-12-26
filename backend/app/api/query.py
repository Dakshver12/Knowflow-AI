"""Query endpoint — Phase 2 RAG pipeline.

POST /query               — non-streaming, returns full QueryResponse JSON
GET  /query/stream        — SSE streaming variant
POST /sessions            — create a new chat session
GET  /sessions            — list all sessions
GET  /sessions/{id}       — get session with message history
DELETE /sessions/{id}     — delete session and all its messages

Pipeline per request:
  1. Load session history (if session_id provided)
  2. Rewrite follow-up query → standalone query
  3. Check cache (hash of standalone_query + doc_ids)
  4. Hybrid or dense retrieval
  5. Optional cross-encoder reranking
  6. Build prompt, call LLM
  7. Parse citations
  8. Persist message + log latency/tokens
  9. Store result in cache
"""

from __future__ import annotations

import json
import logging
import time
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.cache import query_cache
from app.core.settings import settings
from app.db.models import ChatMessage, ChatSession, Document
from app.db.session import get_db
from app.generation.citation_parser import Citation, is_refusal, parse_citations
from app.generation.llm import LLMResponse, get_llm
from app.generation.prompt import SYSTEM_PROMPT, build_user_message
from app.generation.query_rewriter import rewrite_query
from app.retrieval.hybrid import hybrid_retrieve
from app.retrieval.reranker import rerank
from app.retrieval.retriever import RetrievalError, RetrievedChunk, retrieve

logger = logging.getLogger(__name__)
router = APIRouter(tags=["query"])


# ------------------------------------------------------------------ #
# Schemas
# ------------------------------------------------------------------ #

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: int | None = Field(default=None, description="Attach to an existing session")
    top_k: int | None = Field(default=None, gt=0, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    use_hybrid: bool | None = Field(default=None, description="Override settings.hybrid_retrieval")
    use_reranker: bool | None = Field(default=None, description="Override settings.reranker_enabled")


class CitationOut(BaseModel):
    label: int
    chunk_id: int
    doc_id: int
    doc_name: str
    page: int
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    is_refusal: bool
    chunks_retrieved: int
    rewritten_query: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    model: str
    cache_hit: bool
    session_id: int | None


class SessionCreate(BaseModel):
    title: str = Field(default="New conversation", max_length=256)


class SessionOut(BaseModel):
    id: int
    title: str


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    rewritten_query: str | None
    input_tokens: int
    output_tokens: int
    latency_ms: int


class SessionDetailOut(BaseModel):
    id: int
    title: str
    messages: list[MessageOut]


# ------------------------------------------------------------------ #
# Session endpoints
# ------------------------------------------------------------------ #

@router.post("/sessions", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def create_session(body: SessionCreate, db: Session = Depends(get_db)) -> SessionOut:
    sess = ChatSession(title=body.title)
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return SessionOut(id=sess.id, title=sess.title)


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(db: Session = Depends(get_db)) -> list[SessionOut]:
    sessions = db.query(ChatSession).order_by(ChatSession.updated_at.desc()).all()
    return [SessionOut(id=s.id, title=s.title) for s in sessions]


@router.get("/sessions/{session_id}", response_model=SessionDetailOut)
def get_session(session_id: int, db: Session = Depends(get_db)) -> SessionDetailOut:
    sess = db.get(ChatSession, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")
    return SessionDetailOut(
        id=sess.id,
        title=sess.title,
        messages=[
            MessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                rewritten_query=m.rewritten_query,
                input_tokens=m.input_tokens,
                output_tokens=m.output_tokens,
                latency_ms=m.latency_ms,
            )
            for m in sess.messages
        ],
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: int, db: Session = Depends(get_db)) -> None:
    sess = db.get(ChatSession, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")
    db.delete(sess)
    db.commit()


# ------------------------------------------------------------------ #
# Core pipeline helper
# ------------------------------------------------------------------ #

def _run_pipeline(
    request: QueryRequest,
    db: Session,
) -> tuple[QueryResponse, bool]:
    """Execute the full RAG pipeline and return (response, was_cache_hit)."""
    t_start = time.monotonic()

    # 1. Session history
    history: list[dict[str, str]] = []
    session_id = request.session_id

    if session_id is not None:
        sess = db.get(ChatSession, session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")
        # Get last N messages (alternating user/assistant turns)
        recent = sess.messages[-settings.session_max_history :]
        history = [{"role": m.role, "content": m.content} for m in recent]

    # 2. Query rewriting
    standalone_query = rewrite_query(request.query, history)

    # 3. Build cache key from all current doc IDs
    all_doc_ids = [row[0] for row in db.query(Document.id).all()]

    cached = query_cache.get(standalone_query, all_doc_ids)
    if cached is not None:
        # Inject current session_id into cached response (may differ across sessions)
        cached["session_id"] = session_id
        cached["cache_hit"] = True
        return QueryResponse(**cached), True

    # 4. Retrieval
    use_hybrid = request.use_hybrid if request.use_hybrid is not None else settings.hybrid_retrieval
    top_k = request.top_k or settings.retrieval_top_k

    try:
        if use_hybrid:
            chunks = hybrid_retrieve(
                query=standalone_query,
                db=db,
                top_k=top_k,
                min_score=request.min_score,
            )
        else:
            chunks = retrieve(
                query=standalone_query,
                db=db,
                top_k=top_k,
                min_score=request.min_score,
            )
    except RetrievalError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.exception("Retrieval failed for query %r", standalone_query)
        raise HTTPException(status_code=500, detail=f"Retrieval error: {e}")

    # 5. Reranking (fetch_k candidates → top_k final)
    use_reranker = (
        request.use_reranker if request.use_reranker is not None else settings.reranker_enabled
    )
    if use_reranker:
        chunks = rerank(standalone_query, chunks, top_k=top_k)
    else:
        chunks = chunks[:top_k]

    # 6. Build prompt + call LLM
    user_message = build_user_message(standalone_query, chunks)
    try:
        llm = get_llm()
        llm_response: LLMResponse = llm.complete(system=SYSTEM_PROMPT, user=user_message)
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("LLM call failed for query %r", standalone_query)
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

    # 7. Parse citations
    citations: list[Citation] = parse_citations(llm_response.text, chunks)
    refusal = is_refusal(llm_response.text)

    latency_ms = int((time.monotonic() - t_start) * 1000)

    logger.info(
        "Query done: hybrid=%s rerank=%s chunks=%d citations=%d "
        "tokens_in=%d tokens_out=%d latency=%dms refusal=%s",
        use_hybrid, use_reranker, len(chunks), len(citations),
        llm_response.input_tokens, llm_response.output_tokens,
        latency_ms, refusal,
    )

    # 8. Persist to session if provided
    if session_id is not None:
        # User message
        db.add(ChatMessage(
            session_id=session_id,
            role="user",
            content=request.query,
            rewritten_query=standalone_query if standalone_query != request.query else None,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
        ))
        # Assistant message
        citation_ids = ",".join(str(c.chunk_id) for c in citations)
        db.add(ChatMessage(
            session_id=session_id,
            role="assistant",
            content=llm_response.text,
            rewritten_query=None,
            citation_chunk_ids=citation_ids or None,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            latency_ms=latency_ms,
        ))
        db.commit()

    response = QueryResponse(
        answer=llm_response.text,
        citations=[
            CitationOut(
                label=c.label,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                doc_name=c.doc_name,
                page=c.page,
                snippet=c.snippet,
            )
            for c in citations
        ],
        is_refusal=refusal,
        chunks_retrieved=len(chunks),
        rewritten_query=standalone_query,
        input_tokens=llm_response.input_tokens,
        output_tokens=llm_response.output_tokens,
        latency_ms=latency_ms,
        model=llm_response.model,
        cache_hit=False,
        session_id=session_id,
    )

    # 9. Cache
    query_cache.set(standalone_query, all_doc_ids, response.model_dump())

    return response, False


# ------------------------------------------------------------------ #
# Non-streaming endpoint
# ------------------------------------------------------------------ #

@router.post("/query", response_model=QueryResponse)
def query_documents(
    request: QueryRequest,
    db: Session = Depends(get_db),
) -> QueryResponse:
    """Answer a question using only the uploaded documents (non-streaming)."""
    response, _ = _run_pipeline(request, db)
    return response


# ------------------------------------------------------------------ #
# SSE streaming endpoint
# ------------------------------------------------------------------ #

@router.post("/query/stream")
async def query_stream(
    request: QueryRequest,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Stream the answer token-by-token as Server-Sent Events.

    Event types:
      data: {"type": "metadata", ...}  — first event: citations, chunks_retrieved, etc.
      data: {"type": "token", "text": "..."}  — incremental answer tokens
      data: {"type": "done", "latency_ms": N}  — final event

    The pipeline runs the full retrieval/reranking synchronously before
    streaming begins. Only the LLM answer is streamed character-by-character
    from the buffered response (true token streaming requires provider-specific
    async streaming, deferred to Phase 2 extension).
    """
    response, cache_hit = _run_pipeline(request, db)

    async def event_stream() -> AsyncGenerator[str, None]:
        # First: metadata frame (everything except the answer text)
        meta = {
            "type": "metadata",
            "citations": [c.model_dump() for c in response.citations],
            "chunks_retrieved": response.chunks_retrieved,
            "is_refusal": response.is_refusal,
            "rewritten_query": response.rewritten_query,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "model": response.model,
            "cache_hit": cache_hit,
            "session_id": response.session_id,
        }
        yield f"data: {json.dumps(meta)}\n\n"

        # Then: stream the answer word-by-word so the client sees incremental text
        words = response.answer.split(" ")
        for i, word in enumerate(words):
            chunk_text = word if i == 0 else " " + word
            payload = json.dumps({"type": "token", "text": chunk_text})
            yield f"data: {payload}\n\n"

        # Final frame
        done = json.dumps({"type": "done", "latency_ms": response.latency_ms})
        yield f"data: {done}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )
