"""Query endpoint — Phase 2/4A RAG pipeline.

POST   /query               — non-streaming, returns full QueryResponse JSON
POST   /query/stream        — real SSE streaming variant
POST   /sessions            — create a new chat session
GET    /sessions            — list all sessions
GET    /sessions/{id}       — get session with message history and citations
PATCH  /sessions/{id}       — rename a session
DELETE /sessions/{id}       — delete session and all its messages
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import time
from collections.abc import AsyncGenerator, Iterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.core.cache import query_cache
from app.core.settings import settings
from app.db.models import ChatMessage, ChatSession, Document
from app.db.session import get_db
from app.generation.citation_parser import Citation, is_refusal, parse_citations
from app.generation.llm import LLMResponse, LLMStreamEvent, get_llm
from app.generation.prompt import SYSTEM_PROMPT, build_user_message
from app.generation.query_rewriter import rewrite_query
from app.retrieval.context_expansion import expand_context
from app.retrieval.hybrid import hybrid_retrieve
from app.retrieval.reranker import rerank
from app.retrieval.retriever import RetrievalError, RetrievedChunk, retrieve

logger = logging.getLogger(__name__)
router = APIRouter(tags=["query"])

DEFAULT_SESSION_TITLE = "New conversation"
_STREAM_END = object()


# ------------------------------------------------------------------ #
# Schemas
# ------------------------------------------------------------------ #

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: int | None = Field(default=None, description="Attach to an existing session")
    doc_ids: list[int] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval to",
    )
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
    truncated: bool = False  # answer stopped at the output-token limit


class SessionCreate(BaseModel):
    title: str = Field(default=DEFAULT_SESSION_TITLE, max_length=256)


class SessionUpdate(BaseModel):
    title: str = Field(..., min_length=1, max_length=256)

    @field_validator("title")
    @classmethod
    def strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Session title cannot be empty.")
        return cleaned


class SessionOut(BaseModel):
    id: int
    title: str
    # Last activity (UTC). Serialised with a timezone so browsers convert it correctly.
    updated_at: datetime.datetime | None = None


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    rewritten_query: str | None
    citations: list[CitationOut] = Field(default_factory=list)
    is_refusal: bool = False
    input_tokens: int
    output_tokens: int
    latency_ms: int


class SessionDetailOut(BaseModel):
    id: int
    title: str
    messages: list[MessageOut]


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _as_utc(value: datetime.datetime | None) -> datetime.datetime | None:
    """SQLite returns naive datetimes; ours are stored in UTC, so label them as such."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=datetime.timezone.utc)
    return value.astimezone(datetime.timezone.utc)


def _session_out(sess: ChatSession) -> SessionOut:
    return SessionOut(id=sess.id, title=sess.title, updated_at=_as_utc(sess.updated_at))


# Words that read badly at the end of a truncated title ("List any conclusions or…").
_TITLE_TRAILING_WORDS = frozenset(
    "a an and are as at be but by for from in is of on or that the to was with".split()
)


def _auto_title_from_query(query: str, max_len: int = 48) -> str:
    """Derive a short session title from the first user question."""
    cleaned = " ".join(query.split())
    if len(cleaned) <= max_len:
        return cleaned
    truncated = cleaned[: max_len - 1].rsplit(" ", 1)[0]
    if len(truncated) < max_len // 2:
        truncated = cleaned[: max_len - 1]
    else:
        words = truncated.split()
        while len(words) > 2 and words[-1].lower().strip(",;:") in _TITLE_TRAILING_WORDS:
            words.pop()
        truncated = " ".join(words)
    return f"{truncated.rstrip(' ,;:-')}…"


def _to_citation_out(citations: list[Citation]) -> list[CitationOut]:
    return [
        CitationOut(
            label=c.label,
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            doc_name=c.doc_name,
            page=c.page,
            snippet=c.snippet,
        )
        for c in citations
    ]


def _chunks_to_candidate_citations(chunks: list[RetrievedChunk]) -> list[CitationOut]:
    return [
        CitationOut(
            label=idx,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            doc_name=chunk.doc_name,
            page=chunk.page,
            snippet=chunk.text[:300],
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]


def _parse_citations_json(raw: str | None) -> list[CitationOut]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return []
        return [CitationOut.model_validate(item) for item in parsed]
    except Exception:
        logger.warning("Failed to deserialize citations_json; returning empty list")
        return []


def _persist_turn(
    db: Session,
    session_id: int,
    user_query: str,
    standalone_query: str,
    answer: str,
    citations: list[CitationOut],
    input_tokens: int,
    output_tokens: int,
    latency_ms: int,
) -> None:
    """Persist user + assistant messages and auto-title the session if untitled."""
    sess = db.get(ChatSession, session_id)
    if sess is None:
        return

    db.add(ChatMessage(
        session_id=session_id,
        role="user",
        content=user_query,
        rewritten_query=standalone_query if standalone_query != user_query else None,
        input_tokens=0,
        output_tokens=0,
        latency_ms=0,
    ))
    citation_ids = ",".join(str(c.chunk_id) for c in citations)
    citations_json = json.dumps([c.model_dump() for c in citations]) if citations else None
    db.add(ChatMessage(
        session_id=session_id,
        role="assistant",
        content=answer,
        rewritten_query=None,
        citation_chunk_ids=citation_ids or None,
        citations_json=citations_json,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    ))

    if sess.title == DEFAULT_SESSION_TITLE:
        sess.title = _auto_title_from_query(user_query)

    # Adding messages does not modify the session row, so the column's onupdate would
    # not fire; without this, "recent" ordering would ignore conversation activity.
    sess.updated_at = datetime.datetime.now(datetime.timezone.utc)

    db.commit()


def _prepare_context(
    request: QueryRequest,
    db: Session,
) -> tuple[str, list[int], list[dict[str, str]]]:
    """Load session history, rewrite query, and collect current document IDs."""
    history: list[dict[str, str]] = []
    if request.session_id is not None:
        sess = db.get(ChatSession, request.session_id)
        if sess is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {request.session_id} not found.",
            )
        recent = sess.messages[-settings.session_max_history :]
        history = [{"role": m.role, "content": m.content} for m in recent]

    standalone_query = rewrite_query(request.query, history)
    all_doc_ids = [row[0] for row in db.query(Document.id).all()]
    if request.doc_ids:
        requested = sorted(set(request.doc_ids))
        missing = sorted(set(requested) - set(all_doc_ids))
        if missing:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document(s) not found: {missing}",
            )
        return standalone_query, requested, history
    return standalone_query, all_doc_ids, history


def _retrieve_and_rerank(
    request: QueryRequest,
    standalone_query: str,
    db: Session,
) -> tuple[list[RetrievedChunk], bool, bool]:
    """Run hybrid/dense retrieval and optional cross-encoder reranking."""
    use_hybrid = request.use_hybrid if request.use_hybrid is not None else settings.hybrid_retrieval
    top_k = request.top_k or settings.retrieval_top_k
    scoped_doc_ids = sorted(set(request.doc_ids)) if request.doc_ids else None

    try:
        if use_hybrid:
            if scoped_doc_ids is not None:
                chunks = hybrid_retrieve(
                    query=standalone_query,
                    db=db,
                    top_k=top_k,
                    min_score=request.min_score,
                    doc_ids=scoped_doc_ids,
                )
            else:
                chunks = hybrid_retrieve(
                    query=standalone_query,
                    db=db,
                    top_k=top_k,
                    min_score=request.min_score,
                )
        else:
            if scoped_doc_ids is not None:
                chunks = retrieve(
                    query=standalone_query,
                    db=db,
                    top_k=top_k,
                    min_score=request.min_score,
                    doc_ids=scoped_doc_ids,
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

    use_reranker = (
        request.use_reranker if request.use_reranker is not None else settings.reranker_enabled
    )
    if use_reranker:
        chunks = rerank(standalone_query, chunks, top_k=top_k)
    else:
        chunks = chunks[:top_k]

    try:
        chunks = expand_context(chunks, db)
    except Exception:  # noqa: BLE001 - expansion is an enhancement, never fatal
        logger.exception("Context expansion failed; continuing with un-expanded chunks")

    return chunks, use_hybrid, use_reranker


def _next_stream_event(it: Iterator[LLMStreamEvent]) -> LLMStreamEvent | object:
    try:
        return next(it)
    except StopIteration:
        return _STREAM_END


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# ------------------------------------------------------------------ #
# Session endpoints
# ------------------------------------------------------------------ #

@router.post("/sessions", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def create_session(body: SessionCreate, db: Session = Depends(get_db)) -> SessionOut:
    sess = ChatSession(title=body.title)
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return _session_out(sess)


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(db: Session = Depends(get_db)) -> list[SessionOut]:
    """List conversations, most recently active first.

    Conversations with no messages are hidden: they are just "New chat" clicks that
    never received a question, and listing them only clutters the sidebar.
    """
    sessions = (
        db.query(ChatSession)
        .filter(ChatSession.messages.any())
        .order_by(ChatSession.updated_at.desc(), ChatSession.id.desc())
        .all()
    )
    return [_session_out(s) for s in sessions]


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
                citations=_parse_citations_json(m.citations_json) if m.role == "assistant" else [],
                is_refusal=is_refusal(m.content) if m.role == "assistant" else False,
                input_tokens=m.input_tokens,
                output_tokens=m.output_tokens,
                latency_ms=m.latency_ms,
            )
            for m in sess.messages
        ],
    )


@router.patch("/sessions/{session_id}", response_model=SessionOut)
def rename_session(
    session_id: int,
    body: SessionUpdate,
    db: Session = Depends(get_db),
) -> SessionOut:
    sess = db.get(ChatSession, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")
    sess.title = body.title
    db.commit()
    db.refresh(sess)
    return _session_out(sess)


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
)
def delete_session(session_id: int, db: Session = Depends(get_db)) -> None:
    sess = db.get(ChatSession, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")
    db.delete(sess)
    db.commit()

# ------------------------------------------------------------------ #
# Core pipeline helper (non-streaming)
# ------------------------------------------------------------------ #

def _run_pipeline(
    request: QueryRequest,
    db: Session,
) -> tuple[QueryResponse, bool]:
    """Execute the full RAG pipeline and return (response, was_cache_hit)."""
    t_start = time.monotonic()
    session_id = request.session_id

    standalone_query, all_doc_ids, _ = _prepare_context(request, db)

    cached = query_cache.get(standalone_query, all_doc_ids)
    if cached is not None:
        cached["session_id"] = session_id
        cached["cache_hit"] = True
        response = QueryResponse(**cached)
        if session_id is not None:
            _persist_turn(
                db=db,
                session_id=session_id,
                user_query=request.query,
                standalone_query=standalone_query,
                answer=response.answer,
                citations=response.citations,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=response.latency_ms,
            )
        return response, True

    chunks, use_hybrid, use_reranker = _retrieve_and_rerank(request, standalone_query, db)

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

    citations: list[Citation] = parse_citations(llm_response.text, chunks)
    citation_outs = _to_citation_out(citations)
    refusal = is_refusal(llm_response.text)
    latency_ms = int((time.monotonic() - t_start) * 1000)

    logger.info(
        "Query done: hybrid=%s rerank=%s chunks=%d citations=%d "
        "tokens_in=%d tokens_out=%d latency=%dms refusal=%s",
        use_hybrid, use_reranker, len(chunks), len(citation_outs),
        llm_response.input_tokens, llm_response.output_tokens,
        latency_ms, refusal,
    )

    if session_id is not None:
        _persist_turn(
            db=db,
            session_id=session_id,
            user_query=request.query,
            standalone_query=standalone_query,
            answer=llm_response.text,
            citations=citation_outs,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            latency_ms=latency_ms,
        )

    response = QueryResponse(
        answer=llm_response.text,
        citations=citation_outs,
        is_refusal=refusal,
        chunks_retrieved=len(chunks),
        rewritten_query=standalone_query,
        input_tokens=llm_response.input_tokens,
        output_tokens=llm_response.output_tokens,
        latency_ms=latency_ms,
        model=llm_response.model,
        cache_hit=False,
        session_id=session_id,
        truncated=llm_response.truncated,
    )

    # Never cache a cut-off answer: it would be served again for repeat questions.
    if not llm_response.truncated:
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
    http_request: Request,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Stream the answer incrementally as Server-Sent Events.

    Event types:
      data: {"type": "metadata", ...}  — candidate citations, rewritten_query, session_id
      data: {"type": "token", "text": "..."}  — incremental LLM tokens
      data: {"type": "done", ...}  — final citations, is_refusal, token counts, latency_ms
      data: {"type": "error", "message": "..."}  — emitted on LLM error/timeout
    """
    t_start = time.monotonic()
    session_id = request.session_id

    # _prepare_context may call the LLM (follow-up rewriting) and _retrieve_and_rerank
    # embeds the query and searches FAISS. Both block, so run them in a worker thread
    # instead of on the event loop, which would freeze every other request.
    standalone_query, all_doc_ids, _ = await asyncio.to_thread(_prepare_context, request, db)

    # Fast path: cache hit
    cached = query_cache.get(standalone_query, all_doc_ids)
    if cached is not None:
        cached["session_id"] = session_id
        cached["cache_hit"] = True
        response = QueryResponse(**cached)

        async def cached_stream() -> AsyncGenerator[str, None]:
            yield _sse({
                "type": "metadata",
                "citations": [c.model_dump() for c in response.citations],
                "chunks_retrieved": response.chunks_retrieved,
                "is_refusal": response.is_refusal,
                "rewritten_query": response.rewritten_query,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "model": response.model,
                "cache_hit": True,
                "session_id": session_id,
            })

            words = response.answer.split(" ")
            for i, word in enumerate(words):
                if await http_request.is_disconnected():
                    logger.info("Client disconnected during cached SSE stream")
                    return
                chunk_text = word if i == 0 else " " + word
                yield _sse({"type": "token", "text": chunk_text})

            if session_id is not None:
                _persist_turn(
                    db=db,
                    session_id=session_id,
                    user_query=request.query,
                    standalone_query=standalone_query,
                    answer=response.answer,
                    citations=response.citations,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    latency_ms=response.latency_ms,
                )

            yield _sse({
                "type": "done",
                "citations": [c.model_dump() for c in response.citations],
                "is_refusal": response.is_refusal,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_ms": response.latency_ms,
                "model": response.model,
                "cache_hit": True,
                "session_id": session_id,
                "truncated": False,
            })

        return StreamingResponse(
            cached_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # Normal path: retrieve/rerank first, then stream LLM tokens
    chunks, use_hybrid, use_reranker = await asyncio.to_thread(
        _retrieve_and_rerank, request, standalone_query, db
    )
    candidate_citations = _chunks_to_candidate_citations(chunks)
    user_message = build_user_message(standalone_query, chunks)

    try:
        llm = get_llm()
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("Failed to initialize LLM for streaming query %r", standalone_query)
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

    async def event_stream() -> AsyncGenerator[str, None]:
        yield _sse({
            "type": "metadata",
            "citations": [c.model_dump() for c in candidate_citations],
            "chunks_retrieved": len(chunks),
            "is_refusal": False,
            "rewritten_query": standalone_query,
            "input_tokens": 0,
            "output_tokens": 0,
            "model": "",
            "cache_hit": False,
            "session_id": session_id,
        })

        answer_parts: list[str] = []
        input_tokens = 0
        output_tokens = 0
        model = ""
        stream_iter: Iterator[LLMStreamEvent] | None = None
        truncated = False

        try:
            stream_iter = iter(llm.stream(system=SYSTEM_PROMPT, user=user_message))
            while True:
                if await http_request.is_disconnected():
                    logger.info("Client disconnected during SSE stream")
                    return

                event = await asyncio.to_thread(_next_stream_event, stream_iter)
                if event is _STREAM_END:
                    break

                assert isinstance(event, LLMStreamEvent)
                if event.type == "token":
                    answer_parts.append(event.text)
                    yield _sse({"type": "token", "text": event.text})
                elif event.type == "done":
                    input_tokens = event.input_tokens
                    output_tokens = event.output_tokens
                    model = event.model
                    truncated = event.truncated
        except (TimeoutError, RuntimeError) as exc:
            logger.warning("LLM streaming error for query %r: %s", standalone_query, exc)
            yield _sse({"type": "error", "message": str(exc)})
            return
        except Exception as exc:
            logger.exception("Unexpected streaming error for query %r", standalone_query)
            yield _sse({"type": "error", "message": f"LLM error: {exc}"})
            return
        finally:
            close = getattr(stream_iter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

        full_answer = "".join(answer_parts)
        citations = _to_citation_out(parse_citations(full_answer, chunks))
        refusal = is_refusal(full_answer)
        latency_ms = int((time.monotonic() - t_start) * 1000)

        logger.info(
            "Stream query done: hybrid=%s rerank=%s chunks=%d citations=%d "
            "tokens_in=%d tokens_out=%d latency=%dms refusal=%s",
            use_hybrid, use_reranker, len(chunks), len(citations),
            input_tokens, output_tokens, latency_ms, refusal,
        )

        if session_id is not None:
            _persist_turn(
                db=db,
                session_id=session_id,
                user_query=request.query,
                standalone_query=standalone_query,
                answer=full_answer,
                citations=citations,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
            )

        response = QueryResponse(
            answer=full_answer,
            citations=citations,
            is_refusal=refusal,
            chunks_retrieved=len(chunks),
            rewritten_query=standalone_query,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            model=model,
            cache_hit=False,
            session_id=session_id,
            truncated=truncated,
        )
        if not truncated:
            query_cache.set(standalone_query, all_doc_ids, response.model_dump())

        yield _sse({
            "type": "done",
            "citations": [c.model_dump() for c in citations],
            "is_refusal": refusal,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
            "model": model,
            "cache_hit": False,
            "session_id": session_id,
            "truncated": truncated,
        })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
