"""Quiz generation endpoint.

POST /quiz — generate grounded MCQ / short-answer questions from documents.
Every returned question carries a citation and a verbatim evidence quote that
was verified against the stored chunk text.
"""

from __future__ import annotations

import logging
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.settings import settings
from app.db.models import Chunk, Document
from app.db.session import get_db
from app.generation import quiz as quiz_lib
from app.generation.llm import get_llm

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/quiz", tags=["quiz"])

SNIPPET_CHARS = 300


class QuizRequest(BaseModel):
    doc_ids: list[int] | None = Field(
        default=None, description="Documents to quiz on. Omit to use all documents."
    )
    num_questions: int = Field(default=5, ge=1)
    question_types: list[Literal["mcq", "short"]] = Field(default=["mcq", "short"], min_length=1)
    seed: int | None = Field(default=None, description="Optional seed for passage sampling")


class QuizCitation(BaseModel):
    chunk_id: int
    doc_id: int
    doc_name: str
    page: int
    snippet: str


class QuizQuestionOut(BaseModel):
    id: int
    type: Literal["mcq", "short"]
    question: str
    options: list[str] | None = None
    answer: str
    answer_index: int | None = None
    explanation: str
    evidence: str
    citation: QuizCitation


class QuizResponse(BaseModel):
    questions: list[QuizQuestionOut]
    requested: int
    generated: int
    dropped: int
    dropped_reasons: list[str]
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


@router.post("", response_model=QuizResponse)
def generate_quiz(request: QuizRequest, db: Session = Depends(get_db)) -> QuizResponse:
    if request.num_questions > settings.quiz_max_questions:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"num_questions must be at most {settings.quiz_max_questions}.",
        )

    q = db.query(Chunk, Document.original_name).join(Document, Chunk.doc_id == Document.id)
    if request.doc_ids:
        found = {d for (d,) in db.query(Document.id).filter(Document.id.in_(request.doc_ids))}
        missing = sorted(set(request.doc_ids) - found)
        if missing:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document(s) not found: {missing}",
            )
        q = q.filter(Chunk.doc_id.in_(request.doc_ids))
    rows = q.order_by(Chunk.doc_id, Chunk.chunk_index).all()

    pool_size = min(request.num_questions + 3, 12)
    passages = quiz_lib.sample_passages(rows, pool_size, seed=request.seed)
    if not passages:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "No passages long enough to build questions from. Upload a document "
                "with more text, or select different documents."
            ),
        )

    types = list(dict.fromkeys(request.question_types))
    user_message = quiz_lib.build_user_message(passages, request.num_questions, types)

    t_start = time.monotonic()
    try:
        llm = get_llm()
        response = llm.complete(system=quiz_lib.SYSTEM_PROMPT, user=user_message)
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("Quiz LLM call failed")
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

    try:
        raw_items = quiz_lib.extract_json_array(response.text)
    except ValueError as e:
        logger.warning("Quiz output unparseable: %s", e)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                f"The model did not return valid quiz JSON ({e}). Try again, or "
                "raise LLM_MAX_TOKENS if the model's reply was cut off."
            ),
        )

    result = quiz_lib.validate_questions(raw_items, passages, types, request.num_questions)
    latency_ms = int((time.monotonic() - t_start) * 1000)

    questions = [
        QuizQuestionOut(
            id=qq.id,
            type=qq.type,
            question=qq.question,
            options=qq.options,
            answer=qq.answer,
            answer_index=qq.answer_index,
            explanation=qq.explanation,
            evidence=qq.evidence,
            citation=QuizCitation(
                chunk_id=qq.passage.chunk_id,
                doc_id=qq.passage.doc_id,
                doc_name=qq.passage.doc_name,
                page=qq.passage.page,
                snippet=qq.passage.text[:SNIPPET_CHARS],
            ),
        )
        for qq in result.questions
    ]
    return QuizResponse(
        questions=questions,
        requested=request.num_questions,
        generated=len(questions),
        dropped=len(result.dropped),
        dropped_reasons=result.dropped,
        model=response.model,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_ms=latency_ms,
    )
